"""Get the Uzbek Speech Corpus (USC) ready for training.

    python common/data.py all         # all three steps below, in order
    python common/data.py download    # ISSAI_USC.tar.gz (9.5 GB) from Hugging Face into data/, unpacked
    python common/data.py manifests   # data/manifests/{train,dev,test}.jsonl, one line per clip
    python common/data.py clean       # data/manifests/train_clean.jsonl, likely-broken clips removed

A manifest line holds one clip's id, split, speaker, audio path, transcript and
duration; every other script reads its clips from a manifest. Each step prints its
progress and is safe to re-run.
"""
import argparse
import hashlib
import json
import statistics
import tarfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import soundfile as sf

from textnorm import clean_transcript

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ["train", "dev", "test"]
WHISPER_MAX_SECONDS = 30  # Whisper hears at most 30 s; a longer clip loses the end of its transcript


def stored_path(path: Path) -> str:
    """Paths inside the repo are stored relative to it, so manifests work from any checkout."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def download(data_dir: Path) -> None:
    from huggingface_hub import hf_hub_download  # only this step needs it

    done_marker = data_dir / "ISSAI_USC" / ".unpacked"
    if done_marker.exists():
        print(f"{done_marker.parent} is already unpacked, skipping the download", flush=True)
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    print("downloading issai/Uzbek_Speech_Corpus, ISSAI_USC.tar.gz (9.5 GB)", flush=True)
    archive = Path(hf_hub_download("issai/Uzbek_Speech_Corpus", "ISSAI_USC.tar.gz",
                                   repo_type="dataset", local_dir=data_dir))
    print(f"unpacking {archive.name} (about 217,000 files, progress every 20,000)", flush=True)
    start, count = time.time(), 0
    with tarfile.open(archive) as tar:
        for member in tar:
            tar.extract(member, data_dir, filter="data")
            count += 1
            if count % 20_000 == 0:
                print(f"  {count:,} files unpacked, {count / (time.time() - start):,.0f} files/s", flush=True)
    done_marker.touch()
    archive.unlink()  # 9.5 GB that is no longer needed
    print(f"  done: {count:,} files in {time.time() - start:.0f} s; deleted the archive", flush=True)


def read_clip(wav: Path, split: str) -> dict:
    """Everything a manifest needs about one clip. Never raises: problems go into "errors"."""
    clip = {"id": wav.stem, "split": split,
            "speaker": wav.stem.split("_")[0],  # the file name's first field is an anonymous speaker ID
            "audio": stored_path(wav), "text": None, "duration": None, "sample_rate": None,
            "channels": None, "md5": None, "errors": []}
    try:
        clip["text"] = wav.with_suffix(".txt").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        clip["errors"].append(f"transcript unreadable: {e}")
    try:
        info = sf.info(wav)
        clip.update(duration=round(info.frames / info.samplerate, 3), sample_rate=info.samplerate,
                    channels=info.channels)
        clip["md5"] = hashlib.md5(wav.read_bytes()).hexdigest()  # finds identical audio stored twice
    except Exception as e:  # soundfile raises its own error types for broken files
        clip["errors"].append(f"audio unreadable: {e}")
    return clip


def manifests(data_dir: Path, workers: int) -> None:
    out_dir = data_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        wavs = sorted((data_dir / "ISSAI_USC" / split).glob("*.wav"))
        if not wavs:
            raise SystemExit(f"no WAV files in {data_dir / 'ISSAI_USC' / split}; run the download step first")
        print(f"{split}: {len(wavs):,} clips", flush=True)
        clips = []
        start = last_report = time.time()
        with ThreadPoolExecutor(workers) as pool:
            for done, clip in enumerate(pool.map(partial(read_clip, split=split), wavs), 1):
                clips.append(clip)
                now = time.time()
                if now - last_report >= 5 or done == len(wavs):
                    rate = done / (now - start)
                    print(f"  {done:,}/{len(wavs):,} clips, {rate:,.0f} clips/s, "
                          f"about {(len(wavs) - done) / rate:.0f} s left", flush=True)
                    last_report = now
        out = out_dir / f"{split}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for clip in clips:
                f.write(json.dumps(clip, ensure_ascii=False) + "\n")
        print(f"  wrote {stored_path(out)} ({sum(1 for c in clips if c['errors']):,} clips with read errors)",
              flush=True)


def chars_per_second(clip: dict) -> float | None:
    """Speaking speed. Far from the median, the audio and the transcript probably don't match."""
    if not clip["text"] or not clip["duration"]:
        return None
    return len("".join(clip["text"].split())) / clip["duration"]


def clean(data_dir: Path) -> None:
    """Training clips minus likely-broken ones, with spacing fixed. Dev and test are never touched."""
    folder = data_dir / "manifests"
    data = {s: [json.loads(line) for line in (folder / f"{s}.jsonl").open(encoding="utf-8")] for s in SPLITS}
    median = statistics.median(r for s in SPLITS for c in data[s] if (r := chars_per_second(c)) is not None)
    low, high = median / 3, median * 2

    reasons = {}  # clip id -> why it is dropped
    seen_audio = set()
    for c in data["train"]:
        why = []
        rate = chars_per_second(c)
        if c["errors"] or c["duration"] is None:
            why.append("could not be read")
        elif c["duration"] > WHISPER_MAX_SECONDS:
            why.append(f"longer than {WHISPER_MAX_SECONDS} s")
        elif c["duration"] < 0.5:
            why.append("shorter than 0.5 s")
        if rate is not None and not low <= rate <= high:
            why.append(f"speaking speed outside {low:.1f} to {high:.1f} characters per second")
        if c["md5"] is not None and c["md5"] in seen_audio:  # the first copy, in file name order, is kept
            why.append("extra copy of identical audio")
        seen_audio.add(c["md5"])
        if why:
            reasons[c["id"]] = why

    kept = [{**c, "text": clean_transcript(c["text"])} for c in data["train"] if c["id"] not in reasons]
    out = folder / "train_clean.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for c in kept:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"kept {len(kept):,} of {len(data['train']):,} training clips "
          f"({sum(c['duration'] for c in kept) / 3600:.1f} hours) -> {stored_path(out)}", flush=True)
    for reason, n in Counter(r for why in reasons.values() for r in why).most_common():
        print(f"  removed {n:,}: {reason}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["all", "download", "manifests", "clean"])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--workers", type=int, default=32, help="files read in parallel")
    args = parser.parse_args()
    if args.step in ("all", "download"):
        download(args.data_dir)
    if args.step in ("all", "manifests"):
        manifests(args.data_dir, args.workers)
    if args.step in ("all", "clean"):
        clean(args.data_dir)


if __name__ == "__main__":
    main()
