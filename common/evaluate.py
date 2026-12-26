"""Transcribe clips with a Whisper model and score them with WER and CER.

    python common/evaluate.py --split dev --limit 50 --name check
    python common/evaluate.py --model runs/baseline/best --split dev
    python common/evaluate.py --model runs/baseline/best --manifest data/cv/test.jsonl --num-beams 5 \
        --results-dir packages/4-attention/results

--model is a Hugging Face name or a checkpoint folder (default: the original Whisper
Small). --split picks a USC manifest; --manifest scores any other one. Writes
runs/<name>/predictions_*.jsonl, metrics_*.json and report_*.md, and with
--results-dir also a results row for git. Any test manifest needs --final: test sets
are scored once, at the end, never used to choose settings.
"""
import argparse
import json
import random
import re
import time
from datetime import date
from pathlib import Path

import jiwer
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from audio import load_audio
from results import write_run
from textnorm import for_scoring

ROOT = Path(__file__).resolve().parent.parent
CYRILLIC = re.compile("[\u0400-\u04ff]")
EXAMPLES = 20


def load_manifest(path: Path, limit: int | None = None) -> list[dict]:
    with (ROOT / path).open(encoding="utf-8") as f:
        clips = [json.loads(line) for line in f]
    return clips[:limit] if limit else clips


def transcribe(model, processor, clips: list[dict], args) -> list[dict]:
    """Decode every clip with Uzbek forced. Greedy unless args.num_beams is above 1."""
    eos = processor.tokenizer.eos_token_id
    num_beams = getattr(args, "num_beams", 1)
    records = []
    start = last_report = time.time()
    for i in range(0, len(clips), args.batch_size):
        batch = clips[i:i + args.batch_size]
        audio = [load_audio(ROOT / c["audio"]) for c in batch]
        features = processor.feature_extractor(audio, sampling_rate=16_000, return_tensors="pt").input_features
        with torch.inference_mode():
            tokens = model.generate(features.to(model.device, model.dtype), language="uz", task="transcribe",
                                    num_beams=num_beams, do_sample=False, max_new_tokens=args.max_new_tokens)
        texts = processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        # Text tokens have ids below the end token; finished outputs are padded with the end
        # token. An output that spent the whole budget on text was cut off (usually a loop).
        text_tokens = (tokens < eos).sum(dim=1).tolist()
        for clip, text, n in zip(batch, texts, text_tokens):
            records.append({"id": clip["id"], "duration": clip.get("duration"), "reference": clip["text"],
                            "hypothesis": text.strip(), "hit_token_limit": n >= args.max_new_tokens})
        now = time.time()
        if now - last_report >= 10 or len(records) == len(clips):
            rate = len(records) / (now - start)
            print(f"  {len(records):,}/{len(clips):,} clips, {rate:.1f} clips/s, "
                  f"about {(len(clips) - len(records)) / rate:.0f} s left", flush=True)
            last_report = now
    return records


def score(records: list[dict]) -> dict:
    """WER and CER after the same text rules on both sides (see textnorm.py)."""
    for r in records:
        r["reference_scored"] = for_scoring(r["reference"])
        r["hypothesis_scored"] = for_scoring(r["hypothesis"])
    refs = [r["reference_scored"] for r in records]
    hyps = [r["hypothesis_scored"] for r in records]
    words = jiwer.process_words(refs, hyps)
    chars = jiwer.process_characters(refs, hyps)
    return {"clips": len(records), "wer": words.wer, "cer": chars.cer,
            "substitutions": words.substitutions, "deletions": words.deletions, "insertions": words.insertions,
            "reference_words": sum(len(r.split()) for r in refs),
            "output_words": sum(len(h.split()) for h in hyps),
            "empty_outputs": sum(1 for h in hyps if not h),
            "outputs_with_cyrillic": sum(1 for r in records if CYRILLIC.search(r["hypothesis"])),
            "hit_token_limit": sum(r.get("hit_token_limit", False) for r in records)}


def write_report(path: Path, args, label: str, m: dict, records: list[dict]) -> None:
    def cell(text: str) -> str:
        text = text if len(text) <= 200 else text[:200] + " …"
        return text.replace("|", "\\|").replace("\n", " ") or "(empty)"

    decoding = "greedy decoding" if args.num_beams == 1 else f"beam search with {args.num_beams} beams"
    lines = [f"# {args.name}: {label}", "",
             f"Model `{args.model}`, {m['clips']:,} clips, {decoding}, Uzbek forced, at most "
             f"{args.max_new_tokens} new tokens. Both sides scored with `textnorm.for_scoring`. Made on {date.today()}.",
             "", "| metric | value |", "|---|---|",
             f"| WER | {100 * m['wer']:.1f}% |", f"| CER | {100 * m['cer']:.1f}% |",
             f"| word errors: substitutions / deletions / insertions | "
             f"{m['substitutions']:,} / {m['deletions']:,} / {m['insertions']:,} |",
             f"| words in the references / in the model output | {m['reference_words']:,} / {m['output_words']:,} |",
             f"| empty outputs | {m['empty_outputs']:,} |",
             f"| outputs containing Cyrillic | {m['outputs_with_cyrillic']:,} |",
             f"| outputs cut off at the token limit | {m['hit_token_limit']:,} |", "",
             f"## {min(EXAMPLES, len(records))} random examples", "",
             "| clip | correct transcript, scored | model output | model output, scored |", "|---|---|---|---|"]
    for r in random.Random(0).sample(records, min(EXAMPLES, len(records))):
        lines.append("| " + " | ".join(cell(x) for x in
                                       [r["id"], r["reference_scored"], r["hypothesis"], r["hypothesis_scored"]]) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="openai/whisper-small", help="Hugging Face name or checkpoint folder")
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"], help="a USC manifest")
    parser.add_argument("--manifest", type=Path, help="any other manifest (overrides --split)")
    parser.add_argument("--name", help="folder under runs/ (default: the model's name)")
    parser.add_argument("--limit", type=int, help="only the first N clips, for quick checks")
    parser.add_argument("--sample", type=int, help="a fixed random sample of N clips (the one train.py uses)")
    parser.add_argument("--num-beams", type=int, default=1, help="1 = greedy decoding")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--results-dir", help="also write a results row here, e.g. packages/4-attention/results")
    parser.add_argument("--final", action="store_true", help="allow a test manifest (final scoring only)")
    args = parser.parse_args()

    manifest = args.manifest or Path("data/manifests") / f"{args.split}.jsonl"
    label = manifest.stem if args.manifest else args.split
    if "test" in manifest.name and not args.final:
        raise SystemExit(f"{manifest} is a test set, kept for the final scoring. Add --final if this is it.")
    args.name = args.name or Path(args.model).name

    clips = load_manifest(manifest, args.limit)
    if args.sample:
        clips = random.Random(0).sample(clips, min(args.sample, len(clips)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    print(f"{label}: {len(clips):,} clips; loading {args.model} on {device}", flush=True)
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=dtype).to(device).eval()

    records = transcribe(model, processor, clips, args)
    metrics = score(records)

    out_dir = ROOT / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"predictions_{label}.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / f"metrics_{label}.json").write_text(json.dumps({"model": args.model, **metrics}, indent=2) + "\n")
    write_report(out_dir / f"report_{label}.md", args, label, metrics, records)
    if args.results_dir:
        write_run(args.results_dir, f"{args.name}-{label}",
                  {"name": args.name, "model": args.model, "scored_on": label, "clips": metrics["clips"],
                   "num_beams": args.num_beams, "wer": metrics["wer"], "cer": metrics["cer"]})
    print(f"WER {100 * metrics['wer']:.1f}%, CER {100 * metrics['cer']:.1f}% -> runs/{args.name}/", flush=True)


if __name__ == "__main__":
    main()
