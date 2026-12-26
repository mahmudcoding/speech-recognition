"""Fine-tune Whisper on a training manifest, driven by a YAML config.

    python common/train.py configs/baseline.yaml
    python common/train.py configs/small.yaml --name small-yourname

A plain PyTorch loop, like the course labs, so every part of fine-tuning is visible:
data and labels, batches, the loss, the optimizer and the learning-rate schedule.
Every option and its default is in the Config class below. Checkpoints and logs go
to runs/<name>/ (not in git); with results_dir set, a results row and a curve go
there too (meant for git). Curves are logged against training clips seen, not
updates, so runs with different batch sizes line up.
"""
import argparse
import json
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, fields
from fnmatch import fnmatch
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import GenerationConfig, WhisperConfig, WhisperForConditionalGeneration, WhisperProcessor

from audio import load_audio
from evaluate import score, transcribe
from results import write_run

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # the data loader workers tokenize instead
ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Weights stay in fp32; the forward and backward passes run in bf16 where the GPU supports it
# (RTX 30/40, A40, A100, L40S), else in fp16 with loss scaling (Colab's T4), and in fp32 on a CPU.
AMP = None
if DEVICE == "cuda":
    AMP = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


@dataclass
class Config:
    name: str = ""                     # folder under runs/ (default: the config file's name)
    model: str = "openai/whisper-small"  # Hugging Face name or a checkpoint folder
    from_scratch: bool = False         # same architecture, random weights instead of the pretrained ones
    train_manifest: str = "data/manifests/train_clean.jsonl"
    train_hours: float | None = None   # a fixed random subset of this many hours (the same for every run)
    train_limit: int | None = None     # or only the first N training clips
    # Parameter-name patterns to freeze, e.g. "model.encoder.*" or "model.encoder.layers.[0-7].*".
    # The output layer shares its weights with model.decoder.embed_tokens, so freezing one freezes both.
    freeze: list[str] = field(default_factory=list)
    # Learning rates per parameter group: [{pattern: "model.decoder.*", learning_rate: 1.0e-4}].
    # The first matching pattern wins; anything unmatched uses learning_rate.
    lr_groups: list[dict] = field(default_factory=list)
    budget_clips: int = 100_144        # training clips seen in the whole run (default: one pass over USC)
    batch_size: int = 16               # clips per forward/backward pass
    accumulate: int = 1                # batches added up per weight update
    # Recompute activations in the backward pass instead of storing them: slower, but needs far
    # less GPU memory. For Whisper Medium and Large.
    gradient_checkpointing: bool = False
    learning_rate: float = 3e-5
    warmup: float = 0.1                # share of updates with a rising learning rate, then linear decay
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    seed: int = 42
    eval_manifest: str = "data/manifests/dev.jsonl"
    eval_clips: int = 1000             # a fixed random slice of it, the same in every run
    eval_every: float = 0.125          # share of the run between evaluations (0: never)
    eval_at_start: bool = True
    save_checkpoints: bool = True
    results_dir: str | None = None     # e.g. packages/1-data/results
    num_workers: int = 8
    log_every: int = 10                # updates between log lines

    @classmethod
    def load(cls, path: Path, name: str | None = None) -> "Config":
        config = cls(**read_settings(path))  # unknown keys raise, so typos are caught
        for f in fields(cls):
            value = getattr(config, f.name)
            if isinstance(value, str) and f.type in (float, float | None):  # YAML reads 3e-5 as text
                setattr(config, f.name, float(value))
        config.lr_groups = [{"pattern": g["pattern"], "learning_rate": float(g["learning_rate"])}
                            for g in config.lr_groups]
        config.name = name or config.name or path.stem
        return config


def read_settings(path: Path) -> dict:
    """A config file's settings. `base: other.yaml` starts from that file's settings, so a
    config only lists what it changes."""
    settings = yaml.safe_load(path.read_text()) or {}
    if "base" in settings:
        settings = {**read_settings(path.parent / settings.pop("base")), **settings}
    return settings


def load_manifest(path: str) -> list[dict]:
    with (ROOT / path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def pick_hours(clips: list[dict], hours: float, seed: int) -> list[dict]:
    """A random subset with at least `hours` of audio. The same seed gives the same subset."""
    shuffled = clips[:]
    random.Random(seed).shuffle(shuffled)
    chosen, seconds = [], 0.0
    for clip in shuffled:
        if seconds >= hours * 3600:
            break
        chosen.append(clip)
        seconds += clip["duration"]
    return chosen


class SpeechDataset(Dataset):
    """One clip -> Whisper's log-Mel input (80 x 3000) and the transcript's token ids."""

    def __init__(self, clips: list[dict], processor: WhisperProcessor):
        self.clips, self.processor = clips, processor

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int) -> dict:
        clip = self.clips[i]
        features = self.processor.feature_extractor(load_audio(ROOT / clip["audio"]),
                                                    sampling_rate=16_000).input_features[0]
        # The tokenizer adds Whisper's start tokens: <|startoftranscript|><|uz|><|transcribe|><|notimestamps|>
        labels = self.processor.tokenizer(clip["text"]).input_ids
        return {"features": features, "labels": labels}


def collate(batch: list[dict], start_token: int) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.from_numpy(np.stack([b["features"] for b in batch]))
    labels = torch.full((len(batch), max(len(b["labels"]) for b in batch)), -100)  # -100: ignored by the loss
    for row, b in enumerate(batch):
        labels[row, :len(b["labels"])] = torch.tensor(b["labels"])
    # The model puts the start token in front by itself when it shifts the labels right
    # (teacher forcing: the decoder reads the correct transcript, one step behind)
    if (labels[:, 0] == start_token).all():
        labels = labels[:, 1:]
    return features, labels


def make_loader(clips: list[dict], processor, config: Config, start_token: int, shuffle: bool) -> DataLoader:
    return DataLoader(SpeechDataset(clips, processor), batch_size=config.batch_size, shuffle=shuffle,
                      drop_last=shuffle, num_workers=config.num_workers, pin_memory=DEVICE == "cuda",
                      persistent_workers=shuffle and config.num_workers > 0,
                      collate_fn=partial(collate, start_token=start_token),
                      generator=torch.Generator().manual_seed(config.seed))


def endless(loader: DataLoader):
    """Batches forever, reshuffled at every pass over the data."""
    while True:
        yield from loader


def autocast():
    return torch.autocast(DEVICE, dtype=AMP) if AMP else nullcontext()


def build_model(config: Config):
    if config.from_scratch:
        # The same architecture and vocabulary with random weights, as Lab 6 does with weights=None
        model = WhisperForConditionalGeneration(WhisperConfig.from_pretrained(config.model))
        model.generation_config = GenerationConfig.from_pretrained(config.model)  # language and task tokens
    else:
        model = WhisperForConditionalGeneration.from_pretrained(config.model, dtype=torch.float32)
    # transformers leaves the encoder's position table frozen in a new model but trainable in a
    # loaded one; start both with every weight trainable, so `freeze` alone decides
    model.requires_grad_(True)
    return model.to(DEVICE).train()


def apply_freeze(model, patterns: list[str]) -> int:
    """Freeze every parameter whose name matches a pattern. Returns how many weights were frozen."""
    names = [name for name, _ in model.named_parameters()]
    for pattern in patterns:
        if not any(fnmatch(name, pattern) for name in names):
            raise SystemExit(f"freeze pattern {pattern!r} matches no parameter; names look like {names[5]!r}")
    frozen = 0
    for name, p in model.named_parameters():
        if any(fnmatch(name, pattern) for pattern in patterns):
            p.requires_grad_(False)
            frozen += p.numel()
    return frozen


def param_groups(model, config: Config) -> list[dict]:
    """Optimizer groups: each trainable parameter gets the learning rate of its first matching pattern."""
    by_lr: dict[float, list] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            lr = next((g["learning_rate"] for g in config.lr_groups if fnmatch(name, g["pattern"])),
                      config.learning_rate)
            by_lr.setdefault(lr, []).append(p)
    return [{"params": params, "lr": lr} for lr, params in by_lr.items()]


def run_eval(model, processor, clips: list[dict], loader: DataLoader) -> dict:
    """Loss with the correct transcript fed in, then WER/CER of free transcription."""
    model.eval()
    start = time.time()
    loss_sum = tokens = 0
    with torch.no_grad(), autocast():
        for features, labels in loader:
            features, labels = features.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            n = int((labels != -100).sum())
            loss_sum += model(input_features=features, labels=labels).loss.item() * n
            tokens += n
        records = transcribe(model, processor, clips,
                             SimpleNamespace(batch_size=32, max_new_tokens=200, num_beams=1))
    metrics = score(records)
    model.train()
    return {"eval_loss": loss_sum / tokens, "wer": metrics["wer"], "cer": metrics["cer"],
            "hit_token_limit": metrics["hit_token_limit"], "eval_seconds": time.time() - start}


def peak_memory_gb() -> float:
    return torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else 0.0


def duration(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{seconds:02d}s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--name", help="run name (default: the config's name or file name)")
    args = parser.parse_args()
    config = Config.load(args.config, args.name)
    out_dir = ROOT / "runs" / config.name
    if (out_dir / "summary.json").exists():
        raise SystemExit(f"runs/{config.name} already holds a finished run; rename or delete it first.")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=False))

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    processor = WhisperProcessor.from_pretrained(config.model)
    processor.tokenizer.set_prefix_tokens(language="uzbek", task="transcribe")
    model = build_model(config)
    if config.gradient_checkpointing:
        # The non-reentrant version also works when the first layers are frozen
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    frozen = apply_freeze(model, config.freeze)
    groups = param_groups(model, config)
    params = [p for g in groups for p in g["params"]]
    trainable = sum(p.numel() for p in params)
    start_token = model.config.decoder_start_token_id

    train_clips = load_manifest(config.train_manifest)
    if config.train_hours:
        train_clips = pick_hours(train_clips, config.train_hours, config.seed)
    train_clips = train_clips[:config.train_limit]
    if len(train_clips) < config.batch_size:
        raise SystemExit(f"only {len(train_clips)} training clips, fewer than batch_size {config.batch_size}")
    eval_pool = load_manifest(config.eval_manifest)
    eval_clips = random.Random(0).sample(eval_pool, min(config.eval_clips, len(eval_pool)))
    train_loader = make_loader(train_clips, processor, config, start_token, shuffle=True)
    eval_loader = make_loader(eval_clips, processor, config, start_token, shuffle=False)

    clips_per_update = config.batch_size * config.accumulate
    total_updates = config.budget_clips // clips_per_update
    warmup_updates = max(1, round(config.warmup * total_updates))
    eval_points = round(1 / config.eval_every) if config.eval_every > 0 else 0
    eval_updates = {round(k * total_updates / eval_points) for k in range(1, eval_points + 1)}

    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay, fused=DEVICE == "cuda")
    scaler = torch.amp.GradScaler(DEVICE, enabled=AMP is torch.float16)  # fp16 needs loss scaling, bf16 does not

    def lr_factor(update: int) -> float:
        """Linear warmup to the full learning rate, then linear decay to zero."""
        if update < warmup_updates:
            return (update + 1) / warmup_updates
        return max(0.0, (total_updates - update) / max(1, total_updates - warmup_updates))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    hours = sum(c["duration"] for c in train_clips) / 3600
    print(f"{config.name}: {len(train_clips):,} training clips ({hours:.1f} h), {total_updates:,} updates of "
          f"{clips_per_update} clips ({config.batch_size} x {config.accumulate}), {warmup_updates} warmup updates, "
          f"{'random' if config.from_scratch else 'pretrained'} start, on {DEVICE} ({AMP or torch.float32})", flush=True)
    print(f"weights: {trainable / 1e6:.1f}M trainable, {frozen / 1e6:.1f}M frozen; learning rates: "
          + ", ".join(f"{g['lr']:.1e} for {sum(p.numel() for p in g['params']) / 1e6:.1f}M" for g in groups), flush=True)
    example = SpeechDataset(train_clips[:1], processor)[0]["labels"]
    print("labels look like:", processor.tokenizer.decode(example, clean_up_tokenization_spaces=False), flush=True)

    log_file = (out_dir / "train_log.jsonl").open("w")
    log, evals = [], []

    def record(entry: dict) -> None:
        log.append(entry)
        log_file.write(json.dumps(entry) + "\n")
        log_file.flush()

    def evaluate_now(update: int) -> None:
        result = {"update": update, "clips_seen": update * clips_per_update,
                  **run_eval(model, processor, eval_clips, eval_loader)}
        evals.append(result)
        record(result)
        print(f"eval at update {update:,}: loss {result['eval_loss']:.4f}, WER {100 * result['wer']:.1f}%, "
              f"CER {100 * result['cer']:.1f}% ({result['eval_seconds']:.0f} s)", flush=True)
        if config.save_checkpoints and update > 0 and min(evals, key=lambda r: r["wer"]) is result:
            model.save_pretrained(out_dir / "best")
            processor.save_pretrained(out_dir / "best")

    if config.eval_at_start:
        evaluate_now(0)

    stream = endless(train_loader)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    run_start = window_start = time.time()
    train_seconds = 0.0
    window_loss = window_tokens = window_grad = 0.0
    window_updates = 0
    for update in range(total_updates):
        batches = [next(stream) for _ in range(config.accumulate)]
        update_tokens = sum(int((labels != -100).sum()) for _, labels in batches)
        for features, labels in batches:
            features, labels = features.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            with autocast():
                loss = model(input_features=features, labels=labels).loss  # mean over this batch's tokens
            n = int((labels != -100).sum())
            # Weight each batch by its share of the update's tokens, so the update uses the mean over
            # every token in the effective batch, however that batch is split up
            scaler.scale(loss * n / update_tokens).backward()
            window_loss += loss.item() * n
            window_tokens += n
        scaler.unscale_(optimizer)  # clip the true gradients, not the scaled ones
        window_grad += torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm).item()
        lr = optimizer.param_groups[0]["lr"]
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        window_updates += 1

        done = update + 1
        if done % config.log_every == 0 or done == total_updates or done in eval_updates:
            now = time.time()
            train_seconds += now - window_start
            speed = window_updates * clips_per_update / (now - window_start)
            record({"update": done, "clips_seen": done * clips_per_update, "loss": window_loss / window_tokens,
                    "lr": lr, "grad_norm": window_grad / window_updates, "clips_per_s": speed,
                    "peak_mem_gb": peak_memory_gb()})
            print(f"update {done:,}/{total_updates:,} ({100 * done / total_updates:.0f}%) | "
                  f"loss {window_loss / window_tokens:.4f} | lr {lr:.2e} | grad {window_grad / window_updates:.2f} | "
                  f"{speed:.1f} clips/s | peak mem {peak_memory_gb():.1f} GB | "
                  f"about {duration((total_updates - done) * clips_per_update / speed)} of training left", flush=True)
            if done in eval_updates:
                evaluate_now(done)
            window_loss = window_tokens = window_grad = 0.0
            window_updates = 0
            window_start = time.time()

    if config.save_checkpoints:
        model.save_pretrained(out_dir / "last")
        processor.save_pretrained(out_dir / "last")
    best = min(evals, key=lambda r: r["wer"]) if evals else None
    summary = {"name": config.name, "model": config.model, "from_scratch": config.from_scratch,
               "train_clips": len(train_clips), "train_hours": round(hours, 2), "updates": total_updates,
               "clips_seen": total_updates * clips_per_update, "trainable_params": trainable,
               "frozen_params": frozen, "learning_rate": config.learning_rate,
               "clips_per_s": total_updates * clips_per_update / train_seconds,
               "peak_mem_gb": peak_memory_gb(), "train_minutes": train_seconds / 60,
               "start_wer": evals[0]["wer"] if config.eval_at_start and evals else None,
               "best_wer": best["wer"] if best else None, "best_cer": best["cer"] if best else None,
               "final_wer": evals[-1]["wer"] if evals else None, "final_cer": evals[-1]["cer"] if evals else None}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log_file.close()
    if config.results_dir:
        folder = write_run(config.results_dir, config.name, summary, log)
        print(f"results row and curve written to {folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder}",
              flush=True)
    scores = (f"final WER {100 * summary['final_wer']:.1f}%, best {100 * summary['best_wer']:.1f}% "
              f"at update {best['update']:,}, " if best else "")
    print(f"done in {duration(time.time() - run_start)}: {scores}{summary['clips_per_s']:.1f} clips/s, "
          f"peak memory {summary['peak_mem_gb']:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
