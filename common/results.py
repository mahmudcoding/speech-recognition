"""Small results files that go into git: one JSON row and one curve per run, and a table of them.

    python common/results.py packages/1-data/results    # the folder's runs as a Markdown table

One file per run, so two people's runs never collide in a merge.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; GPU machines have no screen
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent


def write_run(results_dir: str, name: str, row: dict, log: list[dict] | None = None) -> Path:
    """Write <results_dir>/<name>.json and, given a training log, <name>.png."""
    folder = ROOT / results_dir
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(row, indent=2) + "\n")
    if log:
        plot_curve(log, folder / f"{name}.png", name)
    return folder


def plot_curve(log: list[dict], path: Path, title: str) -> None:
    """Training loss and dev WER against training clips seen, as in the course labs."""
    train = [r for r in log if "loss" in r]
    evals = [r for r in log if "wer" in r]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.2))
    left.plot([r["clips_seen"] for r in train], [r["loss"] for r in train])
    left.set(xlabel="training clips seen", ylabel="cross-entropy loss", title="training loss")
    right.plot([r["clips_seen"] for r in evals], [100 * r["wer"] for r in evals], marker="o")
    right.set(xlabel="training clips seen", ylabel="WER (%)", title="dev word error rate")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def cell(key: str, value) -> str:
    if value is None:
        return ""
    if key in ("wer", "cer") or key.endswith(("_wer", "_cer")):
        return f"{100 * value:.1f}%"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def table(results_dir: str) -> str:
    rows = [json.loads(p.read_text()) for p in sorted((ROOT / results_dir).glob("*.json"))]
    if not rows:
        return f"no results in {results_dir}"
    keys = list(dict.fromkeys(k for row in rows for k in row))  # every column, in first-seen order
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(cell(k, row.get(k)) for k in keys) + " |" for row in rows]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python common/results.py <results folder>")
    print(table(sys.argv[1]))
