"""Build the README's architecture comparison table from the committed results.

Every ``results/*/summary.json`` of a 2.5D run becomes one row: accuracy on
the 88 test scans and the run's cost. The table is generated rather than
typed so that the README cannot drift from the result files as runs are
added::

    python scripts/architecture_table.py            # print the table
    python scripts/architecture_table.py --check    # fail if README.md differs

A second, smaller table gives each architecture's mean CPM over its seeds and
the spread between them, the numbers the README's conclusions quote.

Runs recorded before notebook 0.12.0 have no evaluation time; their cell
shows a dash. A run whose summary has ``excluded_from_comparison`` (a failed
training, kept as a record) is left out, and the reason must be given.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "yolov5su": "YOLOv5su",
    "yolo26s": "YOLO26s",
    "rtdetr-l": "RT-DETR-L",
    "fasterrcnn": "Faster R-CNN",
}
HEADER = (
    "| Model | Seed | Sensitivity at 1/8 FP | at 1 FP | **CPM** (95% CI) "
    "| Parameters | Epochs (best) | Training | Evaluation per scan |\n"
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
)
MEANS_HEADER = "| Model | Seeds | Mean CPM | Spread between seeds |\n| --- | ---: | ---: | ---: |"


def load_runs(results_dir: Path) -> list[dict]:
    """The summaries of 2.5D runs, ordered by architecture, then seed."""
    runs = []
    for path in sorted(results_dir.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        # The first run predates the input setting: it used single gray slices.
        if summary.get("input", {}).get("mode", "gray") != "stack":
            continue
        if "excluded_from_comparison" in summary:
            if not str(summary["excluded_from_comparison"]).strip():
                raise ValueError(f"{path}: excluded_from_comparison needs a reason")
            continue
        architecture = summary["model"].get("architecture")
        if architecture not in NAMES:
            raise ValueError(f"{path}: unknown or missing model.architecture {architecture!r}")
        if "cost" not in summary:
            raise ValueError(f"{path}: no cost record")
        runs.append(summary)
    order = list(NAMES)
    return sorted(runs, key=lambda s: (order.index(s["model"]["architecture"]), s["model"]["seed"]))


def sensitivity_at(test: dict, rate: float) -> float:
    return test["sensitivities"][test["fp_rates"].index(rate)]


def row(summary: dict) -> str:
    model, cost, test = summary["model"], summary["cost"], summary["test"]
    interval = test["cpm_interval"]
    per_scan = cost["eval_seconds_per_scan"]
    cells = [
        NAMES[model["architecture"]],
        str(model["seed"]),
        f"{sensitivity_at(test, 0.125):.3f}",
        f"{sensitivity_at(test, 1.0):.3f}",
        f"{test['cpm']:.3f} ({interval['lower']:.3f}–{interval['upper']:.3f})",
        f"{model['parameters'] / 1e6:.1f} M",
        f"{model['epochs_run']} ({model['best_epoch']})",
        f"{cost['train_seconds'] / 3600:.1f} h ({cost['seconds_per_epoch']:.0f} s/epoch)",
        "–" if per_scan is None else f"{per_scan:.1f} s",
    ]
    return "| " + " | ".join(cells) + " |"


def means(runs: Sequence[dict]) -> str:
    """Mean CPM and spread (highest minus lowest) per architecture, in table order."""
    by_architecture: dict[str, list[float]] = {}
    for summary in runs:
        by_architecture.setdefault(summary["model"]["architecture"], []).append(
            summary["test"]["cpm"]
        )
    lines = [MEANS_HEADER]
    for architecture, cpms in by_architecture.items():
        spread = "–" if len(cpms) == 1 else f"{max(cpms) - min(cpms):.3f}"
        lines.append(
            f"| {NAMES[architecture]} | {len(cpms)} | {sum(cpms) / len(cpms):.3f} | {spread} |"
        )
    return "\n".join(lines)


def table(results_dir: Path = ROOT / "results") -> str:
    runs = load_runs(results_dir)
    if not runs:
        raise ValueError(f"No 2.5D runs in {results_dir}")
    return "\n".join([HEADER, *(row(summary) for summary in runs), "", means(runs)])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--check",
        type=Path,
        nargs="?",
        const=ROOT / "README.md",
        default=None,
        help="Fail unless this file (default README.md) contains the table",
    )
    args = parser.parse_args(argv)
    text = table(args.results)
    if args.check is None:
        print(text)
        return 0
    if text in args.check.read_text(encoding="utf-8"):
        print(f"{args.check.name}: architecture table is up to date")
        return 0
    print(f"{args.check.name}: architecture table differs; replace it with:\n\n{text}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
