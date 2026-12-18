"""Describe a training run: which model, how long it trained and what it cost.

Comparing architectures fairly needs more than the CPM: a model that scores
the same but trains three times longer, or is ten times larger, is a worse
choice. Ultralytics writes one row per epoch to ``results.csv``, with the
cumulative training time and the validation metrics; the best epoch is the one
with the highest fitness, which in Ultralytics 8.4 is the validation mAP50-95
(the epoch whose weights become ``best.pt``). ``write_run_info`` stores that
together with the model's size and the evaluation time in ``run.json``.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

FITNESS_COLUMN = "metrics/mAP50-95(B)"
TIME_COLUMN = "time"


@dataclass(frozen=True)
class TrainingHistory:
    epochs_run: int
    best_epoch: int
    """1-based, as in ``results.csv``; ties go to the earliest epoch, as in training."""
    best_fitness: float
    train_seconds: float
    """Cumulative training time after the last epoch, including validation, added up over
    every session of a run that was paused and resumed."""


def read_training_history(results_csv: str | Path) -> TrainingHistory:
    """Epochs, best epoch and training time from an Ultralytics ``results.csv``."""
    with Path(results_csv).open(encoding="utf-8", newline="") as handle:
        # Older Ultralytics versions pad column names with spaces.
        rows = [
            {key.strip(): value for key, value in row.items()} for row in csv.DictReader(handle)
        ]
    if not rows:
        raise ValueError(f"No epochs in {results_csv}")
    missing = {"epoch", FITNESS_COLUMN, TIME_COLUMN} - rows[0].keys()
    if missing:
        raise ValueError(f"{results_csv} lacks columns: {', '.join(sorted(missing))}")
    fitness = [float(row[FITNESS_COLUMN]) for row in rows]
    best = max(range(len(rows)), key=lambda i: (fitness[i], -i))
    return TrainingHistory(
        epochs_run=len(rows),
        best_epoch=int(float(rows[best]["epoch"])),
        best_fitness=fitness[best],
        train_seconds=cumulative_seconds([float(row[TIME_COLUMN]) for row in rows])[-1],
    )


def cumulative_seconds(times: list[float]) -> list[float]:
    """Training time after each epoch, counted across sessions.

    Ultralytics restarts its clock when a paused run is resumed, so ``time``
    falls back after the last epoch of each earlier session; that session's
    total is added to every later row. A run trained in one go is unchanged.
    """
    total, offset, previous = [], 0.0, 0.0
    for seconds in times:
        if seconds < previous:
            offset += previous
        total.append(offset + seconds)
        previous = seconds
    return total


def write_run_info(
    path: str | Path,
    *,
    model: str,
    input_mode: str,
    seed: int,
    history: TrainingHistory,
    parameters: int,
    eval_seconds: float,
    test_scans: int,
    extra: dict | None = None,
) -> dict:
    """Write ``run.json`` describing the run and return its content."""
    if parameters < 1 or test_scans < 1 or eval_seconds < 0:
        raise ValueError("parameters and test_scans must be positive, eval_seconds non-negative")
    info = {
        "model": model,
        "input_mode": input_mode,
        "seed": seed,
        **asdict(history),
        "parameters": parameters,
        "eval_seconds": round(eval_seconds, 1),
        "test_scans": test_scans,
        "eval_seconds_per_scan": round(eval_seconds / test_scans, 2),
        **(extra or {}),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info
