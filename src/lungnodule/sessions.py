"""Training split across sessions: the files that say whether a run paused or finished.

Kaggle stops a notebook version after 12 hours and keeps none of its output,
so a run that needs longer pauses before the limit and continues in a new
version that has the paused one as input. Both the Faster R-CNN loop
(``lungnodule.fasterrcnn``) and the Ultralytics models
(``lungnodule.ultralytics_training``) record the outcome the same way:

- ``<run>/training_state.json``: ``finished``, why training ``stopped``
  ("patience", "epochs" or "time" for a pause), the last ``epoch`` and the
  ``best_epoch``.
- ``<run>/weights/state.pt``: what is needed to continue, present only while
  the run is paused.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

#: Under ``weights/``: everything needed to continue a paused run. Removed once training finishes.
STATE_FILE = "state.pt"
#: Under the run folder: whether training finished or paused, see ``training_status``.
STATUS_FILE = "training_state.json"


def training_status(out_dir: str | Path) -> dict | None:
    """How a training run ended: ``finished`` (bool), ``stopped`` ("patience", "epochs" or
    "time" for a pause), the last ``epoch`` and the ``best_epoch``. None before any run."""
    path = Path(out_dir) / STATUS_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_status(out_dir: Path, *, finished: bool, stopped: str, epoch: int, best: int) -> None:
    status = {"finished": finished, "stopped": stopped, "epoch": epoch, "best_epoch": best}
    (out_dir / STATUS_FILE).write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def copy_paused_run(resume_from: str | Path, out_dir: str | Path) -> Path:
    """Copy a paused run into ``out_dir`` (a no-op if they are the same folder).

    On Kaggle the paused version's output is read-only input, so training
    continues in a writable copy. Returns ``out_dir``.
    """
    resume_from, out_dir = Path(resume_from), Path(out_dir)
    if not (resume_from / "weights" / STATE_FILE).exists():
        raise FileNotFoundError(f"No paused training to resume in {resume_from}")
    if resume_from.resolve() != out_dir.resolve():
        shutil.copytree(resume_from, out_dir, dirs_exist_ok=True)
    return out_dir


def find_finished_run(input_dir: str | Path, run_name: str) -> Path:
    """The ``best.pt`` of a finished run under ``input_dir``, in either layout it can come in.

    - A notebook version's output: ``runs/<run_name>/weights/best.pt``.
    - The results zip downloaded from a version: ``weights/best.pt`` beside
      ``runs/<run_name>/``, which holds the per-epoch history but not the weights.

    The first layout is looked for first, so a version output that also holds its
    own zip unpacked counts once. Within a layout exactly one copy must be present;
    evaluating whichever came first would hide a mix-up.
    """
    root = Path(input_dir)
    found = sorted(root.rglob(f"{run_name}/weights/best.pt"))
    if not found:
        found = sorted(
            path
            for path in root.rglob("weights/best.pt")
            if (path.parent.parent / "runs" / run_name / "results.csv").is_file()
        )
    if len(found) != 1:
        listed = "".join(f"\n{path}" for path in found)
        raise FileNotFoundError(
            f"Add exactly one finished version or results zip of {run_name} as Input; "
            f"found {len(found)}{listed}"
        )
    return found[0]


def copy_finished_run(input_dir: str | Path, run_name: str, out_dir: str | Path) -> Path:
    """Copy a finished run into ``out_dir`` as ``<out_dir>/weights/best.pt`` plus its history.

    Input folders are read-only on Kaggle, so the run is copied before evaluation
    writes next to it. Returns the copied ``best.pt``.
    """
    best = find_finished_run(input_dir, run_name)
    out_dir = Path(out_dir)
    if best.parent.parent.name == run_name:
        shutil.copytree(best.parent.parent, out_dir, dirs_exist_ok=True)
    else:
        shutil.copytree(best.parent.parent / "runs" / run_name, out_dir, dirs_exist_ok=True)
        (out_dir / "weights").mkdir(exist_ok=True)
        shutil.copy2(best, out_dir / "weights" / "best.pt")
    return out_dir / "weights" / "best.pt"
