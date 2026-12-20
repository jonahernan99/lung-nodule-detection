"""Train an Ultralytics model (YOLO or RT-DETR) in sessions that pause before a time limit.

Kaggle stops a notebook version after 12 hours and keeps none of its output.
RT-DETR-L trains several times slower per epoch than the YOLO models, so a
full run may not fit. ``train_ultralytics`` trains as ``model.train`` does,
and with ``max_hours`` it pauses after the last epoch that fits in that many
hours of the session, the same rule as ``lungnodule.fasterrcnn``:

- After each epoch's checkpoint is written, if training is not already
  ending (early stopping or the last epoch) and the next epoch would pass
  the budget, ``last.pt`` is copied to ``weights/state.pt`` before
  Ultralytics strips its optimizer, and training stops.
- ``resume_from`` (the paused run's folder) continues with Ultralytics' own
  resume: weights, EMA, optimizer, learning-rate schedule and the
  early-stopping counter carry over.

Unlike the Faster R-CNN loop, Ultralytics does not save its random
generators, so the data order and augmentation after a resume differ from
an uninterrupted run: a resumed run is a fair continuation, not a bit-exact
replay. The run folder's ``training_state.json`` (``lungnodule.sessions``)
tells a paused run from a finished one.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

from lungnodule.sessions import STATE_FILE, copy_paused_run, write_status

#: Under ``weights/`` while paused: the early-stopping counter, restored on resume even by
#: Ultralytics versions whose checkpoints do not carry it.
STOPPER_FILE = "early_stopping.json"

#: Optimizer settings that replace Ultralytics' automatic choice for an architecture.
#: With ``optimizer="auto"`` Ultralytics trains every model with MuSGD at lr0 0.01 on a
#: dataset this size; RT-DETR-L's validation mAP50-95 collapsed with it when warmup ended on
#: both seeds (0.309 -> 0.008 and 0.129 -> 0.004), and only one recovered, without settling
#: (results/luna16-subset9-rtdetr-l-stack-auto-optimizer-seed1). RT-DETR's own recipe
#: (Zhao et al., 2024) trains with AdamW at 1e-4 and weight decay 1e-4. Its lower learning
#: rate for the backbone and its gradient clipping at 0.1 have no Ultralytics setting and are
#: not reproduced. Bias warmup starts at zero, as Ultralytics does for its automatic choice;
#: its default of 0.1 would be a thousand times RT-DETR's learning rate.
RECIPES = {
    "rtdetr-l": {"optimizer": "AdamW", "lr0": 1e-4, "weight_decay": 1e-4, "warmup_bias_lr": 0.0},
}


class SessionBudget:
    """Ultralytics callbacks that pause training before ``max_hours`` of this session.

    Register each ``on_*`` method under the event of the same name. ``clock``
    returns seconds and is replaceable for tests.
    """

    def __init__(
        self,
        out_dir: str | Path,
        max_hours: float | None,
        *,
        stopper: dict | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if max_hours is not None and max_hours <= 0:
            raise ValueError("max_hours must be positive")
        self.out_dir = Path(out_dir)
        self.max_hours = max_hours
        self.stopper = stopper
        self.clock = clock
        self.session_start = self.epoch_start = clock()
        self.paused_after: int | None = None

    def on_train_start(self, trainer) -> None:
        self.session_start = self.clock()
        if self.stopper is not None:
            # Ultralytics restores this from the checkpoint too; setting it again keeps
            # resuming correct whatever the installed version does.
            trainer.stopper.best_epoch = self.stopper["best_epoch"]
            trainer.stopper.best_fitness = self.stopper["best_fitness"]

    def on_train_epoch_start(self, trainer) -> None:
        self.epoch_start = self.clock()

    def on_model_save(self, trainer) -> None:
        if trainer.stop or self.max_hours is None:
            return  # finishing anyway (early stopping or last epoch), or no budget
        now = self.clock()
        session, epoch_seconds = now - self.session_start, now - self.epoch_start
        if session + epoch_seconds <= self.max_hours * 3600:
            return
        weights = self.out_dir / "weights"
        partial = weights / (STATE_FILE + ".partial")
        shutil.copyfile(trainer.last, partial)  # before final_eval strips the optimizer
        partial.replace(weights / STATE_FILE)
        stopper = {
            "best_epoch": trainer.stopper.best_epoch,
            "best_fitness": trainer.stopper.best_fitness,
        }
        (weights / STOPPER_FILE).write_text(json.dumps(stopper) + "\n", encoding="utf-8")
        self.paused_after = trainer.epoch + 1
        trainer.stop = True

    def on_train_end(self, trainer) -> None:
        best = int(trainer.stopper.best_epoch)
        if self.paused_after is not None:
            write_status(
                self.out_dir, finished=False, stopped="time", epoch=self.paused_after, best=best
            )
            return
        for name in (STATE_FILE, STOPPER_FILE):
            (self.out_dir / "weights" / name).unlink(missing_ok=True)
        epoch = trainer.epoch + 1
        stopped = "epochs" if epoch >= trainer.epochs else "patience"
        write_status(self.out_dir, finished=True, stopped=stopped, epoch=epoch, best=best)

    def register(self, model) -> None:
        for event in ("on_train_start", "on_train_epoch_start", "on_model_save", "on_train_end"):
            model.add_callback(event, getattr(self, event))


def recipe_for(architecture: str) -> dict:
    """Settings from ``RECIPES`` for a name or a weights/config path (empty: Ultralytics' own)."""
    return dict(RECIPES.get(Path(architecture).stem, {}))


def _model_class(architecture: str):
    try:
        from ultralytics import RTDETR, YOLO
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "Training a model requires: pip install 'lung-nodule-detection[train]'"
        ) from exc
    return RTDETR if Path(architecture).name.startswith("rtdetr") else YOLO


def train_ultralytics(
    architecture: str,
    data_yaml: str | Path,
    out_dir: str | Path,
    *,
    epochs: int = 100,
    patience: int = 20,
    batch: int = 16,
    seed: int = 0,
    image_size: int = 512,
    max_hours: float | None = None,
    resume_from: str | Path | None = None,
    device: str | None = None,
    **train_args,
) -> Path:
    """Train ``architecture`` (a name from ``lungnodule.inference.ARCHITECTURES`` or a
    .pt/.yaml path) and return the path of ``best.pt`` under ``out_dir``.

    ``train_args`` go to Ultralytics' ``model.train`` (e.g. ``hsv_h=0.0``),
    after the architecture's entry in ``RECIPES``, which they can override.
    When resuming, the paused run's settings are used, so only ``data_yaml``,
    ``out_dir``, ``max_hours`` and ``device`` apply.
    """
    from lungnodule.inference import load_architecture

    out_dir = Path(out_dir)
    weights = out_dir / "weights"
    device_arg = {} if device is None else {"device": device}
    if resume_from is None:
        model = load_architecture(architecture)
        SessionBudget(out_dir, max_hours).register(model)
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=image_size,
            batch=batch,
            seed=seed,
            patience=patience,
            project=str(out_dir.parent),
            name=out_dir.name,
            exist_ok=True,
            **device_arg,
            **{**recipe_for(architecture), **train_args},
        )
    else:
        copy_paused_run(resume_from, out_dir)
        shutil.copyfile(weights / STATE_FILE, weights / "last.pt")
        stopper_file = weights / STOPPER_FILE
        stopper = json.loads(stopper_file.read_text(encoding="utf-8"))
        model = _model_class(architecture)(str(weights / "last.pt"))
        SessionBudget(out_dir, max_hours, stopper=stopper).register(model)
        model.train(resume=True, data=str(data_yaml), save_dir=str(out_dir), **device_arg)
    return weights / "best.pt"
