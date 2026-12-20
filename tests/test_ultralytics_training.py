"""Pausing and resuming Ultralytics training (lungnodule.ultralytics_training)."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from lungnodule.sessions import STATE_FILE, training_status
from lungnodule.ultralytics_training import STOPPER_FILE, SessionBudget, recipe_for


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def fake_trainer(tmp_path, *, epoch=0, epochs=100, stop=False, best_epoch=1):
    weights = tmp_path / "weights"
    weights.mkdir(exist_ok=True)
    (weights / "last.pt").write_bytes(b"checkpoint with optimizer")
    return SimpleNamespace(
        last=weights / "last.pt",
        epoch=epoch,
        epochs=epochs,
        stop=stop,
        stopper=SimpleNamespace(best_epoch=best_epoch, best_fitness=0.4),
    )


def run_epoch(budget, trainer, clock, seconds):
    budget.on_train_epoch_start(trainer)
    clock.now += seconds
    budget.on_model_save(trainer)


def test_pauses_when_the_next_epoch_would_pass_the_budget(tmp_path):
    clock = Clock()
    budget = SessionBudget(tmp_path, max_hours=1.0, clock=clock)
    trainer = fake_trainer(tmp_path)
    budget.on_train_start(trainer)
    for epoch in range(3):  # 3 x 1000 s; a fourth would end at 4000 s > 3600 s
        trainer.epoch = epoch
        run_epoch(budget, trainer, clock, 1000)
        assert trainer.stop is (epoch == 2)
    assert (tmp_path / "weights" / STATE_FILE).read_bytes() == b"checkpoint with optimizer"
    assert json.loads((tmp_path / "weights" / STOPPER_FILE).read_text()) == {
        "best_epoch": 1,
        "best_fitness": 0.4,
    }
    budget.on_train_end(trainer)
    assert training_status(tmp_path) == {
        "finished": False,
        "stopped": "time",
        "epoch": 3,
        "best_epoch": 1,
    }


def test_a_run_that_is_ending_anyway_is_not_paused(tmp_path):
    clock = Clock()
    budget = SessionBudget(tmp_path, max_hours=0.1, clock=clock)
    trainer = fake_trainer(tmp_path, epoch=24, stop=True, best_epoch=5)  # early stopping
    budget.on_train_start(trainer)
    run_epoch(budget, trainer, clock, 10_000)
    assert not (tmp_path / "weights" / STATE_FILE).exists()
    budget.on_train_end(trainer)
    assert training_status(tmp_path) == {
        "finished": True,
        "stopped": "patience",
        "epoch": 25,
        "best_epoch": 5,
    }


def test_without_a_budget_training_runs_to_the_end_and_clears_the_paused_state(tmp_path):
    clock = Clock()
    budget = SessionBudget(tmp_path, max_hours=None, clock=clock)
    trainer = fake_trainer(tmp_path, epoch=99, epochs=100, best_epoch=80)
    (tmp_path / "weights" / STATE_FILE).write_bytes(b"from the paused session")
    (tmp_path / "weights" / STOPPER_FILE).write_text("{}")
    budget.on_train_start(trainer)
    run_epoch(budget, trainer, clock, 1e9)
    assert trainer.stop is False
    budget.on_train_end(trainer)
    assert training_status(tmp_path)["stopped"] == "epochs"
    assert not (tmp_path / "weights" / STATE_FILE).exists()
    assert not (tmp_path / "weights" / STOPPER_FILE).exists()


def test_a_resumed_session_restores_the_early_stopping_counter(tmp_path):
    budget = SessionBudget(tmp_path, max_hours=9, stopper={"best_epoch": 30, "best_fitness": 0.41})
    trainer = fake_trainer(tmp_path, best_epoch=0)
    trainer.stopper.best_fitness = None
    budget.on_train_start(trainer)
    assert (trainer.stopper.best_epoch, trainer.stopper.best_fitness) == (30, 0.41)


def test_the_budget_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="max_hours"):
        SessionBudget(tmp_path, max_hours=0)


def test_rt_detr_trains_with_its_own_optimizer_and_yolo_with_ultralytics_choice():
    expected = {"optimizer": "AdamW", "lr0": 1e-4, "weight_decay": 1e-4, "warmup_bias_lr": 0.0}
    for name in ("rtdetr-l", "rtdetr-l.pt", "rtdetr-l.yaml", "/kaggle/input/rtdetr-l.pt"):
        assert recipe_for(name) == expected
    assert recipe_for("yolo26s") == recipe_for("yolov5su.pt") == {}
    recipe_for("rtdetr-l")["lr0"] = 1.0  # callers get a copy
    assert recipe_for("rtdetr-l")["lr0"] == 1e-4


def tiny_dataset(root):
    """Eight 64 px images with one box each, in the layout build_dataset writes."""
    from PIL import Image

    rng = np.random.default_rng(0)
    for split, count in (("train", 8), ("val", 4)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(count):
            image = rng.integers(0, 60, (64, 64, 3), dtype=np.uint8)
            image[24:40, 24:40] = 220
            Image.fromarray(image).save(root / "images" / split / f"{i}.png")
            (root / "labels" / split / f"{i}.txt").write_text("0 0.5 0.5 0.25 0.25\n")
    data = root / "data.yaml"
    data.write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames: ['nodule']\n"
    )
    return data


def epochs_in(results_csv):
    with results_csv.open(encoding="utf-8", newline="") as handle:
        return [int(float(row["epoch"])) for row in csv.DictReader(handle)]


def has_cuda():
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


@pytest.mark.parametrize(
    ("config", "device"),
    [
        ("yolov8n.yaml", "cpu"),
        ("rtdetr-l.yaml", "cpu"),
        # Faster R-CNN's first GPU resume failed where the CPU one passed; check the GPU too.
        pytest.param(
            "rtdetr-l.yaml",
            "0",
            marks=pytest.mark.skipif(not has_cuda(), reason="needs a CUDA GPU"),
        ),
    ],
)
def test_a_real_ultralytics_run_pauses_and_resumes_to_the_end(config, device, tmp_path):
    """Untrained models built from their configs (no download)."""
    pytest.importorskip("ultralytics")
    from lungnodule.ultralytics_training import train_ultralytics

    data = tiny_dataset(tmp_path / "dataset")
    run = tmp_path / "paused" / "run"
    settings = {"epochs": 3, "patience": 10, "batch": 4, "image_size": 64, "device": device}
    extra = {"workers": 0, "plots": False, "verbose": False}
    # Any epoch passes a budget of a few milliseconds: the run pauses after epoch 1.
    train_ultralytics(config, data, run, max_hours=1e-6, **settings, **extra)
    assert training_status(run)["finished"] is False
    assert training_status(run)["epoch"] == 1
    assert (run / "weights" / STATE_FILE).exists()
    assert epochs_in(run / "results.csv") == [1]

    resumed = tmp_path / "working" / "run"
    best = train_ultralytics(config, data, resumed, resume_from=run, device=device)
    status = training_status(resumed)
    assert status["finished"] is True and status["stopped"] == "epochs"
    assert epochs_in(resumed / "results.csv") == [1, 2, 3]
    assert best.exists()
    assert not (resumed / "weights" / STATE_FILE).exists()
