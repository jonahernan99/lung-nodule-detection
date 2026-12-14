"""Faster R-CNN, a two-stage detector, trained on the same slices as the Ultralytics models.

YOLO and RT-DETR predict boxes in one pass. Faster R-CNN first proposes
regions likely to hold an object (the region proposal network), then
classifies and refines each one. It was a common choice in early LUNA16
work, so it is a natural reference for the YOLO models here.

The model is torchvision's ``fasterrcnn_resnet50_fpn_v2``, pretrained on COCO
like the Ultralytics models, with two changes:

- **Smaller anchors.** The default anchor sizes (32 to 512 px) suit everyday
  photos; nodules span about 4 to 60 px in 512 px slices, so the anchors
  are 8 to 128 px. The three aspect ratios are kept, which keeps the shape
  of the pretrained proposal head.
- **Two classes** (background and nodule) in the box predictor.

Training reads the dataset ``build_dataset`` writes for Ultralytics (PNG
slices and YOLO label files), keeps the epoch with the best validation
mAP50-95 (``lungnodule.detection_metrics``) as ``best.pt``, stops early with
the same patience, and writes ``results.csv`` with Ultralytics' column names,
so ``lungnodule.runinfo`` reads it unchanged. Augmentation is a horizontal
flip, torchvision's usual recipe, not Ultralytics' mosaic and color
augmentation: part of what is compared is each family's standard training.

Images reach the model in RGB order, as written to the PNGs: a gray slice
becomes three equal channels, a stacked slice keeps ``z - k``, ``z``, ``z + k``.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from lungnodule.detection_metrics import map50_95
from lungnodule.inference import Box, Detector

ANCHOR_SIZES = ((8,), (16,), (32,), (64,), (128,))
ASPECT_RATIOS = ((0.5, 1.0, 2.0),) * len(ANCHOR_SIZES)
RESULTS_COLUMNS = ("epoch", "time", "train/loss", "metrics/mAP50(B)", "metrics/mAP50-95(B)")
#: Under ``weights/``: everything needed to continue a paused run (model, optimizer, schedule,
#: random generators). Removed once training finishes.
STATE_FILE = "state.pt"
#: Under the run folder: whether training finished or paused, see ``training_status``.
STATUS_FILE = "training_state.json"


def _torch():
    try:
        import torch
        import torchvision
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "Faster R-CNN requires torch and torchvision: "
            "pip install 'lung-nodule-detection[train]'"
        ) from exc
    return torch, torchvision


def read_labels(path: str | Path, width: int, height: int) -> np.ndarray:
    """YOLO label lines (``class cx cy w h``, normalized) as (N, 4) pixel boxes ``x1 y1 x2 y2``.

    A missing or empty file means a slice without nodules.
    """
    path = Path(path)
    lines = path.read_text(encoding="utf-8").split("\n") if path.exists() else []
    boxes = []
    for line in lines:
        if not line.strip():
            continue
        _, cx, cy, w, h = (float(value) for value in line.split())
        boxes.append(
            [
                (cx - w / 2) * width,
                (cy - h / 2) * height,
                (cx + w / 2) * width,
                (cy + h / 2) * height,
            ]
        )
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


def image_tensor(image: np.ndarray):
    """A ``(H, W)`` or ``(H, W, 3)`` uint8 slice as a float ``(3, H, W)`` tensor in [0, 1]."""
    torch, _ = _torch()
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an (H, W) or (H, W, 3) image, got shape {image.shape}")
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0


class SliceDataset:
    """The PNG slices and labels of one split (``<dataset>/<split>/images``, ``.../labels``)."""

    def __init__(self, split_dir: str | Path, *, flip: bool = False) -> None:
        self.images = sorted((Path(split_dir) / "images").glob("*.png"))
        self.labels = Path(split_dir) / "labels"
        self.flip = flip
        if not self.images:
            raise FileNotFoundError(f"No PNG slices in {Path(split_dir) / 'images'}")

    def __len__(self) -> int:
        return len(self.images)

    def load(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """The slice as an RGB uint8 array and its boxes in pixels."""
        from PIL import Image

        with Image.open(self.images[index]) as file:
            image = np.asarray(file.convert("RGB"))
        height, width = image.shape[:2]
        return image, read_labels(self.labels / f"{self.images[index].stem}.txt", width, height)

    def __getitem__(self, index: int):
        torch, _ = _torch()
        image, boxes = self.load(index)
        if self.flip and random.random() < 0.5:
            width = image.shape[1]
            image = image[:, ::-1]
            boxes = boxes.copy()
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        target = {
            "boxes": torch.from_numpy(boxes),
            "labels": torch.ones(len(boxes), dtype=torch.int64),
        }
        return image_tensor(image), target


def _collate(batch):
    return tuple(zip(*batch, strict=True))


def build_faster_rcnn(*, pretrained: bool = True, image_size: int = 512):
    """Faster R-CNN (ResNet-50 FPN v2) with nodule-sized anchors and a two-class predictor.

    Images are kept at ``image_size`` instead of torchvision's default
    resizing to 800 px, like the 512 px the Ultralytics models train at.
    """
    torch, torchvision = _torch()
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
    )
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(
        weights=weights, weights_backbone=None, min_size=image_size, max_size=image_size
    )
    model.rpn.anchor_generator = AnchorGenerator(ANCHOR_SIZES, ASPECT_RATIOS)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    return model


def _predict(model, images, device) -> list[list[tuple[float, float, float, float, float]]]:
    torch, _ = _torch()
    with torch.no_grad():
        outputs = model([image.to(device) for image in images])
    return [
        [
            (*map(float, box), float(score))
            for box, score in zip(
                out["boxes"].cpu().numpy(), out["scores"].cpu().numpy(), strict=True
            )
        ]
        for out in outputs
    ]


def _seed_everything(seed: int) -> None:
    torch, _ = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_faster_rcnn(
    dataset_dir: str | Path,
    out_dir: str | Path,
    *,
    epochs: int = 100,
    patience: int = 20,
    batch: int = 8,
    learning_rate: float = 0.01,
    seed: int = 0,
    image_size: int = 512,
    pretrained: bool = True,
    device: str | None = None,
    workers: int = 2,
    progress: Callable[[dict], None] | None = None,
    max_hours: float | None = None,
    resume_from: str | Path | None = None,
) -> Path:
    """Train on ``<dataset>/train``, validate on ``<dataset>/val``, return the path of ``best.pt``.

    Writes ``results.csv`` (one row per epoch), ``weights/best.pt`` and
    ``weights/last.pt`` under ``out_dir``. SGD with momentum and a cosine
    learning-rate schedule; mixed precision on a GPU.

    Training can be split across sessions, for hosts that stop a job after a
    fixed time (Kaggle: 12 hours). With ``max_hours``, training pauses after
    the last epoch that fits in that many hours of this session, saving the
    full training state; ``resume_from`` (the ``out_dir`` of the paused run)
    continues from it with the same schedule, as if never stopped.
    ``training_status`` tells a paused run from a finished one.
    """
    torch, _ = _torch()
    if epochs < 1 or patience < 1 or batch < 1:
        raise ValueError("epochs, patience and batch must be at least 1")
    if max_hours is not None and max_hours <= 0:
        raise ValueError("max_hours must be positive")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    _seed_everything(seed)
    dataset_dir, out_dir = Path(dataset_dir), Path(out_dir)
    weights_dir = out_dir / "weights"
    recipe = {
        "epochs": epochs,
        "patience": patience,
        "batch": batch,
        "learning_rate": learning_rate,
        "seed": seed,
        "image_size": image_size,
    }
    if resume_from is not None:
        resume_from = Path(resume_from)
        if not (resume_from / "weights" / STATE_FILE).exists():
            raise FileNotFoundError(f"No paused training to resume in {resume_from}")
        if resume_from.resolve() != out_dir.resolve():
            shutil.copytree(resume_from, out_dir, dirs_exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    train_set = SliceDataset(dataset_dir / "train", flip=True)
    val_set = SliceDataset(dataset_dir / "val")
    loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        collate_fn=_collate,
        generator=torch.Generator().manual_seed(seed),
    )
    val_targets = [val_set.load(i)[1].tolist() for i in range(len(val_set))]

    model = build_faster_rcnn(pretrained=pretrained, image_size=image_size).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=learning_rate, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    config = {"image_size": image_size, "anchor_sizes": ANCHOR_SIZES, "seed": seed}

    results = out_dir / "results.csv"
    best_fitness, best_epoch, first_epoch, earlier_seconds = -1.0, 0, 1, 0.0
    if resume_from is not None:
        # The file is written by this function, so loading more than tensors is safe. Load to
        # the CPU: random generator states must be CPU tensors, and load_state_dict moves the
        # model and optimizer tensors to the device of the parameters.
        state = torch.load(weights_dir / STATE_FILE, map_location="cpu", weights_only=False)
        if state["recipe"] != recipe:
            raise ValueError(
                f"Resuming needs the same settings as the paused run: {state['recipe']}"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        loader.generator.set_state(state["loader_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        best_fitness, best_epoch = state["best_fitness"], state["best_epoch"]
        first_epoch, earlier_seconds = state["epoch"] + 1, state["seconds"]
        _keep_rows(results, state["epoch"])
    else:
        with results.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow(RESULTS_COLUMNS)
    start = time.perf_counter()
    stopped = "epochs"
    for epoch in range(first_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total, steps = 0.0, 0
        for images, targets in loader:
            images = [image.to(device) for image in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = sum(model(images, targets).values())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total, steps = total + loss.item(), steps + 1
        scheduler.step()

        model.eval()
        model.roi_heads.score_thresh = 0.001  # keep weak boxes so the curve reaches high recall
        predictions = []
        for first in range(0, len(val_set), batch):
            images = [val_set[i][0] for i in range(first, min(first + batch, len(val_set)))]
            predictions.extend(_predict(model, images, device))
        map50, fitness = map50_95(predictions, val_targets)
        row = {
            "epoch": epoch,
            "time": round(earlier_seconds + time.perf_counter() - start, 2),
            "train/loss": round(total / max(steps, 1), 5),
            "metrics/mAP50(B)": round(map50, 5),
            "metrics/mAP50-95(B)": round(fitness, 5),
        }
        with results.open("a", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow([row[column] for column in RESULTS_COLUMNS])
        checkpoint = {"model": model.state_dict(), "epoch": epoch, **config}
        torch.save(checkpoint, weights_dir / "last.pt")
        if fitness > best_fitness:
            best_fitness, best_epoch = fitness, epoch
            torch.save(checkpoint, weights_dir / "best.pt")
        if progress is not None:
            progress(row)
        if epoch - best_epoch >= patience:
            stopped = "patience"
            break
        session = time.perf_counter() - start
        epoch_seconds = time.perf_counter() - epoch_start
        if epoch < epochs and max_hours is not None and session + epoch_seconds > max_hours * 3600:
            _save_state(
                weights_dir / STATE_FILE,
                {
                    "recipe": recipe,
                    "epoch": epoch,
                    "seconds": earlier_seconds + session,
                    "best_fitness": best_fitness,
                    "best_epoch": best_epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "loader_rng": loader.generator.get_state(),
                    "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if use_amp else None,
                },
            )
            _write_status(out_dir, finished=False, stopped="time", epoch=epoch, best=best_epoch)
            return weights_dir / "best.pt"
    (weights_dir / STATE_FILE).unlink(missing_ok=True)
    last = epoch if first_epoch <= epochs else first_epoch - 1
    _write_status(out_dir, finished=True, stopped=stopped, epoch=last, best=best_epoch)
    return weights_dir / "best.pt"


def training_status(out_dir: str | Path) -> dict | None:
    """How a training run ended: ``finished`` (bool), ``stopped`` ("patience", "epochs" or
    "time" for a pause), the last ``epoch`` and the ``best_epoch``. None before any run."""
    path = Path(out_dir) / STATUS_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write_status(out_dir: Path, *, finished: bool, stopped: str, epoch: int, best: int) -> None:
    status = {"finished": finished, "stopped": stopped, "epoch": epoch, "best_epoch": best}
    (out_dir / STATUS_FILE).write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def _save_state(path: Path, state: dict) -> None:
    """Write to a temporary name first, so a job killed mid-write leaves no partial state."""
    torch, _ = _torch()
    partial = path.with_suffix(".partial")
    torch.save(state, partial)
    partial.replace(path)


def _keep_rows(results: Path, last_epoch: int) -> None:
    """Drop rows after ``last_epoch``: epochs a session finished after its saved state."""
    with results.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    kept = [rows[0], *(row for row in rows[1:] if int(row[0]) <= last_epoch)]
    with results.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(kept)


def faster_rcnn_detector(
    weights: str | Path, *, confidence: float = 0.01, device: str | None = None
) -> Detector:
    """Wrap trained Faster R-CNN weights as a ``Detector`` (boxes as center, size, confidence)."""
    torch, _ = _torch()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(weights, map_location=device, weights_only=True)
    model = build_faster_rcnn(pretrained=False, image_size=checkpoint["image_size"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    model.roi_heads.score_thresh = confidence

    def detect(images: Sequence[np.ndarray]) -> list[list[Box]]:
        results = _predict(model, [image_tensor(image) for image in images], device)
        return [
            [
                ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, score)
                for x1, y1, x2, y2, score in boxes
            ]
            for boxes in results
        ]

    return detect
