"""Faster R-CNN on a tiny synthetic dataset, on the CPU. Skipped without torchvision."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
Image = pytest.importorskip("PIL.Image")

from lungnodule.fasterrcnn import (  # noqa: E402
    ANCHOR_SIZES,
    SliceDataset,
    build_faster_rcnn,
    faster_rcnn_detector,
    image_tensor,
    read_labels,
    train_faster_rcnn,
)
from lungnodule.runinfo import read_training_history  # noqa: E402

SIZE = 64


def write_split(root, split, count, *, stacked=False):
    """Slices with one bright square (a "nodule") each, labelled like build_dataset does."""
    (root / split / "images").mkdir(parents=True)
    (root / split / "labels").mkdir(parents=True)
    rng = np.random.default_rng(len(split))
    for i in range(count):
        image = rng.integers(0, 40, (SIZE, SIZE), dtype=np.uint8)
        x, y = 10 + 4 * i % 40, 12 + 3 * i % 36
        image[y : y + 12, x : x + 12] = 220
        if stacked:
            image = np.stack([image, image, image], axis=2)
        Image.fromarray(image).save(root / split / "images" / f"s{i}.png")
        cx, cy, w = (x + 6) / SIZE, (y + 6) / SIZE, 12 / SIZE
        (root / split / "labels" / f"s{i}.txt").write_text(f"0 {cx} {cy} {w} {w}\n")
    # A slice without nodules, with an empty label file, as build_dataset writes.
    Image.fromarray(np.zeros((SIZE, SIZE), dtype=np.uint8)).save(
        root / split / "images" / "neg.png"
    )
    (root / split / "labels" / "neg.txt").write_text("")


@pytest.fixture
def dataset(tmp_path):
    write_split(tmp_path / "dataset", "train", 6)
    write_split(tmp_path / "dataset", "val", 3)
    return tmp_path / "dataset"


def test_read_labels_converts_yolo_lines_to_pixel_corners(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("0 0.5 0.25 0.1 0.2\n\n")
    np.testing.assert_allclose(read_labels(path, 100, 200), [[45, 30, 55, 70]])
    assert read_labels(tmp_path / "missing.txt", 100, 100).shape == (0, 4)


def test_dataset_returns_rgb_tensors_and_flips_boxes_with_the_image(dataset):
    items = SliceDataset(dataset / "train")
    assert len(items) == 7
    image, target = items[0]
    assert image.shape == (3, SIZE, SIZE) and image.max() <= 1
    assert target["boxes"].shape == (0, 4)  # "neg" sorts first and has no nodule
    flipped = SliceDataset(dataset / "train", flip=True)
    torch.manual_seed(0)
    import random

    random.seed(1)  # random() < 0.5 on the first call with this seed
    image, target = flipped[1]
    original, boxes = items.load(1)
    x1, _, x2, _ = boxes[0]
    np.testing.assert_allclose(target["boxes"][0, [0, 2]].numpy(), [SIZE - x2, SIZE - x1])
    np.testing.assert_allclose(image[0].numpy(), original[:, ::-1, 0] / 255.0, atol=1e-6)
    with pytest.raises(FileNotFoundError):
        SliceDataset(dataset / "test")


def test_image_tensor_repeats_gray_and_keeps_rgb_order():
    gray = np.arange(16, dtype=np.uint8).reshape(4, 4)
    assert torch.equal(image_tensor(gray)[0], image_tensor(gray)[2])
    stacked = np.stack([np.zeros((4, 4)), np.ones((4, 4)) * 255, np.zeros((4, 4))], 2)
    assert image_tensor(stacked.astype(np.uint8))[1].max() == 1.0  # channel order unchanged
    with pytest.raises(ValueError):
        image_tensor(np.zeros((4, 4, 2), dtype=np.uint8))


def test_model_has_nodule_sized_anchors_and_two_classes():
    model = build_faster_rcnn(pretrained=False, image_size=SIZE)
    assert model.rpn.anchor_generator.sizes == ANCHOR_SIZES
    assert model.roi_heads.box_predictor.cls_score.out_features == 2
    assert model.transform.min_size == (SIZE,) and model.transform.max_size == SIZE


def test_training_writes_ultralytics_style_results_and_a_usable_detector(dataset, tmp_path):
    rows = []
    best = train_faster_rcnn(
        dataset,
        tmp_path / "run",
        epochs=2,
        patience=5,
        batch=4,
        image_size=SIZE,
        pretrained=False,
        device="cpu",
        workers=0,
        progress=rows.append,
    )
    assert best.exists() and (tmp_path / "run" / "weights" / "last.pt").exists()
    history = read_training_history(tmp_path / "run" / "results.csv")
    assert history.epochs_run == 2 and [row["epoch"] for row in rows] == [1, 2]
    assert 0 <= history.best_fitness <= 1

    detect = faster_rcnn_detector(best, confidence=0.0, device="cpu")
    gray = np.zeros((SIZE, SIZE), dtype=np.uint8)
    results = detect([gray, np.stack([gray] * 3, axis=2)])
    assert len(results) == 2
    for boxes in results:
        assert all(len(box) == 5 and box[2] >= 0 and box[3] >= 0 for box in boxes)


def test_training_arguments_are_checked(dataset, tmp_path):
    with pytest.raises(ValueError):
        train_faster_rcnn(dataset, tmp_path / "run", epochs=0, pretrained=False, device="cpu")
