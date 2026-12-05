"""Eigen-CAM with a real (untrained) Ultralytics model. Skipped without ultralytics."""

import numpy as np
import pytest

ultralytics = pytest.importorskip("ultralytics")

from lungnodule.explain import ultralytics_explainer  # noqa: E402


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    """An untrained YOLOv8n saved to disk, built from its config (no download)."""
    path = tmp_path_factory.mktemp("weights") / "untrained.pt"
    model = ultralytics.YOLO("yolov8n.yaml")
    model.save(str(path))
    return str(path)


@pytest.mark.parametrize("scale", ["p3", "p5"])
def test_explainer_returns_a_map_the_size_of_the_slice(weights, scale):
    explain = ultralytics_explainer(weights, scale=scale, image_size=64, device="cpu")
    image = np.zeros((64, 64), dtype=np.uint8)
    image[20:30, 30:40] = 200
    boxes, cam = explain(image)
    assert cam.shape == (64, 64)
    assert cam.min() >= 0 and cam.max() <= 1
    assert all(len(box) == 5 for box in boxes)


def test_explainer_accepts_stacked_slices_and_runs_repeatedly(weights):
    explain = ultralytics_explainer(weights, image_size=64, device="cpu")
    rng = np.random.default_rng(0)
    first = explain(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))[1]
    second = explain(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))[1]
    assert first.shape == second.shape == (64, 64)
    assert not np.allclose(first, second)  # the hook captures each new image


def test_explainer_rejects_non_square_slices_and_unknown_scales(weights):
    with pytest.raises(ValueError, match="scale"):
        ultralytics_explainer(weights, scale="p6")
    explain = ultralytics_explainer(weights, image_size=64, device="cpu")
    with pytest.raises(ValueError, match="square"):
        explain(np.zeros((64, 32), dtype=np.uint8))


def test_local_explainer_maps_only_the_window_around_the_center(weights):
    explain = ultralytics_explainer(weights, image_size=64, device="cpu", window=1)
    image = np.random.default_rng(0).integers(0, 255, (64, 64), dtype=np.uint8)
    _, local = explain(image, center=(8.0, 8.0))
    _, whole = explain(image)  # without a center the map covers the slice
    assert local[40:, 40:].max() == 0
    assert whole.shape == local.shape == (64, 64)
    with pytest.raises(ValueError, match="window"):
        ultralytics_explainer(weights, window=0)


@pytest.mark.parametrize("config", ["yolo26n.yaml", "rtdetr-l.yaml"])
def test_newer_architectures_load_detect_and_explain(config, tmp_path):
    from lungnodule.inference import load_architecture, ultralytics_detector

    model = load_architecture(config)
    assert type(model).__name__ == ("RTDETR" if config.startswith("rtdetr") else "YOLO")
    path = tmp_path / "untrained.pt"
    model.save(str(path))
    image = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    boxes = ultralytics_detector(str(path), image_size=64, device="cpu")([image, image[:, :, 0]])
    assert len(boxes) == 2 and all(len(box) == 5 for box in boxes[0])
    _, cam = ultralytics_explainer(str(path), image_size=64, device="cpu")(image)
    assert cam.shape == (64, 64)


def test_unknown_architectures_are_rejected():
    from lungnodule.inference import ARCHITECTURES, load_architecture

    assert set(ARCHITECTURES) == {"yolov5su", "yolo26s", "rtdetr-l"}
    with pytest.raises(ValueError, match="Unknown architecture"):
        load_architecture("yolo99")
