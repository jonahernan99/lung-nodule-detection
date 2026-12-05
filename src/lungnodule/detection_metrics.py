"""Slice-level average precision, to pick the best epoch of models trained outside Ultralytics.

Ultralytics keeps the epoch with the highest validation mAP50-95 as
``best.pt``. Training Faster R-CNN with the same rule needs the same metric:
the COCO-style average precision, the area under the precision-recall curve
sampled at 101 recall points, averaged over IoU thresholds 0.50, 0.55, ...,
0.95. There is one class (nodule), so mAP equals AP.

Implementation details differ slightly from Ultralytics' (interpolation of the
curve), so values are close to but not identical with the ``mAP50-95`` that
Ultralytics reports. They only choose a model's best epoch; models are
compared on the scan-level CPM.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: (x1, y1, x2, y2, score) for predictions, (x1, y1, x2, y2) for ground truth, in pixels.
Prediction = tuple[float, float, float, float, float]
Target = tuple[float, float, float, float]

IOU_THRESHOLDS = tuple(np.round(np.arange(0.5, 0.96, 0.05), 2))
RECALL_POINTS = np.linspace(0, 1, 101)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in ``a`` (N, 4) and every box in ``b`` (M, 4), as (N, M)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).clip(0).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).clip(0).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def average_precision(
    predictions: Sequence[Sequence[Prediction]],
    targets: Sequence[Sequence[Target]],
    iou_threshold: float = 0.5,
) -> float:
    """COCO-style AP at one IoU threshold, over a set of images.

    ``predictions[i]`` and ``targets[i]`` belong to image ``i``. Predictions
    are matched in order of decreasing score, each to the unmatched target it
    overlaps most, if that overlap reaches ``iou_threshold``. With no targets
    at all the AP is 0.
    """
    if len(predictions) != len(targets):
        raise ValueError("Need one list of predictions per image")
    total = sum(len(boxes) for boxes in targets)
    if total == 0:
        return 0.0
    ranked = sorted(
        ((pred[4], image, pred[:4]) for image, preds in enumerate(predictions) for pred in preds),
        key=lambda item: -item[0],
    )
    matched = [np.zeros(len(boxes), dtype=bool) for boxes in targets]
    true_positive = np.zeros(len(ranked))
    for rank, (_, image, box) in enumerate(ranked):
        if not len(targets[image]):
            continue
        overlaps = box_iou(np.array([box]), np.array(targets[image]))[0]
        overlaps[matched[image]] = -1
        best = int(np.argmax(overlaps))
        if overlaps[best] >= iou_threshold:
            matched[image][best] = True
            true_positive[rank] = 1
    if not len(ranked):
        return 0.0
    tp = np.cumsum(true_positive)
    recall = tp / total
    precision = tp / np.arange(1, len(ranked) + 1)
    # Precision envelope: the best precision at this recall or any higher one.
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    positions = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.where(
        positions < len(envelope), envelope[np.minimum(positions, len(envelope) - 1)], 0
    )
    return float(sampled.mean())


def map50_95(
    predictions: Sequence[Sequence[Prediction]], targets: Sequence[Sequence[Target]]
) -> tuple[float, float]:
    """(AP at IoU 0.5, mean AP over IoU 0.50 to 0.95)."""
    values = [average_precision(predictions, targets, t) for t in IOU_THRESHOLDS]
    return values[0], float(np.mean(values))
