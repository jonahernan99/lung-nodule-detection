import numpy as np
import pytest

from lungnodule.detection_metrics import IOU_THRESHOLDS, average_precision, box_iou, map50_95


def test_box_iou():
    a = np.array([[0, 0, 10, 10], [0, 0, 0, 0]])
    b = np.array([[5, 0, 15, 10], [20, 20, 30, 30]])
    iou = box_iou(a, b)
    assert iou.shape == (2, 2)
    assert iou[0, 0] == pytest.approx(50 / 150)
    assert iou[0, 1] == 0 and iou[1, 0] == 0  # empty box: no division by zero


def test_perfect_predictions_score_one_at_every_threshold():
    targets = [[(10, 10, 20, 20)], [], [(0, 0, 8, 8), (30, 30, 40, 40)]]
    predictions = [[(*box, 0.9) for box in boxes] for boxes in targets]
    assert map50_95(predictions, targets) == (1.0, 1.0)
    assert IOU_THRESHOLDS[0] == 0.5 and IOU_THRESHOLDS[-1] == 0.95 and len(IOU_THRESHOLDS) == 10


def test_ranking_matters_false_positive_above_the_hit():
    targets = [[(0, 0, 10, 10)]]
    # A false positive scored above the true detection: precision 1/2 at recall 1.
    predictions = [[(50, 50, 60, 60, 0.9), (0, 0, 10, 10, 0.8)]]
    assert average_precision(predictions, targets) == pytest.approx(0.5)
    # The same boxes with the hit first: AP 1.
    swapped = [[(50, 50, 60, 60, 0.7), (0, 0, 10, 10, 0.8)]]
    assert average_precision(swapped, targets) == pytest.approx(1.0)


def test_recall_below_one_caps_the_area():
    targets = [[(0, 0, 10, 10)], [(0, 0, 10, 10)]]
    predictions = [[(0, 0, 10, 10, 0.9)], []]  # half the nodules found, with precision 1
    assert average_precision(predictions, targets) == pytest.approx(51 / 101)


def test_each_target_is_matched_once_and_loose_boxes_fail_strict_thresholds():
    targets = [[(0, 0, 10, 10)]]
    duplicates = [[(0, 0, 10, 10, 0.9), (0, 0, 10, 10, 0.8)]]
    assert average_precision(duplicates, targets) == pytest.approx(1.0)  # the duplicate ranks last
    loose = [[(0, 0, 10, 13, 0.9)]]  # IoU 100 / 130 = 0.77
    assert average_precision(loose, targets, 0.75) == 1.0
    assert average_precision(loose, targets, 0.80) == 0.0


def test_edge_cases():
    assert average_precision([[]], [[]]) == 0.0  # no targets
    assert average_precision([[]], [[(0, 0, 1, 1)]]) == 0.0  # no predictions
    with pytest.raises(ValueError):
        average_precision([[]], [])
