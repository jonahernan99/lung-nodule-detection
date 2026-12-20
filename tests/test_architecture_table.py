"""The README's architecture table must match the committed result files."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "architecture_table", ROOT / "scripts" / "architecture_table.py"
)
architecture_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(architecture_table)


def summary(architecture, seed, *, mode="stack", eval_per_scan=4.74, cost=True):
    data = {
        "input": {"mode": mode},
        "model": {
            "architecture": architecture,
            "seed": seed,
            "parameters": 10_009_784,
            "epochs_run": 68,
            "best_epoch": 48,
        },
        "test": {
            "fp_rates": [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
            "sensitivities": [0.6952, 0.8286, 0.8667, 0.9048, 0.9143, 0.9429, 0.9524],
            "cpm": 0.87211,
            "cpm_interval": {"lower": 0.81442, "upper": 0.92859},
        },
    }
    if cost:
        data["cost"] = {
            "train_seconds": 6716.74,
            "seconds_per_epoch": 98.8,
            "eval_seconds_per_scan": eval_per_scan,
        }
    return data


def write(results, name, data):
    (results / name).mkdir()
    (results / name / "summary.json").write_text(json.dumps(data), encoding="utf-8")


def test_row_formats_accuracy_and_cost():
    row = architecture_table.row(summary("yolo26s", 0))
    assert row == (
        "| YOLO26s | 0 | 0.695 | 0.905 | 0.872 (0.814–0.929) | 10.0 M | 68 (48) "
        "| 1.9 h (99 s/epoch) | 4.7 s |"
    )


def test_missing_evaluation_time_shows_a_dash():
    assert architecture_table.row(summary("yolov5su", 1, eval_per_scan=None)).endswith("| – |")


def test_only_2_5d_runs_ordered_by_architecture_then_seed(tmp_path):
    write(tmp_path, "a", summary("yolo26s", 1))
    write(tmp_path, "b", summary("yolov5su", 1))
    write(tmp_path, "c", summary("yolo26s", 0))
    write(tmp_path, "d", summary("yolov5su", 0, mode="gray"))
    first_run = summary("yolov5su", 0)
    del first_run["input"]  # the first run predates the input setting and used gray slices
    write(tmp_path, "e", first_run)
    runs = architecture_table.load_runs(tmp_path)
    assert [(r["model"]["architecture"], r["model"]["seed"]) for r in runs] == [
        ("yolov5su", 1),
        ("yolo26s", 0),
        ("yolo26s", 1),
    ]


def test_runs_without_architecture_or_cost_are_rejected(tmp_path):
    write(tmp_path, "a", summary("yolov9", 0))
    with pytest.raises(ValueError, match="architecture"):
        architecture_table.load_runs(tmp_path)
    (tmp_path / "a" / "summary.json").write_text(
        json.dumps(summary("yolo26s", 0, cost=False)), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="cost"):
        architecture_table.load_runs(tmp_path)


def test_readme_table_matches_the_results():
    assert architecture_table.main(["--check"]) == 0


def test_means_average_each_architecture_over_its_seeds():
    runs = [summary("yolov5su", 0), summary("yolov5su", 1), summary("fasterrcnn", 0)]
    runs[1]["test"]["cpm"] = 0.84629
    runs[2]["test"]["cpm"] = 0.75646
    assert architecture_table.means(runs).splitlines()[2:] == [
        "| YOLOv5su | 2 | 0.859 | 0.026 |",
        "| Faster R-CNN | 1 | 0.756 | – |",
    ]


def test_failed_runs_are_left_out_only_with_a_reason(tmp_path):
    write(tmp_path, "a", summary("yolo26s", 0))
    failed = summary("rtdetr-l", 0)
    failed["excluded_from_comparison"] = "training diverged after warmup"
    write(tmp_path, "b", failed)
    runs = architecture_table.load_runs(tmp_path)
    assert [r["model"]["architecture"] for r in runs] == ["yolo26s"]
    failed["excluded_from_comparison"] = " "
    (tmp_path / "b" / "summary.json").write_text(json.dumps(failed), encoding="utf-8")
    with pytest.raises(ValueError, match="reason"):
        architecture_table.load_runs(tmp_path)
