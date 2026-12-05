import json

import pytest

from lungnodule.runinfo import TrainingHistory, read_training_history, write_run_info

HEADER = "epoch,time,train/box_loss,metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss"


def write_results(path, rows, header=HEADER):
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def test_reads_epochs_best_epoch_and_cumulative_time(tmp_path):
    results = write_results(
        tmp_path / "results.csv",
        [
            "1,94.8,2.4,0.55,0.238,2.06",
            "2,190.1,2.1,0.60,0.301,1.95",
            "3,287.5,2.0,0.62,0.299,1.97",
        ],
    )
    assert read_training_history(results) == TrainingHistory(3, 2, 0.301, 287.5)


def test_ties_go_to_the_earliest_epoch_and_padded_headers_are_read(tmp_path):
    padded = ",".join(f"  {name}" for name in HEADER.split(","))
    results = write_results(
        tmp_path / "results.csv",
        ["1,10,1,0.5,0.30,1", "2,20,1,0.5,0.30,1", "3,30,1,0.5,0.20,1"],
        header=padded,
    )
    history = read_training_history(results)
    assert (history.best_epoch, history.epochs_run, history.train_seconds) == (1, 3, 30.0)


def test_missing_columns_or_epochs_are_errors(tmp_path):
    with pytest.raises(ValueError, match="mAP50-95"):
        read_training_history(write_results(tmp_path / "a.csv", ["1,10"], header="epoch,time"))
    with pytest.raises(ValueError, match="No epochs"):
        read_training_history(write_results(tmp_path / "b.csv", []))


def test_run_info_records_cost_per_scan(tmp_path):
    history = TrainingHistory(71, 51, 0.31, 5544.0)
    info = write_run_info(
        tmp_path / "results" / "run.json",
        model="yolo26s",
        input_mode="stack",
        seed=1,
        history=history,
        parameters=9_500_000,
        eval_seconds=1320.04,
        test_scans=88,
        extra={"weights": "yolo26s.pt"},
    )
    saved = json.loads((tmp_path / "results" / "run.json").read_text(encoding="utf-8"))
    assert saved == info
    assert (saved["best_epoch"], saved["eval_seconds"], saved["eval_seconds_per_scan"]) == (
        51,
        1320.0,
        15.0,
    )
    assert saved["weights"] == "yolo26s.pt"
    with pytest.raises(ValueError):
        write_run_info(
            tmp_path / "x.json",
            model="m",
            input_mode="gray",
            seed=0,
            history=history,
            parameters=0,
            eval_seconds=1,
            test_scans=1,
        )
