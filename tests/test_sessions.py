import pytest

from lungnodule.sessions import (
    STATE_FILE,
    copy_paused_run,
    training_status,
    write_status,
)


def test_status_round_trips_and_is_none_before_any_run(tmp_path):
    assert training_status(tmp_path) is None
    write_status(tmp_path, finished=False, stopped="time", epoch=40, best=30)
    assert training_status(tmp_path) == {
        "finished": False,
        "stopped": "time",
        "epoch": 40,
        "best_epoch": 30,
    }


def test_copy_paused_run_needs_a_saved_state(tmp_path):
    with pytest.raises(FileNotFoundError, match="paused"):
        copy_paused_run(tmp_path / "missing", tmp_path / "out")


def test_copy_paused_run_copies_into_a_writable_folder_once(tmp_path):
    paused = tmp_path / "input" / "run"
    (paused / "weights").mkdir(parents=True)
    (paused / "weights" / STATE_FILE).write_bytes(b"state")
    (paused / "results.csv").write_text("epoch,time\n1,10\n", encoding="utf-8")
    out = copy_paused_run(paused, tmp_path / "working" / "run")
    assert (out / "weights" / STATE_FILE).read_bytes() == b"state"
    assert (out / "results.csv").exists()
    assert copy_paused_run(out, out) == out  # resuming in place copies nothing
