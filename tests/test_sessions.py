import pytest

from lungnodule.sessions import (
    STATE_FILE,
    copy_finished_run,
    copy_paused_run,
    find_finished_run,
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


RUN = "nodules-yolo26s-stack-seed1-test9"


def version_output(root, weights=b"weights"):
    """A notebook version's output: the weights inside the run folder."""
    run = root / "runs" / RUN
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "best.pt").write_bytes(weights)
    (run / "results.csv").write_text("epoch\n1\n")
    return run


def results_zip(root, weights=b"weights"):
    """The results zip downloaded from a version, unpacked: weights beside runs/<run>."""
    (root / "runs" / RUN).mkdir(parents=True)
    (root / "runs" / RUN / "results.csv").write_text("epoch\n1\n")
    (root / "weights").mkdir()
    (root / "weights" / "best.pt").write_bytes(weights)
    return root


def test_a_version_output_is_copied_whole(tmp_path):
    version_output(tmp_path / "input" / "notebook")
    best = copy_finished_run(tmp_path / "input", RUN, tmp_path / "work" / RUN)
    assert best == tmp_path / "work" / RUN / "weights" / "best.pt"
    assert best.read_bytes() == b"weights"
    assert (tmp_path / "work" / RUN / "results.csv").exists()


def test_a_downloaded_results_zip_gets_its_weights_put_back_in_the_run(tmp_path):
    results_zip(tmp_path / "input" / "lung_nodule_results_yolo26s_stack_seed1_test9")
    best = copy_finished_run(tmp_path / "input", RUN, tmp_path / "work" / RUN)
    assert best.read_bytes() == b"weights"
    assert (tmp_path / "work" / RUN / "results.csv").read_text() == "epoch\n1\n"


def test_weights_of_another_run_are_not_taken(tmp_path):
    other = tmp_path / "input" / "other"
    (other / "runs" / "nodules-yolo26s-stack-seed0-test9").mkdir(parents=True)
    (other / "runs" / "nodules-yolo26s-stack-seed0-test9" / "results.csv").write_text("x")
    (other / "weights").mkdir()
    (other / "weights" / "best.pt").write_bytes(b"seed 0")
    with pytest.raises(FileNotFoundError, match="found 0"):
        find_finished_run(tmp_path / "input", RUN)


def test_a_version_output_wins_over_its_own_zip_unpacked(tmp_path):
    version_output(tmp_path / "input" / "notebook", weights=b"version")
    results_zip(tmp_path / "input" / "notebook" / "unpacked", weights=b"zip")
    assert find_finished_run(tmp_path / "input", RUN).read_bytes() == b"version"


@pytest.mark.parametrize("layout", [version_output, results_zip])
def test_two_copies_in_the_same_layout_are_an_error(tmp_path, layout):
    layout(tmp_path / "input" / "first")
    layout(tmp_path / "input" / "second")
    with pytest.raises(FileNotFoundError, match="found 2"):
        find_finished_run(tmp_path / "input", RUN)
