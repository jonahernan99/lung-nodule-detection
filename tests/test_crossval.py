import json

import pytest

from lungnodule.annotations import Nodule
from lungnodule.crossval import cross_validate, read_fold, validation_subset

SETTINGS = {"model": "yolo26s", "input_mode": "stack", "seed": 0}
INSIDE, OUTSIDE = (1.0, 1.0, 1.0), (50.0, 50.0, 50.0)


def write_fold(root, name, scans, candidates, **settings):
    """A fold directory as committed under results/."""
    path = root / name
    path.mkdir()
    (path / "run.json").write_text(json.dumps({**SETTINGS, **settings}), encoding="utf-8")
    (path / "test_scans.txt").write_text("\n".join(scans) + "\n", encoding="utf-8")
    rows = ["seriesuid,coordX,coordY,coordZ,probability"]
    rows += [f"{uid},{x},{y},{z},{p}" for uid, (x, y, z), p in candidates]
    (path / "candidates.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def annotations(*scans):
    return {uid: [Nodule(uid, (0.0, 0.0, 0.0), diameter_mm=10.0)] for uid in scans}


def test_validation_is_the_subset_before_the_test_subset():
    assert validation_subset(9) == 8  # the split all runs so far used
    assert validation_subset(0) == 9
    assert sorted(validation_subset(k) for k in range(10)) == list(range(10))
    with pytest.raises(ValueError, match="0 to 9"):
        validation_subset(10)


def test_folds_are_pooled_into_one_froc(tmp_path):
    a = write_fold(tmp_path, "a", ["s1", "s2"], [("s1", INSIDE, 0.9)], test_subset=0)
    b = write_fold(tmp_path, "b", ["s3"], [("s3", INSIDE, 0.8)], test_subset=1)
    result = cross_validate([read_fold(a), read_fold(b)], annotations("s1", "s3"), samples=50)
    assert (result.scans, result.nodules) == (3, 2)
    assert result.cpm == 1.0 and (result.cpm_lower, result.cpm_upper) == (1.0, 1.0)
    assert [f.test_subset for f in result.folds] == [0, 1]
    assert [(f.scans, f.nodules, f.cpm) for f in result.folds] == [(2, 1, 1.0), (1, 1, 1.0)]
    assert result.fold_cpm_mean == 1.0 and result.fold_cpm_sd == 0.0
    assert not result.complete
    report = result.as_dict()
    assert report["model"] == "yolo26s" and report["folds_scored"] == 2


def test_pooling_ranks_all_folds_candidates_together(tmp_path):
    # Fold a is perfect on its own. Fold b's false positive outranks fold a's nodule
    # once pooled, so the pooled CPM falls below the mean of the folds' CPMs.
    a = write_fold(tmp_path, "a", ["s1"], [("s1", INSIDE, 0.2)])
    b = write_fold(tmp_path, "b", ["s2"], [("s2", OUTSIDE, 0.9), ("s2", INSIDE, 0.8)])
    result = cross_validate([read_fold(a), read_fold(b)], annotations("s1", "s2"), samples=50)
    fold_a, fold_b = (f.cpm for f in result.folds)
    assert fold_a == 1.0 and fold_b < 1.0
    assert result.cpm < result.fold_cpm_mean


@pytest.mark.parametrize(
    ("second", "message"),
    [
        ({"scans": ["s2"], "seed": 1}, "differ in seed"),
        ({"scans": ["s1"]}, "tested in both"),
        ({"scans": ["s2"], "test_subset": 0}, "same subset"),
        ({"scans": ["s2"], "candidates": [("s9", INSIDE, 0.5)]}, "did not test"),
    ],
)
def test_folds_that_cannot_be_pooled_are_refused(tmp_path, second, message):
    a = write_fold(tmp_path, "a", ["s1"], [("s1", INSIDE, 0.9)], test_subset=0)
    scans = second.pop("scans")
    candidates = second.pop("candidates", [])
    b = write_fold(tmp_path, "b", scans, candidates, **second)
    with pytest.raises(ValueError, match=message):
        cross_validate([read_fold(a), read_fold(b)], annotations("s1", "s2"))


def test_a_fold_needs_its_three_files(tmp_path):
    path = write_fold(tmp_path, "a", ["s1"], [])
    (path / "test_scans.txt").unlink()
    with pytest.raises(FileNotFoundError, match="test_scans.txt"):
        read_fold(path)


def test_crossval_command_prints_and_writes_the_pooled_cpm(tmp_path, capsys):
    from lungnodule.cli import EXIT_ERROR, EXIT_OK, main

    a = write_fold(tmp_path, "a", ["s1"], [("s1", INSIDE, 0.9)], test_subset=8)
    b = write_fold(tmp_path, "b", ["s2"], [("s2", INSIDE, 0.7)], test_subset=9)
    ann = tmp_path / "annotations.csv"
    ann.write_text(
        "seriesuid,coordX,coordY,coordZ,diameter_mm\ns1,0,0,0,10\ns2,0,0,0,10\n", encoding="utf-8"
    )
    out = tmp_path / "crossval.json"
    args = ["crossval", "--fold", str(a), str(b), "--annotations", str(ann), "--samples", "20"]
    assert main([*args, "--out", str(out)]) == EXIT_OK
    captured = capsys.readouterr()
    assert "subset 8: 1 scans, 1 nodules, CPM 1.0000" in captured.out
    assert "Pooled CPM: 1.0000" in captured.out
    assert "not all ten subsets" in captured.err
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["folds_scored"] == 2 and saved["complete"] is False
    assert [f["test_subset"] for f in saved["folds"]] == [8, 9]
    assert main(["crossval", "--fold", str(a), str(a), "--annotations", str(ann)]) == EXIT_ERROR


def test_the_test_subset_can_come_from_the_folder_name(tmp_path):
    assert (
        read_fold(write_fold(tmp_path, "luna16-subset9-yolo26s-stack", ["s1"], [])).test_subset == 9
    )
    assert read_fold(write_fold(tmp_path, "luna16-subset3", ["s2"], [])).test_subset == 3
    assert read_fold(write_fold(tmp_path, "other", ["s3"], [])).test_subset is None
    path = write_fold(tmp_path, "luna16-subset4-x", ["s4"], [], test_subset=5)
    with pytest.raises(ValueError, match="named for subset 4"):
        read_fold(path)
