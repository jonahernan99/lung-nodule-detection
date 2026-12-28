import pytest

from lungnodule.folds import (
    EXCLUDED,
    check_patient_leaks,
    find_scans,
    load_luna16_patients,
    load_patient_ids,
    separate_patients,
    split_by_subset,
)


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("header", encoding="utf-8")
    return path


def test_find_scans_reads_subset_from_folder_names(tmp_path):
    touch(tmp_path / "subset0" / "1.2.3.mhd")
    touch(tmp_path / "subset9" / "nested" / "4.5.6.mhd")
    touch(tmp_path / "subset0" / "1.2.3.raw")  # image data files are ignored

    scans = find_scans(tmp_path)

    assert {uid: subset for uid, (subset, _) in scans.items()} == {"1.2.3": 0, "4.5.6": 9}
    assert scans["4.5.6"][1].name == "4.5.6.mhd"


def test_root_folder_name_is_not_mistaken_for_a_subset(tmp_path):
    root = tmp_path / "subset5"
    touch(root / "subset1" / "1.2.3.mhd")
    assert find_scans(root)["1.2.3"][0] == 1


def test_lung_masks_outside_subsets_are_ignored(tmp_path):
    # Layout of the full LUNA16 download on Kaggle: nested subsets plus masks.
    touch(tmp_path / "subset0" / "subset0" / "1.2.3.mhd")
    touch(tmp_path / "seg-lungs-LUNA16" / "seg-lungs-LUNA16" / "1.2.3.mhd")
    scans = find_scans(tmp_path)
    assert list(scans) == ["1.2.3"]
    assert "subset0" in scans["1.2.3"][1].parts


def test_scan_in_two_subsets_is_rejected(tmp_path):
    touch(tmp_path / "subset0" / "1.2.3.mhd")
    touch(tmp_path / "subset1" / "1.2.3.mhd")
    with pytest.raises(ValueError, match="appears in subset0 and subset1"):
        find_scans(tmp_path)


def test_empty_folder_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="No .mhd scans"):
        find_scans(tmp_path)


def test_split_by_subset():
    subsets = {"a": 0, "b": 1, "c": 8, "d": 9, "e": 9}
    assert split_by_subset(subsets, test_subset=9, val_subset=8) == {
        "a": "train",
        "b": "train",
        "c": "val",
        "d": "test",
        "e": "test",
    }


def test_split_rejects_same_test_and_val_subset():
    with pytest.raises(ValueError, match="must differ"):
        split_by_subset({"a": 0}, test_subset=0, val_subset=0)


def test_split_rejects_empty_subsets():
    with pytest.raises(ValueError, match="No scans in subset7"):
        split_by_subset({"a": 0, "b": 9}, test_subset=9, val_subset=7)


def write_metadata(path, header, rows):
    path.write_text("\n".join([",".join(header), *(",".join(r) for r in rows)]) + "\n", "utf-8")
    return path


def test_load_patient_ids_detects_common_columns(tmp_path):
    path = write_metadata(
        tmp_path / "metadata.csv",
        ["Series UID", "Subject ID", "Modality"],
        [["1.2.3", "LIDC-IDRI-0001", "CT"], ["4.5.6", "LIDC-IDRI-0002", "CT"]],
    )
    assert load_patient_ids(path) == {"1.2.3": "LIDC-IDRI-0001", "4.5.6": "LIDC-IDRI-0002"}


def test_load_patient_ids_with_explicit_columns(tmp_path):
    path = write_metadata(tmp_path / "m.csv", ["uid", "person"], [["1.2.3", "P1"]])
    assert load_patient_ids(path, series_column="uid", patient_column="person") == {"1.2.3": "P1"}


def test_load_patient_ids_reports_unknown_columns(tmp_path):
    path = write_metadata(tmp_path / "m.csv", ["uid", "person"], [["1.2.3", "P1"]])
    with pytest.raises(ValueError, match="none of the columns"):
        load_patient_ids(path)
    with pytest.raises(ValueError, match="no column 'nope'"):
        load_patient_ids(path, series_column="nope", patient_column="person")


def test_patient_with_scans_in_two_splits_is_a_leak():
    split_of = {"a": "train", "b": "test", "c": "train", "d": "val"}
    patient_of = {"a": "P1", "b": "P1", "c": "P2"}

    report = check_patient_leaks(split_of, patient_of)

    assert report.leaks == {"P1": ("test", "train")}
    assert report.unmatched_scans == ("d",)
    assert not report.ok


def test_patient_with_scans_in_one_split_is_fine():
    report = check_patient_leaks({"a": "train", "b": "train"}, {"a": "P1", "b": "P1"})
    assert report.ok
    assert report.unmatched_scans == ()


def test_the_shipped_table_covers_all_luna16_scans():
    patients = load_luna16_patients()
    assert len(patients) == 888
    assert all(uid.startswith("1.3.6.1.4.1.14519.5.2.1.6279.6001.") for uid in patients)
    by_patient = {}
    for uid, patient in patients.items():
        by_patient.setdefault(patient, []).append(uid)
    # Only one LIDC-IDRI patient has two scans in LUNA16.
    assert {p: len(u) for p, u in by_patient.items() if len(u) > 1} == {"LIDC-IDRI-0332": 2}


def test_subset_9_has_no_patient_shared_with_another_split():
    # Every run committed so far tests subset 9: its scans' patients have no other scan.
    from pathlib import Path

    test_scans = Path(__file__).parents[1] / "results" / "luna16-subset9-yolo26s-stack"
    tested = set((test_scans / "test_scans.txt").read_text(encoding="utf-8").split())
    patients = load_luna16_patients()
    split_of = {uid: "test" if uid in tested else "train" for uid in patients}
    assert len(tested) == 88 and check_patient_leaks(split_of, patients).ok


@pytest.mark.parametrize(
    ("splits", "kept", "excluded"),
    [
        ({"a": "test", "b": "train"}, "test", {"b": "train"}),
        ({"a": "val", "b": "test"}, "test", {"a": "val"}),
        ({"a": "val", "b": "train"}, "train", {"a": "val"}),
        ({"a": "train", "b": "train"}, None, {}),
    ],
)
def test_a_patient_stays_in_one_split(splits, kept, excluded):
    split_of = {**splits, "c": "train", "d": "test"}
    patient_of = {"a": "P1", "b": "P1", "c": "P2"}  # d has no patient ID
    separation = separate_patients(split_of, patient_of)
    for uid, split in splits.items():
        expected = EXCLUDED if uid in excluded else split
        assert separation.split_of[uid] == expected
    assert separation.split_of["c"] == "train" and separation.split_of["d"] == "test"
    assert [(r["seriesuid"], r["split"]) for r in separation.excluded] == list(excluded.items())
    assert all(r["patient_kept_in"] == kept for r in separation.excluded)
    assert separation.unmatched_scans == ("d",)
    assert separation.as_dict()["unmatched_scans"] == 1
