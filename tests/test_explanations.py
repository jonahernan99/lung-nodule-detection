import csv
import json

import numpy as np
import pytest

from lungnodule.annotations import Candidate, Nodule
from lungnodule.explain import (
    CandidateExplanation,
    energy_summary,
    explain_candidate,
    label_candidate,
)
from lungnodule.explanations import explain_candidates
from lungnodule.preprocess import CTScan, InputConfig

# In the mini LUNA16 fixture, scan-c has an 8 mm nodule at voxel (32, 32, 6),
# world (22.4, 22.4, 15.0); scan-d has none.
CANDIDATES = (
    "seriesuid,coordX,coordY,coordZ,probability\n"
    "scan-c,22.4,22.4,15.0,0.9\n"  # on the nodule
    "scan-c,4.2,4.2,15.0,0.8\n"  # near the corner of scan-c
    "scan-d,22.4,22.4,15.0,0.7\n"  # a scan without nodules
    "scan-d,30.0,30.0,15.0,0.1\n"  # below the top-3 cut
)


def focused_explainer(center=(32, 32)):
    """A fake detector whose map and only box sit on ``center``; records shapes and centers."""
    spot = center  # where the fake map and box sit
    shapes, centers = [], []

    def explain(image, center=None):
        shapes.append(image.shape)
        centers.append(center)
        height, width = image.shape[:2]
        yy, xx = np.mgrid[:height, :width]
        cam = np.exp(-((yy - spot[1]) ** 2 + (xx - spot[0]) ** 2) / 8.0)
        return [(spot[0] + 0.5, spot[1] + 0.5, 10.0, 10.0, 0.9)], cam / cam.max()

    explain.shapes, explain.centers = shapes, centers
    return explain


def test_labels_follow_the_luna16_hit_criterion():
    nodule = Nodule("s", (0.0, 0.0, 0.0), diameter_mm=10.0)
    excluded = Nodule("s", (50.0, 0.0, 0.0), diameter_mm=10.0)
    assert label_candidate(Candidate("s", (1.0, 1.0, 1.0), 0.9), [nodule], [excluded]) == "nodule"
    assert label_candidate(Candidate("s", (51.0, 0, 0), 0.9), [nodule], [excluded]) == "excluded"
    assert label_candidate(Candidate("s", (5.0, 0, 0), 0.9), [nodule], [excluded]) == (
        "false positive"
    )  # exactly on the radius is a miss, as in the official script


def test_candidate_uses_the_matching_detection_box_or_a_fixed_one():
    scan = CTScan(np.full((5, 64, 64), -800, dtype=np.int16), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    explain = focused_explainer(center=(32, 32))
    on, _, cam = explain_candidate(scan, Candidate("s", (32.0, 32.0, 2.0), 0.9), explain, label="x")
    off, _, _ = explain_candidate(scan, Candidate("s", (5.0, 5.0, 2.0), 0.5), explain, label="x")
    assert cam.shape == (64, 64)
    assert (on.z, on.box_source, on.box) == (2, "detection", (32.5, 32.5, 10.0, 10.0))
    assert off.box_source == "fixed" and off.box == (5.5, 5.5, 16.0, 16.0)
    assert on.energy > 0.5 > off.energy


def test_energy_summary_reports_separation():
    def item(label, energy):
        return CandidateExplanation("s", 0.5, label, 0, 0.0, 0.0, (0, 0, 1, 1), "fixed", energy)

    summary = energy_summary(
        [item("nodule", 0.6), item("nodule", 0.4), item("false positive", 0.4),
         item("false positive", 0.1), item("excluded", 0.3)]
    )  # fmt: skip
    assert summary["candidates"] == 5
    assert summary["by_label"]["nodule"] == {"count": 2, "median_energy": 0.5}
    assert summary["energy_auc"] == pytest.approx((1 + 1 + 0.5 + 1) / 4)
    assert energy_summary([item("nodule", 0.5)])["energy_auc"] is None


def test_explain_candidates_writes_reports(mini_luna, tmp_path):
    root, annotations = mini_luna
    candidates = tmp_path / "candidates.csv"
    candidates.write_text(CANDIDATES, encoding="utf-8")
    explain = focused_explainer(center=(32, 32))
    seen = []

    summary = explain_candidates(
        root, annotations, candidates, explain, tmp_path / "out", top=3,
        input_config=InputConfig(mode="stack"), progress=lambda done, total: seen.append(done),
    )  # fmt: skip

    assert seen == [1, 2, 3]
    assert set(explain.shapes) == {(64, 64, 3)}
    with (tmp_path / "out" / "eigencam.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["seriesuid"], r["label"]) for r in rows] == [
        ("scan-c", "nodule"),
        ("scan-c", "false positive"),
        ("scan-d", "false positive"),
    ]
    assert summary["by_label"]["nodule"]["count"] == 1
    # The fake map is centred where scan-c's nodule is, and also where scan-d's
    # false positive is, so the separation is partial.
    assert summary["energy_auc"] == pytest.approx(0.75)
    assert json.loads((tmp_path / "out" / "eigencam.json").read_text())["input"]["mode"] == "stack"
    from PIL import Image

    assert Image.open(tmp_path / "out" / "eigencam.png").size[0] > 0


def test_explain_candidates_checks_its_inputs(mini_luna, tmp_path):
    root, annotations = mini_luna
    candidates = tmp_path / "candidates.csv"
    candidates.write_text(
        "seriesuid,coordX,coordY,coordZ,probability\nscan-zz,0,0,0,0.5\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not under"):
        explain_candidates(root, annotations, candidates, focused_explainer(), tmp_path)
    with pytest.raises(ValueError, match="top"):
        explain_candidates(root, annotations, candidates, focused_explainer(), tmp_path, top=0)


def test_the_candidate_position_is_passed_to_the_explainer():
    scan = CTScan(np.full((5, 64, 64), -800, dtype=np.int16), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    explain = focused_explainer()
    explain_candidate(scan, Candidate("s", (20.0, 30.0, 2.0), 0.9), explain, label="x")
    assert explain.centers == [(20.5, 30.5)]


def test_report_files_can_be_named_and_annotated(mini_luna, tmp_path):
    root, annotations = mini_luna
    candidates = tmp_path / "candidates.csv"
    candidates.write_text(CANDIDATES, encoding="utf-8")
    summary = explain_candidates(
        root, annotations, candidates, focused_explainer(), tmp_path / "out", top=2,
        name="eigencam_local", notes={"window": 4},
    )  # fmt: skip
    assert summary["window"] == 4
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "eigencam_local.csv",
        "eigencam_local.json",
        "eigencam_local.png",
    ]


def synthetic_reports(scans=20, seed=0):
    """Two reports on the same candidates: energy separates labels in the second only."""
    rng = np.random.default_rng(seed)
    flat, local = [], []
    for s in range(scans):
        for k, label in enumerate(["nodule", "false positive", "false positive"]):
            args = dict(series_uid=f"s{s}", probability=0.5, label=label, z=k, x=1.0, y=2.0,
                        box=(1.0, 2.0, 4.0, 4.0), box_source="detection")  # fmt: skip
            flat.append(CandidateExplanation(**args, energy=float(rng.random())))
            boost = 0.5 if label == "nodule" else 0.0
            local.append(CandidateExplanation(**args, energy=float(rng.random() * 0.6 + boost)))
    return flat, local


def test_auc_interval_resamples_scans():
    from lungnodule.explain import energy_auc, energy_auc_interval

    _, local = synthetic_reports()
    auc = energy_auc(local)
    lower, upper = energy_auc_interval(local, samples=300)
    assert lower <= auc <= upper and lower > 0.5
    assert energy_auc_interval(local, samples=300) == (lower, upper)  # seeded
    with pytest.raises(ValueError, match="nodule and one false positive"):
        energy_auc_interval([local[0]])


def test_paired_comparison_of_two_reports():
    from lungnodule.explain import compare_energy_auc

    flat, local = synthetic_reports()
    result = compare_energy_auc(flat, local, samples=300)
    assert (result["candidates"], result["scans"]) == (60, 20)
    assert result["difference"] == pytest.approx(result["auc_candidate"] - result["auc_baseline"])
    assert 0 < result["lower"] <= result["difference"] <= result["upper"]
    assert result["share_not_better"] < 0.05
    with pytest.raises(ValueError, match="same candidates"):
        compare_energy_auc(flat[:-1], local, samples=10)


def test_reports_are_read_back_from_csv(mini_luna, tmp_path):
    from lungnodule.explanations import read_explanations

    root, annotations = mini_luna
    candidates = tmp_path / "candidates.csv"
    candidates.write_text(CANDIDATES, encoding="utf-8")
    explain_candidates(root, annotations, candidates, focused_explainer(), tmp_path, top=3)
    rows = read_explanations(tmp_path / "eigencam.csv")
    assert [(r.series_uid, r.label) for r in rows] == [
        ("scan-c", "nodule"),
        ("scan-c", "false positive"),
        ("scan-d", "false positive"),
    ]
    assert rows[0].energy > 0.5 and rows[0].box[2:] == (0.0, 0.0)
