"""The committed result files must agree with each other.

Each run folder holds a summary written by hand from several tool outputs
(``lungnodule score``, ``breakdown``, ``compare`` and the notebook's
``run.json``). These checks catch a number copied from the wrong file or left
over from another run; they need no images or annotations.
"""

import csv
import json
from pathlib import Path

import pytest

from lungnodule.froc import FP_RATES

RESULTS = Path(__file__).resolve().parents[1] / "results"
TOLERANCE = 1e-9


def load(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def scored_runs() -> list[Path]:
    """Run folders whose summary reports a test-set FROC."""
    return [
        path.parent
        for path in sorted(RESULTS.glob("*/summary.json"))
        if "test" in load(path) and "cpm" in load(path)["test"]
    ]


def imported_runs() -> list[Path]:
    """Run folders copied by ``lungnodule import-run``: the notebook's froc.json, no summary."""
    return [
        path.parent
        for path in sorted(RESULTS.glob("*/froc.json"))
        if not (path.parent / "summary.json").exists() and (path.parent / "run.json").exists()
    ]


RUNS = scored_runs()
IMPORTED = imported_runs()
ALL_CPMS = {run.name: load(run / "summary.json")["test"]["cpm"] for run in RUNS} | {
    run.name: load(run / "froc.json")["cpm"] for run in IMPORTED
}


def test_every_scored_run_is_checked():
    assert len(RUNS) >= 8


@pytest.mark.parametrize("run", RUNS, ids=lambda run: run.name)
def test_cpm_is_the_mean_of_the_seven_sensitivities(run):
    test = load(run / "summary.json")["test"]
    assert test["fp_rates"] == list(FP_RATES)
    assert len(test["sensitivities"]) == len(FP_RATES)
    assert test["cpm"] == pytest.approx(sum(test["sensitivities"]) / len(FP_RATES), abs=TOLERANCE)
    interval = test["cpm_interval"]
    assert interval["lower"] <= test["cpm"] <= interval["upper"]


@pytest.mark.parametrize("run", RUNS, ids=lambda run: run.name)
def test_candidates_and_scans_match_the_summary(run):
    test = load(run / "summary.json")["test"]
    scans = [line.strip() for line in (run / "test_scans.txt").read_text().splitlines()]
    scans = [scan for scan in scans if scan]
    assert len(scans) == len(set(scans)) == test["scans"]
    with (run / "candidates.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == test["candidates"]
    assert {row["seriesuid"] for row in rows} <= set(scans)


@pytest.mark.parametrize(
    "run", [run for run in RUNS if (run / "by_size.json").exists()], ids=lambda run: run.name
)
def test_size_breakdown_adds_up_to_the_summary(run):
    test = load(run / "summary.json")["test"]
    for block in load(run / "by_size.json"):
        rows = block["rows"]
        nodules = sum(row["nodules"] for row in rows)
        detected = sum(row["detected"] for row in rows)
        assert nodules == test["nodules"]
        assert detected / nodules == pytest.approx(block["sensitivity"], abs=TOLERANCE)
        expected = test["sensitivities"][test["fp_rates"].index(block["fp_rate"])]
        assert block["sensitivity"] == pytest.approx(expected, abs=TOLERANCE)
        assert sum(row["found_at_any_score"] for row in rows) == test["found_nodules"]


@pytest.mark.parametrize(
    "path",
    sorted(RESULTS.glob("*/comparison_with_*.json")),
    ids=lambda path: f"{path.parent.name}/{path.stem}",
)
def test_comparisons_use_the_cpms_of_committed_runs(path):
    comparison = load(path)
    own = ALL_CPMS[path.parent.name]
    others = [cpm for name, cpm in ALL_CPMS.items() if name != path.parent.name]
    assert comparison["cpm_candidate"] == pytest.approx(own, abs=TOLERANCE)
    assert any(comparison["cpm_baseline"] == pytest.approx(cpm, abs=TOLERANCE) for cpm in others)
    difference = comparison["cpm_candidate"] - comparison["cpm_baseline"]
    assert comparison["difference"] == pytest.approx(difference, abs=TOLERANCE)
    assert comparison["lower"] <= comparison["upper"]


@pytest.mark.parametrize(
    "run", [run for run in RUNS if (run / "run.json").exists()], ids=lambda run: run.name
)
def test_run_record_matches_the_summary(run):
    record, summary = load(run / "run.json"), load(run / "summary.json")
    model, cost = summary["model"], summary["cost"]
    assert record["seed"] == model["seed"]
    assert record["input_mode"] == summary["input"]["mode"]
    for key in ("epochs_run", "best_epoch", "parameters"):
        assert record[key] == model[key], key
    assert record["train_seconds"] == cost["train_seconds"]
    assert record["eval_seconds_per_scan"] == cost["eval_seconds_per_scan"]
    assert cost["seconds_per_epoch"] == pytest.approx(
        record["train_seconds"] / record["epochs_run"], abs=0.05
    )


@pytest.mark.parametrize(
    "run",
    [run for run in RUNS if (run / "training_history.csv").exists()],
    ids=lambda run: run.name,
)
def test_training_history_has_every_epoch_and_the_best_one(run):
    model = load(run / "summary.json")["model"]
    with (run / "training_history.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    epochs = [int(row["epoch"]) for row in rows]
    assert epochs == list(range(1, model["epochs_run"] + 1))
    scores = [float(row["metrics/mAP50-95(B)"]) for row in rows]
    best = max(range(len(scores)), key=lambda i: (scores[i], -i))
    assert epochs[best] == model["best_epoch"]
    assert scores[best] == pytest.approx(model["best_validation_map50_95"], abs=1e-6)


def test_every_imported_run_is_checked():
    assert len(IMPORTED) >= 3


@pytest.mark.parametrize("run", IMPORTED, ids=lambda run: run.name)
def test_imported_runs_agree_with_their_own_files(run):
    froc, record = load(run / "froc.json"), load(run / "run.json")
    assert froc["split"] == "test" and froc["fp_rates"] == list(FP_RATES)
    assert froc["cpm"] == pytest.approx(sum(froc["sensitivities"]) / len(FP_RATES), abs=TOLERANCE)
    assert froc["cpm_interval"]["lower"] <= froc["cpm"] <= froc["cpm_interval"]["upper"]
    assert froc["input"]["mode"] == record["input_mode"]
    assert run.name.startswith(f"luna16-subset{record['test_subset']}-{record['model']}-")
    assert not record["quick_run"]
    scans = [line.strip() for line in (run / "test_scans.txt").read_text().splitlines()]
    scans = [scan for scan in scans if scan]
    assert len(scans) == len(set(scans)) == froc["total_scans"] == record["test_scans"]
    with (run / "candidates.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == froc["candidates"]
    assert {row["seriesuid"] for row in rows} <= set(scans)
    patients = load(run / "patients.json")
    assert [entry["seriesuid"] for entry in patients["excluded"]] == record["excluded_scans"]
    with (run / "training_history.csv").open(encoding="utf-8", newline="") as handle:
        epochs = [int(row["epoch"]) for row in csv.DictReader(handle)]
    assert epochs == list(range(1, record["epochs_run"] + 1))
    assert 1 <= record["best_epoch"] <= record["epochs_run"]
