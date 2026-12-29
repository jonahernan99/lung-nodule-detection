"""Static checks on the Kaggle notebook, which only runs on a GPU with the LUNA16 data."""

import ast
import json
import re
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_train.ipynb"


@pytest.fixture(scope="module")
def code():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    # Shell lines ("!pip install ...") are notebook syntax, not Python.
    return [
        "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("!"))
        for source in sources
    ]


def test_every_code_cell_is_valid_python(code):
    for index, source in enumerate(code):
        compile(source, f"cell {index}", "exec")


def settings(code):
    """The constants assigned in the settings cell."""
    cell = next(source for source in code if "QUICK_RUN =" in source)
    values = {}
    for node in ast.parse(cell).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            values[node.targets[0].id] = node.value.value
    return values


def test_default_settings_are_a_quick_run_of_the_chosen_model(code):
    values = settings(code)
    assert values["QUICK_RUN"] is True
    assert values["INPUT_MODE"] in {"gray", "stack"}
    from lungnodule.inference import ARCHITECTURES

    assert values["MODEL"] in ARCHITECTURES
    assert values["MODEL"] == "yolo26s"
    assert values["INPUT_MODE"] == "stack"


def test_run_name_and_archive_identify_the_model_input_and_seed(code):
    text = "\n".join(code)
    assert 'RUN_NAME = f"nodules-{MODEL}-{INPUT_MODE}-seed{SEED}-test{TEST_SUBSET}"' in text
    archive = re.search(r'WORK / f"(lung_nodule_results_.+?)"', text).group(1)
    assert all(part in archive for part in ("{MODEL}", "{INPUT_MODE}", "{SEED}", "{TEST_SUBSET}"))


def test_run_info_is_written_and_downloaded(code):
    text = "\n".join(code)
    assert "write_run_info(" in text and "EVAL_SECONDS = time.perf_counter() - start" in text
    assert '"results/run.json"' in text
    assert "load_architecture(MODEL)" in text and "batch=BATCH" in text


def test_faster_rcnn_trains_and_evaluates_with_its_own_code(code):
    text = "\n".join(code)
    # Evaluate-only parameter count, train, evaluate, skip Eigen-CAM.
    assert text.count('if MODEL == "fasterrcnn":') == 4
    assert "train_faster_rcnn(" in text and "faster_rcnn_detector(WEIGHTS" in text


def test_every_model_pauses_inside_kaggles_limit_and_can_resume(code):
    values = settings(code)
    assert values["RESUME"] is False
    # Kaggle stops a version at 12 hours; preprocessing and evaluation need time too.
    assert 0 < values["MAX_TRAIN_HOURS"] <= 10
    text = "\n".join(code)
    # Both training calls, Faster R-CNN's and the Ultralytics models', take the budget.
    assert text.count("max_hours=MAX_TRAIN_HOURS") == 2
    assert text.count("resume_from=resume_from") == 2
    assert "train_ultralytics(" in text and "model.train(" not in text
    assert 'print("Optimizer:", recipe_for(MODEL)' in text
    assert 'raise ValueError("RESUME continues Faster R-CNN runs' not in text
    # Two paused versions as Input would make the choice of state ambiguous.
    assert "if len(states) > 1:" in text and "Keep only the latest paused version" in text
    train = next(i for i, source in enumerate(code) if "train_faster_rcnn(" in source)
    for source in code[train + 1 :]:
        assert source.startswith("if not TRAINING_DONE:\n    print(PAUSED)\nelse:\n")


def test_a_finished_run_can_be_evaluated_again_without_training(code):
    assert settings(code)["EVALUATE_ONLY"] is False
    joined = "\n".join(code)
    assert "export=not EVALUATE_ONLY" in joined
    assert 'copy_finished_run(INPUT, RUN_NAME, WORK / "runs" / RUN_NAME)' in joined
    assert "Set RESUME or EVALUATE_ONLY, not both" in joined
    assert '"evaluate_only": EVALUATE_ONLY' in joined


def test_the_fold_is_chosen_by_the_test_subset_alone(code):
    text = "\n".join(code)
    assert settings(code)["TEST_SUBSET"] == 9
    assert "VAL_SUBSET = validation_subset(TEST_SUBSET)" in text
    assert "test_subset=TEST_SUBSET" in text and "val_subset=VAL_SUBSET" in text
    # run.json records the fold, which lungnodule crossval reads back.
    assert '"test_subset": TEST_SUBSET' in text and '"val_subset": VAL_SUBSET' in text
    # The archive carries the test scans, which crossval needs beside the candidates.
    assert '"results/test_scans.txt"' in text


def test_patient_separation_is_reported_and_recorded(code):
    text = "\n".join(code)
    assert "for record in summary.excluded:" in text
    assert '"excluded_scans": [record["seriesuid"] for record in summary.excluded]' in text
    assert '"dataset/patients.json"' in text
