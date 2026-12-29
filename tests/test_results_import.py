import json
import zipfile

import pytest

from lungnodule.cli import EXIT_ERROR, EXIT_OK, main
from lungnodule.results_import import fold_name, import_run

RUN = {"model": "yolo26s", "input_mode": "stack", "seed": 1, "quick_run": False, "test_subset": 3}
CANDIDATES = "seriesuid,coordX,coordY,coordZ,probability\ns1,0,0,0,0.9\n"


def members(run=RUN, scans=True):
    name = f"nodules-{run['model']}-{run['input_mode']}-seed{run['seed']}-test{run['test_subset']}"
    files = {
        "results/run.json": json.dumps(run),
        "results/candidates.csv": CANDIDATES,
        "results/froc.json": "{}",
        "dataset/patients.json": '{"excluded": [], "unmatched_scans": 0}',
        f"runs/{name}/results.csv": "epoch\n1\n",
        f"runs/{name}/args.yaml": "seed: 1\n",
        "weights/best.pt": "weights",
    }
    if scans:
        files["results/test_scans.txt"] = "s1\ns2\n"
    return files


def write_zip(path, files):
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return path


def test_a_results_zip_is_copied_under_the_fold_name_without_weights(tmp_path):
    source = write_zip(tmp_path / "lung_nodule_results_yolo26s_stack_seed1_test3.zip", members())
    target = import_run(source, tmp_path / "results")
    assert target.name == "luna16-subset3-yolo26s-stack-seed1"
    names = {path.name for path in target.iterdir()}
    assert names == {
        "run.json",
        "candidates.csv",
        "test_scans.txt",
        "froc.json",
        "patients.json",
        "training_history.csv",
    }
    assert (target / "test_scans.txt").read_text(encoding="utf-8") == "s1\ns2\n"
    with pytest.raises(FileExistsError):
        import_run(source, tmp_path / "results")


def test_an_extracted_folder_works_too_and_seed_0_has_no_suffix(tmp_path):
    run = {**RUN, "seed": 0, "test_subset": None}
    source = tmp_path / "lung_nodule_results_yolo26s_stack_seed0_test5"
    for name, text in members({**run, "test_subset": 5}).items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text if name != "results/run.json" else json.dumps(run), encoding="utf-8")
    target = import_run(source, tmp_path / "results")
    assert target.name == "luna16-subset5-yolo26s-stack"  # subset from the folder name
    assert not list(target.glob("*.pt"))
    assert fold_name({"model": "fasterrcnn", "input_mode": "gray", "seed": 2}, 0) == (
        "luna16-subset0-fasterrcnn-gray-seed2"
    )


@pytest.mark.parametrize(
    ("files", "name", "message"),
    [
        (members(scans=False), "a_test3.zip", "test_scans.txt"),
        (members({**RUN, "quick_run": True}), "a_test3.zip", "quick run"),
        (members(), "a_test4.zip", "named for subset 4"),
        (members({**RUN, "test_subset": None}), "a.zip", "test subset"),
    ],
)
def test_runs_that_cannot_be_imported_are_refused(tmp_path, files, name, message):
    with pytest.raises(ValueError, match=message):
        import_run(write_zip(tmp_path / name, files), tmp_path / "results")
    assert not (tmp_path / "results").exists()


def test_import_run_command(tmp_path, capsys):
    source = write_zip(tmp_path / "run_test3.zip", members())
    results = tmp_path / "results"
    assert main(["import-run", str(source), "--results", str(results)]) == EXIT_OK
    assert "into" in capsys.readouterr().out
    assert main(["import-run", str(source), "--results", str(results)]) == EXIT_ERROR
    assert main(["import-run", str(tmp_path / "missing.zip")]) == EXIT_ERROR
