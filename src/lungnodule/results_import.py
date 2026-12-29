"""Copy a finished Kaggle run into ``results/`` under the fold's standard name.

The notebook's results zip holds the trained weights next to the reports.
Weights are never committed, so only the files listed in ``FILES`` are copied,
from the zip itself or from the folder it was extracted to. The destination is
``luna16-subset<k>-<model>-<input mode>``, with ``-seed<s>`` for seeds other
than 0, the names the committed runs use and ``lungnodule.crossval`` reads.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

#: Files copied from the run (path in the zip -> name in results/). ``{run}`` is the run name.
FILES: dict[str, str] = {
    "results/run.json": "run.json",
    "results/candidates.csv": "candidates.csv",
    "results/test_scans.txt": "test_scans.txt",
    "results/froc.json": "froc.json",
    "results/froc.png": "froc.png",
    "results/eigencam.csv": "eigencam.csv",
    "results/eigencam.json": "eigencam.json",
    "results/eigencam.png": "eigencam.png",
    "results/eigencam_local.csv": "eigencam_local.csv",
    "results/eigencam_local.json": "eigencam_local.json",
    "results/eigencam_local.png": "eigencam_local.png",
    "dataset/preprocessing.json": "preprocessing.json",
    "dataset/patients.json": "patients.json",
    "runs/{run}/results.csv": "training_history.csv",
    "runs/{run}/results.png": "training_curves.png",
}
#: Without these a fold cannot be scored.
REQUIRED = ("results/run.json", "results/candidates.csv", "results/test_scans.txt")
_ZIP_SUBSET = re.compile(r"_test(\d)$")


def _read_source(source: Path) -> dict[str, bytes]:
    """Every file of the run, keyed by its path inside the results zip."""
    if source.is_file():
        with zipfile.ZipFile(source) as archive:
            return {
                name: archive.read(name)
                for name in archive.namelist()
                if not name.endswith(("/", ".pt"))
            }
    if source.is_dir():
        return {
            path.relative_to(source).as_posix(): path.read_bytes()
            for path in source.rglob("*")
            if path.is_file() and path.suffix != ".pt"
        }
    raise FileNotFoundError(f"No results zip or folder at {source}")


def fold_name(settings: dict, test_subset: int) -> str:
    """``luna16-subset<k>-<model>-<input mode>[-seed<s>]``."""
    name = f"luna16-subset{test_subset}-{settings['model']}-{settings['input_mode']}"
    seed = int(settings.get("seed", 0))
    return name if seed == 0 else f"{name}-seed{seed}"


def import_run(source: str | Path, results_dir: str | Path) -> Path:
    """Copy the run at ``source`` (zip or extracted folder) into ``results_dir``.

    Returns the folder created for it.
    """
    source = Path(source)
    files = _read_source(source)
    missing = [name for name in REQUIRED if name not in files]
    if missing:
        raise ValueError(
            f"{source} lacks {', '.join(missing)}; runs from before test_scans.txt was written "
            "need it added by hand"
        )
    settings = json.loads(files["results/run.json"])
    if settings.get("quick_run"):
        raise ValueError(f"{source} is a quick run; only full runs belong in results/")
    stem = source.stem if source.is_file() else source.name
    named = _ZIP_SUBSET.search(stem)
    test_subset = settings.get("test_subset")
    if test_subset is None:
        if named is None:
            raise ValueError(f"Neither run.json nor the name of {source} gives the test subset")
        test_subset = int(named.group(1))
    elif named is not None and int(named.group(1)) != int(test_subset):
        raise ValueError(
            f"{source} is named for subset {named.group(1)}, run.json says {test_subset}"
        )
    run = f"nodules-{settings['model']}-{settings['input_mode']}-seed{settings.get('seed', 0)}"
    run += f"-test{test_subset}"
    target = Path(results_dir) / fold_name(settings, int(test_subset))
    if target.exists():
        raise FileExistsError(f"{target} already exists; remove it first to import again")
    target.mkdir(parents=True)
    for inside, name in FILES.items():
        data = files.get(inside.format(run=run))
        if data is not None:
            (target / name).write_bytes(data)
    return target
