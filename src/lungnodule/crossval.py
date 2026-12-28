"""Cross-validated CPM over the ten LUNA16 folds.

Each fold is one finished run tested on one LUNA16 subset, with the subset
before it as validation (``validation_subset``) and the other eight for
training. The folds are combined the way the LUNA16 challenge combined them:
every fold's candidates are scored together as one submission over all the
scans, so the pooled CPM weighs each nodule equally. The CPM of each fold is
reported as well, since the probabilities of ten separately trained models are
not guaranteed to be on the same scale; a large gap between the pooled CPM and
the mean of the folds points to that.

A fold directory holds ``candidates.csv``, ``test_scans.txt`` and ``run.json``,
as committed under ``results/``. Its test subset comes from ``run.json``
(recorded since the notebook's fold settings) or else from a folder named
``luna16-subset<k>-...``. Folds must share the model, input mode and seed, and
test disjoint sets of scans.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lungnodule.annotations import Candidate, Nodule, load_candidates
from lungnodule.froc import FP_RATES, bootstrap_cpm, compute_froc

SUBSETS = 10
#: Settings every fold must share for their candidates to be pooled.
SHARED_SETTINGS = ("model", "input_mode", "seed")
_FOLDER_SUBSET = re.compile(r"luna16-subset(\d)(?:-|$)")


def validation_subset(test_subset: int) -> int:
    """The subset used for validation when ``test_subset`` is tested: the one before it."""
    if not 0 <= test_subset < SUBSETS:
        raise ValueError(f"LUNA16 subsets are 0 to {SUBSETS - 1}, not {test_subset}")
    return (test_subset - 1) % SUBSETS


@dataclass(frozen=True)
class Fold:
    """One finished run: where it came from, its settings, candidates and test scans."""

    path: Path
    settings: Mapping[str, object]
    candidates: tuple[Candidate, ...]
    scans: tuple[str, ...]

    @property
    def test_subset(self) -> int | None:
        value = self.settings.get("test_subset")
        return None if value is None else int(value)


def read_fold(path: str | Path) -> Fold:
    """Read a fold directory with ``run.json``, ``candidates.csv`` and ``test_scans.txt``."""
    path = Path(path)
    missing = [
        name
        for name in ("run.json", "candidates.csv", "test_scans.txt")
        if not (path / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"{path} lacks {', '.join(missing)}")
    settings = json.loads((path / "run.json").read_text(encoding="utf-8"))
    named = _FOLDER_SUBSET.match(path.name)
    if named is not None:
        subset = int(named.group(1))
        recorded = settings.get("test_subset")
        if recorded is not None and int(recorded) != subset:
            raise ValueError(f"{path} is named for subset {subset} but run.json says {recorded}")
        settings = {**settings, "test_subset": subset}
    scans = [
        line.strip()
        for line in (path / "test_scans.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not scans:
        raise ValueError(f"{path / 'test_scans.txt'} lists no scans")
    return Fold(path, settings, tuple(load_candidates(path / "candidates.csv")), tuple(scans))


def check_folds(folds: Sequence[Fold]) -> None:
    """Stop unless the folds can be pooled: same settings, disjoint scans, distinct subsets."""
    if not folds:
        raise ValueError("No folds given")
    first = folds[0]
    for fold in folds[1:]:
        for key in SHARED_SETTINGS:
            if fold.settings.get(key) != first.settings.get(key):
                raise ValueError(
                    f"Folds differ in {key}: {first.settings.get(key)!r} in {first.path}, "
                    f"{fold.settings.get(key)!r} in {fold.path}"
                )
    seen: dict[str, Path] = {}
    for fold in folds:
        for uid in fold.scans:
            if uid in seen:
                raise ValueError(f"Scan {uid} is tested in both {seen[uid]} and {fold.path}")
            seen[uid] = fold.path
    subsets = [fold.test_subset for fold in folds if fold.test_subset is not None]
    if len(subsets) != len(set(subsets)):
        raise ValueError(f"Two folds test the same subset: {sorted(subsets)}")
    for fold in folds:
        stray = {c.series_uid for c in fold.candidates} - set(fold.scans)
        if stray:
            raise ValueError(f"{fold.path} has candidates on {len(stray)} scans it did not test")


@dataclass(frozen=True)
class FoldScore:
    path: str
    test_subset: int | None
    scans: int
    nodules: int
    cpm: float


@dataclass(frozen=True)
class CrossValidation:
    """Pooled FROC over all folds' scans, with each fold's own CPM beside it."""

    folds: tuple[FoldScore, ...]
    scans: int
    nodules: int
    sensitivities: tuple[float, ...]
    cpm: float
    cpm_lower: float
    cpm_upper: float
    fold_cpm_mean: float
    fold_cpm_sd: float
    settings: Mapping[str, object] = field(default_factory=dict)
    fp_rates: tuple[float, ...] = FP_RATES

    @property
    def complete(self) -> bool:
        """True when all ten subsets are covered."""
        return len(self.folds) == SUBSETS

    def as_dict(self) -> dict:
        return {
            **dict(self.settings),
            "complete": self.complete,
            "folds_scored": len(self.folds),
            "scans": self.scans,
            "nodules": self.nodules,
            "cpm": self.cpm,
            "cpm_interval": {"lower": self.cpm_lower, "upper": self.cpm_upper},
            "fp_rates": list(self.fp_rates),
            "sensitivities": list(self.sensitivities),
            "fold_cpm_mean": self.fold_cpm_mean,
            "fold_cpm_sd": self.fold_cpm_sd,
            "folds": [vars(score) for score in self.folds],
        }


def cross_validate(
    folds: Sequence[Fold],
    annotations: Mapping[str, Sequence[Nodule]],
    *,
    excluded: Mapping[str, Sequence[Nodule]] | None = None,
    samples: int = 1000,
    seed: int = 0,
) -> CrossValidation:
    """Score every fold, then all folds pooled with a bootstrap interval over scans."""
    check_folds(folds)
    excluded = excluded or {}
    scores = []
    for fold in folds:
        nodules = {uid: annotations.get(uid, []) for uid in fold.scans}
        result = compute_froc(
            fold.candidates, nodules, scan_ids=fold.scans, excluded_by_scan=excluded
        )
        scores.append(
            FoldScore(
                path=fold.path.as_posix(),
                test_subset=fold.test_subset,
                scans=result.total_scans,
                nodules=result.total_nodules,
                cpm=result.cpm,
            )
        )
    scans = [uid for fold in folds for uid in fold.scans]
    candidates = [c for fold in folds for c in fold.candidates]
    nodules = {uid: annotations.get(uid, []) for uid in scans}
    pooled = compute_froc(candidates, nodules, scan_ids=scans, excluded_by_scan=excluded)
    interval = bootstrap_cpm(
        candidates, nodules, scan_ids=scans, excluded_by_scan=excluded, samples=samples, seed=seed
    )
    cpms = np.array([score.cpm for score in scores])
    return CrossValidation(
        folds=tuple(scores),
        scans=pooled.total_scans,
        nodules=pooled.total_nodules,
        sensitivities=pooled.sensitivities,
        cpm=pooled.cpm,
        cpm_lower=interval.lower,
        cpm_upper=interval.upper,
        fold_cpm_mean=float(cpms.mean()),
        fold_cpm_sd=float(cpms.std(ddof=1)) if len(cpms) > 1 else 0.0,
        settings={key: folds[0].settings.get(key) for key in SHARED_SETTINGS},
    )
