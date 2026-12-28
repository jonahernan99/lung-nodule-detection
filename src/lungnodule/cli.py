"""Command-line interface: build-dataset, evaluate, score, breakdown, compare, crossval,
import-run and explain."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from lungnodule import explain as explain_module
from lungnodule import inference
from lungnodule.annotations import load_annotations, load_candidates
from lungnodule.breakdown import sensitivity_by_size
from lungnodule.crossval import cross_validate, read_fold
from lungnodule.dataset import build_dataset, load_input_config
from lungnodule.evaluation import evaluate_split
from lungnodule.explanations import explain_candidates, read_explanations
from lungnodule.folds import check_patient_leaks, find_scans, load_patient_ids, split_by_subset
from lungnodule.froc import FP_RATES, bootstrap_cpm, compare_cpm, compute_froc
from lungnodule.preprocess import DEFAULT_STACK_MM, INPUT_MODES, InputConfig
from lungnodule.results_import import import_run

EXIT_OK = 0
EXIT_ERROR = 2


def _subset(value: str) -> int:
    number = int(value)
    if not 0 <= number <= 9:
        raise argparse.ArgumentTypeError("LUNA16 subsets are numbered 0 to 9")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lungnodule", description="Lung nodule detection tools.")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build-dataset", help="Export YOLO training data from LUNA16")
    build.add_argument("--luna-root", type=Path, required=True, help="Folder with subset0..9")
    build.add_argument("--annotations", type=Path, required=True, help="LUNA16 annotations.csv")
    build.add_argument("--out", type=Path, required=True, help="Output dataset folder")
    build.add_argument("--test-subset", type=_subset, default=9)
    build.add_argument("--val-subset", type=_subset, default=8)
    build.add_argument(
        "--negatives", type=int, default=4, help="Background slices sampled per scan"
    )
    build.add_argument(
        "--max-scans", type=_positive_int, metavar="N", help="Export at most N scans per split"
    )
    build.add_argument(
        "--patients",
        type=Path,
        metavar="CSV",
        help="LIDC-IDRI metadata mapping series UIDs to patients; stops if a patient leaks",
    )
    build.add_argument(
        "--input",
        choices=INPUT_MODES,
        default="gray",
        help="gray: one slice; stack: neighbouring slices as color channels (2.5D)",
    )
    build.add_argument(
        "--stack-mm",
        type=_positive_float,
        default=DEFAULT_STACK_MM,
        metavar="MM",
        help=f"Distance to each neighbouring slice in stack mode (default: {DEFAULT_STACK_MM})",
    )

    evaluate = commands.add_parser("evaluate", help="Scan-level FROC/CPM on whole test scans")
    evaluate.add_argument("--luna-root", type=Path, required=True, help="Folder with subset0..9")
    evaluate.add_argument("--annotations", type=Path, required=True, help="LUNA16 annotations.csv")
    evaluate.add_argument(
        "--splits", type=Path, required=True, help="splits.csv from build-dataset"
    )
    evaluate.add_argument("--weights", type=Path, required=True, help="Trained YOLO weights (.pt)")
    evaluate.add_argument("--out", type=Path, required=True, help="Folder for the reports")
    evaluate.add_argument("--excluded", type=Path, help="LUNA16 annotations_excluded.csv")
    evaluate.add_argument("--split", default="test", help="Split to evaluate (default: test)")
    evaluate.add_argument("--max-scans", type=_positive_int, metavar="N")
    evaluate.add_argument(
        "--confidence", type=float, default=0.01, help="Lowest detection confidence kept"
    )
    evaluate.add_argument("--image-size", type=_positive_int, default=512)

    for name, help_text in (
        ("score", "FROC/CPM with a confidence interval for a candidates CSV"),
        ("breakdown", "Sensitivity by nodule size for a candidates CSV"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument(
            "--candidates", type=Path, required=True, help="CSV in the LUNA16 submission format"
        )
        command.add_argument(
            "--annotations", type=Path, required=True, help="LUNA16 annotations.csv"
        )
        command.add_argument("--excluded", type=Path, help="LUNA16 annotations_excluded.csv")
        command.add_argument(
            "--scans",
            type=Path,
            metavar="FILE",
            help="Evaluated series UIDs, one per line (first CSV column); "
            "default: the scans in the candidates file",
        )
        command.add_argument("--out", type=Path, help="Write the results as JSON")
    commands.choices["breakdown"].add_argument(
        "--fp-rate",
        type=float,
        nargs="+",
        default=[0.125, 1.0, 8.0],
        help="False positives per scan at which to report (default: 0.125 1 8)",
    )

    compare = commands.add_parser(
        "compare", help="Paired bootstrap comparison of two candidates files on the same scans"
    )
    compare.add_argument("--baseline", type=Path, required=True, help="Candidates CSV of model A")
    compare.add_argument("--candidates", type=Path, required=True, help="Candidates CSV of model B")
    compare.add_argument("--annotations", type=Path, required=True, help="LUNA16 annotations.csv")
    compare.add_argument("--excluded", type=Path, help="LUNA16 annotations_excluded.csv")
    compare.add_argument(
        "--scans",
        type=Path,
        required=True,
        metavar="FILE",
        help="Series UIDs both models were evaluated on, one per line",
    )
    compare.add_argument("--samples", type=_positive_int, default=1000, help="Bootstrap draws")
    compare.add_argument("--out", type=Path, help="Write the comparison as JSON")

    crossval = commands.add_parser(
        "crossval", help="Pooled CPM over several LUNA16 folds, with each fold's CPM"
    )
    crossval.add_argument(
        "--fold",
        type=Path,
        nargs="+",
        required=True,
        metavar="DIR",
        help="Result folders with run.json, candidates.csv and test_scans.txt, one per fold",
    )
    crossval.add_argument("--annotations", type=Path, required=True, help="LUNA16 annotations.csv")
    crossval.add_argument("--excluded", type=Path, help="LUNA16 annotations_excluded.csv")
    crossval.add_argument("--samples", type=_positive_int, default=1000, help="Bootstrap draws")
    crossval.add_argument("--out", type=Path, help="Write the cross-validation as JSON")

    importing = commands.add_parser(
        "import-run", help="Copy a Kaggle results zip into results/ (without the weights)"
    )
    importing.add_argument(
        "source", type=Path, help="The downloaded results zip, or the folder it was extracted to"
    )
    importing.add_argument(
        "--results", type=Path, default=Path("results"), help="Results folder (default: results)"
    )

    compare_cam = commands.add_parser(
        "compare-explanations",
        help="Paired comparison of two Eigen-CAM reports (e.g. whole-slice vs local)",
    )
    compare_cam.add_argument(
        "--baseline", type=Path, required=True, help="eigencam*.csv of the first map"
    )
    compare_cam.add_argument(
        "--candidates", type=Path, required=True, help="eigencam*.csv of the second map"
    )
    compare_cam.add_argument("--samples", type=_positive_int, default=1000, help="Bootstrap draws")
    compare_cam.add_argument("--out", type=Path, help="Write the comparison as JSON")

    explain = commands.add_parser(
        "explain", help="Eigen-CAM maps and box energy for the top candidates of an evaluation"
    )
    explain.add_argument("--luna-root", type=Path, required=True, help="Folder with subset0..9")
    explain.add_argument("--annotations", type=Path, required=True, help="LUNA16 annotations.csv")
    explain.add_argument("--excluded", type=Path, help="LUNA16 annotations_excluded.csv")
    explain.add_argument(
        "--candidates", type=Path, required=True, help="candidates.csv from evaluate"
    )
    explain.add_argument(
        "--dataset",
        type=Path,
        help="Dataset folder from build-dataset, to reuse its input mode (default: gray)",
    )
    explain.add_argument("--weights", type=Path, required=True, help="Trained YOLO weights (.pt)")
    explain.add_argument("--out", type=Path, required=True, help="Folder for the reports")
    explain.add_argument(
        "--top", type=_positive_int, default=200, help="Candidates to explain (default: 200)"
    )
    explain.add_argument(
        "--scale",
        choices=explain_module.SCALES,
        default="p3",
        help="Detection scale whose input layer is explained (default: p3, the finest)",
    )
    explain.add_argument(
        "--window",
        type=_positive_int,
        metavar="CELLS",
        help="Local Eigen-CAM: radius in feature cells around each candidate "
        "(writes eigencam_local.*); default: the whole slice",
    )
    explain.add_argument("--confidence", type=float, default=0.01)
    explain.add_argument("--image-size", type=_positive_int, default=512)
    return parser


def _check_patients(args: argparse.Namespace) -> bool:
    scans = find_scans(args.luna_root)
    split_of = split_by_subset(
        {uid: subset for uid, (subset, _) in scans.items()},
        test_subset=args.test_subset,
        val_subset=args.val_subset,
    )
    report = check_patient_leaks(split_of, load_patient_ids(args.patients))
    if report.unmatched_scans:
        print(f"warning: {len(report.unmatched_scans)} scans have no patient ID", file=sys.stderr)
    for patient, splits in report.leaks.items():
        print(f"error: patient {patient} has scans in {', '.join(splits)}", file=sys.stderr)
    return report.ok


def _run_build(args: argparse.Namespace) -> int:
    if args.patients is not None and not _check_patients(args):
        return EXIT_ERROR

    def progress(uid: str, split: str, count: int) -> None:
        print(f"{split:<5} {count:>4} slices  {uid}")

    summary = build_dataset(
        args.luna_root,
        args.annotations,
        args.out,
        test_subset=args.test_subset,
        val_subset=args.val_subset,
        negatives=args.negatives,
        max_scans_per_split=args.max_scans,
        input_config=InputConfig(mode=args.input, stack_mm=args.stack_mm),
        progress=progress,
    )
    print(
        f"Scans: {summary.scans['train']} train, {summary.scans['val']} val, "
        f"{summary.scans['test']} test (test scans are evaluated on full volumes)"
    )
    print(f"Slices: {summary.slices['train']} train, {summary.slices['val']} val")
    print(f"Dataset config: {args.out / 'data.yaml'}")
    return EXIT_OK


def _run_evaluate(args: argparse.Namespace) -> int:
    detector = inference.ultralytics_detector(
        str(args.weights), confidence=args.confidence, image_size=args.image_size
    )

    input_config = load_input_config(args.splits.parent)
    if input_config.mode == "stack":
        print(f"Input: stacked slices {input_config.stack_mm:g} mm apart (from the dataset)")
    else:
        print("Input: gray slices (from the dataset)")

    def progress(uid: str, detections: int, candidates: int) -> None:
        print(f"{detections:>5} detections -> {candidates:>4} candidates  {uid}")

    result = evaluate_split(
        args.luna_root,
        args.annotations,
        args.splits,
        detector,
        args.out,
        split=args.split,
        excluded_csv=args.excluded,
        max_scans=args.max_scans,
        input_config=input_config,
        progress=progress,
    )
    print(f"\nScans: {result.total_scans}, nodules: {result.total_nodules}")
    print(
        f"Found nodules: {result.found_nodules}, false positives: {result.false_positives}, "
        f"duplicates ignored: {result.duplicate_candidates}, "
        f"on excluded findings: {result.excluded_candidates}"
    )
    for rate, sensitivity in zip(result.fp_rates, result.sensitivities, strict=True):
        print(f"  {rate:>5g} FP/scan  sensitivity {sensitivity:.3f}")
    report = json.loads((args.out / "froc.json").read_text(encoding="utf-8"))
    interval = report.get("cpm_interval")
    ci = f"  (95% CI {interval['lower']:.3f}-{interval['upper']:.3f})" if interval else ""
    print(f"CPM: {result.cpm:.4f}{ci}  (reports in {args.out})")
    return EXIT_OK


def _read_scan_ids(path: Path) -> list[str]:
    """Series UIDs from the first column of a text or CSV file, skipping a header row."""
    with path.open(encoding="utf-8", newline="") as handle:
        ids = [row[0].strip() for row in csv.reader(handle) if row and row[0].strip()]
    return [uid for uid in ids if uid.lower() != "seriesuid"]


def _load_scored(args: argparse.Namespace):
    candidates = load_candidates(args.candidates)
    annotations = load_annotations(args.annotations)
    excluded = load_annotations(args.excluded) if args.excluded is not None else {}
    if args.scans is not None:
        scans = _read_scan_ids(args.scans)
    else:
        scans = sorted({candidate.series_uid for candidate in candidates})
        print(
            f"note: evaluating the {len(scans)} scans in the candidates file; pass --scans to "
            "include scans without candidates",
            file=sys.stderr,
        )
    return candidates, {uid: annotations.get(uid, []) for uid in scans}, scans, excluded


def _write_json(path: Path | None, data: object) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _run_score(args: argparse.Namespace) -> int:
    candidates, nodules, scans, excluded = _load_scored(args)
    result = compute_froc(candidates, nodules, scan_ids=scans, excluded_by_scan=excluded)
    interval = bootstrap_cpm(candidates, nodules, scan_ids=scans, excluded_by_scan=excluded)
    print(f"Scans: {result.total_scans}, nodules: {result.total_nodules}")
    for rate, sensitivity in zip(FP_RATES, result.sensitivities, strict=True):
        print(f"  {rate:>5g} FP/scan  sensitivity {sensitivity:.3f}")
    print(f"CPM: {result.cpm:.4f}  (95% CI {interval.lower:.3f}-{interval.upper:.3f})")
    _write_json(
        args.out,
        {
            "cpm": result.cpm,
            "cpm_interval": {"lower": interval.lower, "upper": interval.upper},
            "fp_rates": list(result.fp_rates),
            "sensitivities": list(result.sensitivities),
            "total_scans": result.total_scans,
            "total_nodules": result.total_nodules,
        },
    )
    return EXIT_OK


def _run_compare_explanations(args: argparse.Namespace) -> int:
    baseline, candidate = read_explanations(args.baseline), read_explanations(args.candidates)
    result = explain_module.compare_energy_auc(baseline, candidate, samples=args.samples)
    intervals = [
        explain_module.energy_auc_interval(report, samples=args.samples)
        for report in (baseline, candidate)
    ]
    print(f"Candidates: {result['candidates']} on {result['scans']} scans")
    for name, auc, (lower, upper) in zip(
        (args.baseline.name, args.candidates.name),
        (result["auc_baseline"], result["auc_candidate"]),
        intervals,
        strict=True,
    ):
        print(f"  {name:<24} energy AUC {auc:.3f} (95% CI {lower:.3f}-{upper:.3f})")
    print(
        f"Difference: {result['difference']:+.3f} "
        f"(paired 95% CI {result['lower']:+.3f} to {result['upper']:+.3f}; "
        f"not better in {result['share_not_better']:.1%} of {result['samples']} draws)"
    )
    _write_json(
        args.out,
        {
            **result,
            "baseline_interval": list(intervals[0]),
            "candidate_interval": list(intervals[1]),
            "method": "percentile bootstrap resampling scans",
        },
    )
    return EXIT_OK


def _run_compare(args: argparse.Namespace) -> int:
    scans = _read_scan_ids(args.scans)
    annotations = load_annotations(args.annotations)
    nodules = {uid: annotations.get(uid, []) for uid in scans}
    excluded = load_annotations(args.excluded) if args.excluded is not None else {}
    baseline, candidate = load_candidates(args.baseline), load_candidates(args.candidates)
    result = compare_cpm(
        baseline,
        candidate,
        nodules,
        scan_ids=scans,
        excluded_by_scan=excluded,
        samples=args.samples,
    )
    a = compute_froc(baseline, nodules, scan_ids=scans, excluded_by_scan=excluded)
    b = compute_froc(candidate, nodules, scan_ids=scans, excluded_by_scan=excluded)
    print(f"Scans: {a.total_scans}, nodules: {a.total_nodules}")
    print("  FP/scan   baseline  candidates")
    for rate, sa, sb in zip(FP_RATES, a.sensitivities, b.sensitivities, strict=True):
        print(f"  {rate:>7g}   {sa:>8.3f}  {sb:>10.3f}")
    print(f"CPM: {result.cpm_baseline:.4f} -> {result.cpm_candidate:.4f}")
    print(
        f"Difference: {result.difference:+.4f} "
        f"(paired 95% CI {result.lower:+.3f} to {result.upper:+.3f}; "
        f"not better in {result.share_not_better:.1%} of {result.samples} draws)"
    )
    _write_json(args.out, asdict(result))
    return EXIT_OK


def _run_crossval(args: argparse.Namespace) -> int:
    folds = [read_fold(path) for path in args.fold]
    excluded = load_annotations(args.excluded) if args.excluded is not None else {}
    result = cross_validate(
        folds, load_annotations(args.annotations), excluded=excluded, samples=args.samples
    )
    for score in result.folds:
        subset = "?" if score.test_subset is None else score.test_subset
        print(
            f"  subset {subset}: {score.scans} scans, {score.nodules} nodules, "
            f"CPM {score.cpm:.4f}  ({score.path})"
        )
    print(f"Folds: {len(result.folds)} of 10; scans: {result.scans}, nodules: {result.nodules}")
    print(f"Mean CPM of the folds: {result.fold_cpm_mean:.4f} (SD {result.fold_cpm_sd:.4f})")
    print(f"Pooled CPM: {result.cpm:.4f}  (95% CI {result.cpm_lower:.3f}-{result.cpm_upper:.3f})")
    if not result.complete:
        print("note: not all ten subsets are covered yet", file=sys.stderr)
    _write_json(args.out, result.as_dict())
    return EXIT_OK


def _run_import(args: argparse.Namespace) -> int:
    target = import_run(args.source, args.results)
    files = sorted(path.name for path in target.iterdir())
    print(f"Imported {len(files)} files into {target}: {', '.join(files)}")
    return EXIT_OK


def _run_breakdown(args: argparse.Namespace) -> int:
    candidates, nodules, scans, excluded = _load_scored(args)
    breakdowns = sensitivity_by_size(
        candidates, nodules, scan_ids=scans, excluded_by_scan=excluded, fp_rates=args.fp_rate
    )
    for breakdown in breakdowns:
        print(f"\nAt {breakdown.fp_rate:g} FP/scan (sensitivity {breakdown.sensitivity:.3f}):")
        for row in breakdown.rows:
            share = "-" if row.sensitivity is None else f"{row.sensitivity:.0%}"
            print(f"  {row.size:<14} {row.detected:>4} of {row.nodules:<4} detected  {share:>5}")
    _write_json(args.out, [breakdown.as_dict() for breakdown in breakdowns])
    return EXIT_OK


def _run_explain(args: argparse.Namespace) -> int:
    input_config = load_input_config(args.dataset) if args.dataset else InputConfig()
    explainer = explain_module.ultralytics_explainer(
        str(args.weights),
        scale=args.scale,
        confidence=args.confidence,
        image_size=args.image_size,
        window=args.window,
    )
    summary = explain_candidates(
        args.luna_root,
        args.annotations,
        args.candidates,
        explainer,
        args.out,
        excluded_csv=args.excluded,
        input_config=input_config,
        top=args.top,
        name="eigencam_local" if args.window else "eigencam",
        notes={"scale": args.scale, "window": args.window},
        progress=lambda done, total: print(f"\r{done}/{total} candidates", end="", flush=True),
    )
    print()
    for label, values in summary["by_label"].items():
        print(f"{label:<15} {values['count']:>4}  median box energy {values['median_energy']:.3f}")
    auc = summary["energy_auc"]
    if auc is not None:
        print(f"Box energy separates nodules from false positives with AUC {auc:.3f}")
    print(f"Reports in {args.out}")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "build-dataset": _run_build,
        "evaluate": _run_evaluate,
        "score": _run_score,
        "breakdown": _run_breakdown,
        "compare": _run_compare,
        "crossval": _run_crossval,
        "import-run": _run_import,
        "compare-explanations": _run_compare_explanations,
        "explain": _run_explain,
    }
    try:
        return handlers[args.command](args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
