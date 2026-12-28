# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project follows
[Semantic Versioning](https://semver.org/).

## [0.18.0] - 2026-12-28

### Added

- `src/lungnodule/metadata/luna16_patients.csv`: the LIDC-IDRI patient of
  each of the 888 LUNA16 scans, from the collection's public metadata on TCIA
  (CC BY 3.0); 887 patients, and only LIDC-IDRI-0332 has two scans.
- `folds.separate_patients` and `folds.load_luna16_patients`.

### Changed

- `build_dataset` always keeps each patient in one split: a patient's scans
  outside its main split (test, then train, then validation) are marked
  `excluded` in `splits.csv` and listed in `dataset/patients.json`. The
  notebook prints them, records them in `run.json` (`excluded_scans`) and
  adds `patients.json` to the results zip.
- `build-dataset --patients` replaces the shipped table instead of stopping
  the build when a patient spans two splits.

### Verified

- No subset 9 test scan, the test set of every committed run, belongs to a
  patient with another scan in LUNA16, so those results have no patient
  overlap between training and testing.

## [0.17.0] - 2026-12-28

### Added

- `lungnodule.crossval` and `lungnodule crossval --fold DIR...`: scores
  several LUNA16 folds together as one submission (pooled FROC/CPM with a
  bootstrap interval over scans), beside each fold's own CPM and their mean
  and SD. Folds must share model, input mode and seed and test disjoint
  scans; a fold's test subset comes from `run.json` or its
  `luna16-subset<k>-...` folder name. On the committed YOLO26s subset 9 run
  alone it reproduces CPM 0.872 and its interval exactly.
- `lungnodule.results_import` and `lungnodule import-run <zip>`: copies a
  finished run's reports from the Kaggle results zip (or its extracted
  folder) into `results/luna16-subset<k>-<model>-<input>[-seed<s>]`, never
  the weights; quick runs and existing folders are refused.
- `evaluate_split` writes `<split>_scans.txt` with every evaluated scan, and
  the notebook ships `results/test_scans.txt` in the results zip.

### Changed

- Notebook: `TEST_SUBSET` alone chooses the fold; `VAL_SUBSET` follows as the
  subset before it (`crossval.validation_subset`; 9 -> 8 as before, 0 -> 9),
  and `run.json` records both. Step 9 explains the ten-fold runs.
- README: ten-fold cross-validation plan for YOLO26s (2.5D, seed 0), about
  25 free Kaggle GPU hours for the nine remaining folds.

## [0.16.2] - 2026-12-24

### Added

- `lungnodule.sessions.copy_finished_run`: the notebook's `EVALUATE_ONLY`
  also accepts the results zip downloaded from a finished version (with
  `weights/best.pt` beside `runs/<run>/`), uploaded as a private dataset, for
  when the version itself is gone. A version output is preferred, and two
  copies of the run are refused.

### Verified

- The 20 mm link cap of 0.16.0 leaves the other models unchanged: Faster
  R-CNN seeds 0 and 1 and YOLO26s seed 1, evaluated again on Kaggle from their
  saved weights, give candidate files identical line by line to the committed
  ones (CPM 0.756, 0.758 and 0.863;
  `results/rtdetr-l-merge-check/merge_check.json`).

## [0.16.1] - 2026-12-23

### Added

- RT-DETR-L with its own recipe (AdamW at 1e-4) on the 2.5D input, both
  seeds, evaluated with the capped merge of 0.16.0:
  `results/luna16-subset9-rtdetr-l-stack/` (CPM 0.770) and
  `results/luna16-subset9-rtdetr-l-stack-seed1/` (CPM 0.788), both identical
  with the official LUNA16 algorithm. Mean 0.779: below both YOLO models,
  level with Faster R-CNN. They complete the architecture table on test
  subset 9.

### Changed

- The README separates what both RT-DETR-L seeds show from what seed 0 alone
  suggested, and its notes no longer sit inside the Faster R-CNN list.

## [0.16.0] - 2026-12-20

### Fixed

- `merge_detections` caps the distance at which slice detections link into one
  3D candidate at 20 mm (`MAX_LINK_RADIUS_MM`). RT-DETR's low-confidence boxes
  of up to 200 mm radius chained whole scans into single candidates centered
  far from the nodules, which is why RT-DETR-L AdamW seed 0 scored CPM 0.605
  on the test scans after the best validation score of any model. On 50 local
  training scans the cap raises it from 51 to 60 of 61 nodules found and
  leaves YOLO26s unchanged (`results/rtdetr-l-merge-check/merge_check.json`).
  RT-DETR test scores computed before this version understate the model.

### Added

- `build_dataset(export=False)` writes only the scan split and input settings.
- `EVALUATE_ONLY` in the Kaggle notebook evaluates a finished run, added as
  Input, again without training it; `run.json` records `evaluate_only`.

## [0.15.1] - 2026-12-20

### Added

- RT-DETR-L on the 2.5D input, seed 1, with the optimizer recipe replaced in
  0.15.0, in `results/luna16-subset9-rtdetr-l-stack-auto-optimizer-seed1/`:
  CPM 0.673 (95% CI 0.580 to 0.760, re-scored with the official algorithm).
  Training collapsed after warmup as for seed 0 but recovered, without
  settling. Compared with all six runs in the table, and left out of it
  because its recipe had already been replaced.
- Per-epoch training history of both YOLO26s runs.

### Changed

- The README, the code comments and the notebook describe both seeds: the
  automatic optimizer makes RT-DETR-L's training unstable, it does not always
  make it fail.

## [0.15.0] - 2026-12-19

### Added

- RT-DETR-L on the 2.5D input, seed 0, in
  `results/luna16-subset9-rtdetr-l-stack-diverged/`: a failed training kept
  as a record. Ultralytics' automatic optimizer (MuSGD, lr0 0.01) made
  validation mAP50-95 fall from 0.309 to 0.008 when warmup ended; the
  evaluated epoch-2 checkpoint scores CPM 0.214 (re-scored with the official
  algorithm). Its training curves show the collapse against the learning
  rate.
- `excluded_from_comparison` in a run summary leaves the run out of the
  README's architecture table; a reason is required.
- `results/rtdetr-l-recipe-check/`: a local four-epoch check on 50 subset-0
  scans. MuSGD collapses at the end of warmup as on Kaggle; AdamW at 1e-4
  keeps improving (validation mAP50-95 0.099 at epoch 4).

### Changed

- RT-DETR trains with its paper's optimizer: AdamW, lr0 1e-4, weight decay
  1e-4, bias warmup from zero (`lungnodule.ultralytics_training.RECIPES`).
  The YOLO models keep Ultralytics' automatic choice. The Kaggle notebook
  prints which recipe a model uses.

## [0.14.0] - 2026-12-18

### Added

- Ultralytics models (RT-DETR, YOLO) can be trained across sessions:
  `lungnodule.ultralytics_training.train_ultralytics` takes `max_hours`,
  after which it pauses at the end of the last epoch that fits, keeping the
  checkpoint with its optimizer as `weights/state.pt`, and `resume_from`,
  which continues with Ultralytics' resume (weights, EMA, optimizer,
  schedule and early-stopping counter). Ultralytics does not save its random
  generators, so a resumed run is a fair continuation rather than an exact
  replay. Tests pause and resume real YOLO and RT-DETR training on the CPU,
  and RT-DETR on the GPU when one is available.
- `lungnodule.sessions`: the paused/finished status shared by Faster R-CNN
  and the Ultralytics models.

### Changed

- The Kaggle notebook pauses every model at `MAX_TRAIN_HOURS` and resumes
  any of them with `RESUME = True`, so RT-DETR-L runs that need more than one
  12-hour version are no longer lost.
- `read_training_history` adds up training time over sessions: Ultralytics
  restarts its clock when a run is resumed.

## [0.13.2] - 2026-12-17

### Added

- Faster R-CNN on the 2.5D input, seed 1, in
  `results/luna16-subset9-fasterrcnn-stack-seed1/`: CPM 0.758 (95% CI
  0.689-0.813), re-scored offline with the port of the official algorithm.
  It matches seed 0 (paired difference +0.001, 95% CI -0.042 to +0.036) and
  is below every YOLO run by 0.088 to 0.114, all paired intervals below zero.
  The first run trained across two Kaggle sessions with pause and resume
  (epochs 1-40, then 41-50); its training curves shade the resumed session.
- `tests/test_results_files.py`: every committed result folder must agree
  with itself (CPM, candidates, scans, size breakdown, run record, training
  history) and its comparisons must use the CPMs of committed runs.

### Changed

- README: with both seeds, Faster R-CNN's deficit is on 10-20 mm and small
  nodules; seed 0's misses of 6-10 mm nodules and its high candidate count did
  not repeat.

## [0.13.1] - 2026-12-13

### Fixed

- Resuming a Faster R-CNN run paused on a GPU failed with "RNG state must be
  a torch.ByteTensor": the saved state was loaded onto the GPU, random
  generator states included. It is now loaded to the CPU. A new test pauses
  and resumes on CUDA when a GPU is available.

### Changed

- The Kaggle notebook stops when more than one paused version is added as
  Input, instead of resuming from whichever it found first, and its
  instructions say how much GPU quota a version uses.

## [0.13.0] - 2026-12-09

### Added

- Faster R-CNN training can be split across sessions: `train_faster_rcnn`
  takes `max_hours`, after which it pauses with the full training state saved,
  and `resume_from`, which continues a paused run with the same schedule.
  `training_status` reports whether a run finished or paused. On the CPU a
  paused and resumed run ends with the same weights as an uninterrupted one.
- `MAX_TRAIN_HOURS` and `RESUME` in the Kaggle notebook, so Faster R-CNN runs
  longer than Kaggle's 12-hour limit finish over two versions. Evaluation and
  the results archive wait until training has finished.

## [0.12.3] - 2026-12-08

### Added

- Faster R-CNN on the 2.5D input, seed 0, in
  `results/luna16-subset9-fasterrcnn-stack/`: CPM 0.756 (95% CI 0.688-0.822),
  re-scored offline with the port of the official algorithm. It is below every
  YOLO run by 0.090 to 0.116 (all paired intervals below zero), with 4.3 times
  YOLO26s's parameters and about 5 times its evaluation time per scan.
- Training curves of the Faster R-CNN run drawn from its per-epoch history.

## [0.12.2] - 2026-12-06

### Added

- YOLO26s on the 2.5D input with seed 1, in
  `results/luna16-subset9-yolo26s-stack-seed1/`: CPM 0.863 (95% CI
  0.801-0.914), re-scored offline with the port of the official algorithm.
  Over two seeds each, YOLO26s (mean 0.867) is not detectably better than
  YOLOv5su (0.854): paired differences seed for seed +0.011 and +0.016, both
  intervals including zero.

## [0.12.1] - 2026-12-06

### Added

- First architecture comparison run: YOLO26s on the 2.5D input, seed 0, in
  `results/luna16-subset9-yolo26s-stack/`. CPM 0.872 (95% CI 0.814-0.929),
  re-scored offline with the port of the official algorithm; +0.011 over
  YOLOv5su seed 0 (paired 95% CI -0.025 to +0.044).
- `scripts/architecture_table.py` builds the README's architecture table from
  the `summary.json` files, and a test fails if the README differs.
- Model size and training time recorded in the summaries of the two YOLOv5su
  2.5D runs, taken from their `results.csv`.

## [0.12.0] - 2026-12-05

### Added

- `lungnodule.inference.ARCHITECTURES` and `load_architecture`: YOLOv5su,
  YOLO26s and RT-DETR-L through Ultralytics. The detector and Eigen-CAM
  adapters work unchanged with the new models.
- `lungnodule.fasterrcnn`: torchvision's Faster R-CNN (ResNet-50 FPN v2,
  COCO-pretrained) with nodule-sized anchors, trained on the same dataset with
  early stopping on validation mAP50-95, and a detector adapter.
- `lungnodule.detection_metrics`: COCO-style slice-level AP and mAP50-95.
- `lungnodule.runinfo`: epochs, best epoch, training time, model size and
  evaluation time of a run, written to `run.json`.
- Notebook: `MODEL` setting, timed evaluation and `results/run.json` in the
  download; run and archive names include the model.
- Static tests of the Kaggle notebook (every code cell compiles; names and
  defaults).

## [0.11.1] - 2026-12-02

### Added

- `results/luna16-subset9-gray-seed1/`: the single-slice run with seed 1. CPM
  0.751 (95% CI 0.687-0.812); paired difference with seed 0 +0.004 (-0.042 to
  +0.049) and with the 2.5D seed-1 run -0.095 (-0.175 to -0.019). Both inputs
  now have two seeds, and the 2.5D gain holds for both.

### Changed

- Corrected the local Eigen-CAM result. On the single-slice seed-1 run the
  local map does not beat the whole-slice map (AUC 0.599 vs. 0.633, paired
  difference -0.034, -0.137 to +0.056), so the 0.11.0 finding that it
  separates nodules from false positives does not replicate. The README now
  reports both runs and drops the planned re-ranking by local box energy.

## [0.11.0] - 2026-12-02

### Added

- `lungnodule.explain.energy_auc`, `energy_auc_interval` and
  `compare_energy_auc`: Eigen-CAM energy AUC with a percentile bootstrap
  interval that resamples scans, and a paired comparison of two reports on the
  same candidates. `lungnodule.explanations.read_explanations` loads a report.
- `lungnodule compare-explanations`, which compares two Eigen-CAM reports.
- `results/luna16-subset9-stack-seed1/`: the 2.5D run with seed 1. CPM 0.846
  (95% CI 0.775-0.907); paired difference with seed 0 -0.015 (-0.047 to
  +0.016) and with the single-slice run +0.099 (+0.039 to +0.168). The local
  Eigen-CAM separates nodules from false positives with AUC 0.686 (0.583-0.777)
  against 0.561 (0.438-0.686) for the whole-slice map; paired difference
  +0.124 (+0.016 to +0.221).

## [0.10.0] - 2026-11-30

### Added

- `lungnodule.explain.local_eigen_cam`: Eigen-CAM computed on a window of the
  feature map around a candidate, so the first component describes the
  candidate's neighbourhood instead of the whole slice, where it followed the
  body outline.
- `ultralytics_explainer(..., window=N)` and `lungnodule explain --window N`
  (reports named `eigencam_local.*`); `explain_candidates` takes `name` and
  `notes`, and passes each candidate's pixel position to the explainer.
- Kaggle notebook settings `SEED` and `EIGENCAM_WINDOW`; it now writes both the
  whole-slice and the local Eigen-CAM reports, and names the results archive
  after the input, seed and test subset.

## [0.9.1] - 2026-11-26

### Added

- `results/luna16-subset9-gray-control/`: a single-slice run with the same
  early stopping as the 2.5D run. Training is deterministic (seed 0), and the
  run produced candidates byte-identical to the first single-slice run, so
  early stopping does not explain the 2.5D gain. Its Eigen-CAM report shows no
  separation either (AUC 0.50).

## [0.9.0] - 2026-11-26

### Added

- `lungnodule.froc.compare_cpm` and `lungnodule compare`: paired bootstrap of
  the CPM difference between two candidate sets on the same scans.
- `results/luna16-subset9-stack/`: the full Kaggle run with the 2.5D input and
  early stopping. CPM 0.861 (95% CI 0.802-0.920) on the 88 subset 9 scans,
  against 0.747 with single slices; paired difference +0.114 (95% CI +0.060 to
  +0.176). At 1 false positive per scan, 80% of nodules under 6 mm are found,
  up from 69%.
- The run's Eigen-CAM report: box energy does not separate nodules from false
  positives in this setup (AUC 0.42); the maps follow large anatomical
  structures.

### Changed

- `bootstrap_cpm` shares its resampling code with `compare_cpm`; intervals are
  unchanged (the single-slice run still gives 0.690-0.801).

## [0.8.0] - 2026-11-24

### Added

- `lungnodule.explain`: Eigen-CAM maps (`eigen_cam`), with the principal
  component's sign oriented to follow the mean activation; `box_energy`, the
  share of a map inside a box; `overlay`; and `ultralytics_explainer`, which
  hooks the layer feeding a chosen detection scale (P3 by default).
- `lungnodule explain` and `lungnodule.explanations.explain_candidates`: for
  the top candidates of an evaluation, label each with the LUNA16 hit
  criterion, measure its box energy on its center slice and report the median
  energy per label and the AUC of energy for nodules against false positives
  (`eigencam.csv`, `eigencam.json`, `eigencam.png`).
- Kaggle notebook: an Eigen-CAM section after the evaluation, and the trained
  `best.pt` in the results archive.

## [0.7.0] - 2026-11-22

### Added

- 2.5D input: `lungnodule build-dataset --input stack` puts the slices about
  `--stack-mm` (default 2 mm) on either side of each slice in the color
  channels. The offset in slices is computed from each scan's spacing.
- `preprocessing.json` in every built dataset. `lungnodule evaluate` and
  `evaluate_split(..., input_config=...)` use it, so evaluation always matches
  the training input; datasets without the file are read as gray.
  `froc.json` records the input used.
- Kaggle notebook settings `INPUT_MODE`, `STACK_MM` and `PATIENCE` (early
  stopping, default 20 epochs); hue and saturation augmentation are off in
  stack mode.

### Changed

- `export_slices` and `detect_scan` take an `InputConfig` instead of a
  `window` argument.
- The Ultralytics adapter passes images in BGR order, as Ultralytics expects;
  gray inputs are unaffected.

## [0.6.0] - 2026-11-20

### Added

- `lungnodule.breakdown.sensitivity_by_size` and the `lungnodule breakdown`
  command: detected nodules by size at chosen false-positive rates. On subset 9,
  at 1 FP per scan: 69% of nodules under 6 mm, 85% of 6-10 mm, 90% of 10-20 mm
  and 100% of 20 mm or more.
- `lungnodule score`: FROC/CPM with a bootstrap interval for any candidates
  file, without images or a GPU.
- `results/luna16-subset9/`: the run's `candidates.csv`, the list of test
  scans and `by_size.json`.

### Fixed

- Bootstrap intervals are reproducible across Python processes. Scans were
  processed in set order, which depends on the string hash seed, so the same
  seed could give different draws. The subset 9 interval, recomputed from the
  full-precision candidates in sorted order, is 0.690-0.801. Earlier figures
  (0.685-0.801 from a copy with rounded probabilities, then 0.688-0.805) are
  superseded.

## [0.5.0] - 2026-11-18

### Added

- First full results: CPM 0.747 (95% CI 0.690–0.801, see 0.6.0) on the 88 scans of LUNA16
  subset 9, with the FROC curve, training curves and a summary in
  `results/luna16-subset9/`. The candidates were re-scored offline with the
  port of the official algorithm and give identical sensitivities.
- `lungnodule.froc.bootstrap_cpm`: percentile bootstrap confidence interval for
  the CPM, resampling scans with replacement.
- `froc.json` from `lungnodule evaluate` and the notebook now includes
  `cpm_interval`, and the CLI prints the interval next to the CPM.
- The Kaggle notebook zips every result into `lung_nodule_results.zip` and turns
  off Ultralytics' Ray Tune callback, which printed warnings on Kaggle.

### Changed

- The README describes the evaluation as scan-level: the run split by scan
  without the optional patient check.

## [0.4.0] - 2026-11-16

### Changed

- Sensitivities are interpolated along the FROC curve by default, as in the
  official LUNA16 script; `interpolate=False` keeps the previous mode.

### Added

- Candidate counts in `FrocResult`, `lungnodule evaluate` and the notebook:
  found nodules, false positives, ignored duplicates and candidates on
  excluded findings.
- `scripts/validate_official.py`: on the official sample submission, the
  seven sensitivities match the official FROC curve to within 4e-10.
- Tests against a Python 3 port of the official evaluation algorithm.

## [0.3.0] - 2026-11-14

### Added

- `lungnodule.inference`: run a detector over every slice of a scan, with an
  adapter for trained Ultralytics YOLO weights (`[train]` extra).
- `lungnodule.candidates`: merge slice detections into 3D candidates.
- `lungnodule.evaluation` and `lungnodule evaluate`: scan-level FROC/CPM on
  whole test scans, writing `candidates.csv` and `froc.json`.
- Kaggle notebook for training and evaluation, with a quick smoke-test mode.

### Changed

- The hit criterion now matches the official LUNA16 script exactly: strictly
  inside the radius, and 10 mm for findings without a recorded diameter.
- `.mhd` files outside subset folders, such as LUNA16's lung masks, are
  ignored instead of stopping the dataset build.

## [0.2.0] - 2026-11-13

### Added

- Train, validation and test split by LUNA16 subset, so every slice of a scan
  stays in one split.
- Patient leak check against LIDC-IDRI metadata, reporting both leaking
  patients and scans that could not be checked.
- `lungnodule build-dataset` command that exports an Ultralytics-ready YOLO
  dataset (`data.yaml`, `splits.csv`, train and validation slices).
- `--max-scans` option for quick experiments on a free GPU.

## [0.1.1] - 2026-11-11

### Added

- CT preprocessing: read `.mhd` scans with SimpleITK, apply a lung window and
  export PNG slices with YOLO labels sized to each nodule's cross-section.
- Background slices sampled only from slices that do not touch any nodule.

## [0.1.0] - 2026-11-10

### Added

- Scan-level FROC analysis and CPM metric with the LUNA16 hit criterion.
- Readers for LUNA16 annotation and candidate CSV files.
- World-to-voxel coordinate conversion, including flipped axes.

[0.18.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.16.2...v0.17.0
[0.16.2]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.16.1...v0.16.2
[0.16.1]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.16.0...v0.16.1
[0.16.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.15.1...v0.16.0
[0.15.1]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.15.0...v0.15.1
[0.15.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.13.2...v0.14.0
[0.13.2]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.13.1...v0.13.2
[0.13.1]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.12.3...v0.13.0
[0.12.3]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.12.2...v0.12.3
[0.12.2]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.12.1...v0.12.2
[0.12.1]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/jonahernan99/lung-nodule-detection/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/jonahernan99/lung-nodule-detection/releases/tag/v0.1.0
