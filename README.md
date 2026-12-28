# Lung Nodule Detection

[![CI](https://github.com/jonahernan99/lung-nodule-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/jonahernan99/lung-nodule-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-AGPL--3.0-blue)

**An independent reimplementation of my B.Eng. thesis on detecting lung nodules
in CT scans, rebuilt with a stricter, scan-level evaluation.**

> **Status:** nine full training runs done. With a [2.5D input](#25d-input-experiment)
> that stacks neighbouring slices, the detector reaches a **CPM of 0.861**
> (95% CI 0.802–0.920) on 88 held-out LUNA16 scans with false positives counted
> per scan, up from 0.747 with single slices (paired difference +0.114, 95% CI
> +0.060 to +0.176). A control run rules out early stopping as the cause, and
> with a second training seed for each input the gap holds (0.751 vs. 0.846,
> paired difference +0.095, 95% CI +0.019 to +0.175). Eigen-CAM box energy
> does not reliably separate nodules from false positives: a local map helped
> on one run (AUC 0.686) but not on another (0.599). See [Results](#results).
> In progress: an [architecture comparison](#architecture-comparison-in-progress)
> on the 2.5D input. Over two seeds each, the newest YOLO (YOLO26s, mean CPM
> 0.867) is not detectably better than YOLOv5su (0.854); a two-stage Faster
> R-CNN is clearly worse on both of its seeds (mean 0.757) and four times larger.
> RT-DETR-L trained unstably on both seeds with Ultralytics' automatic optimizer;
> with its own recipe it reached the best validation score of any model, and its
> low test score exposed a bug in how slice boxes become 3D candidates. With the
> bug fixed, its two seeds average CPM 0.779: level with Faster R-CNN and below
> both YOLO models. Next, YOLO26s is trained on all ten LUNA16 folds for a
> cross-validated CPM ([plan](#ten-fold-cross-validation-planned)).

## Background

Lung nodules are the main early indicator of lung cancer, and radiologists can
miss around a quarter of them in CT scans. For my thesis at the
[BIVL²ab lab](https://noesis.uis.edu.co/entities/publication/4b44ab5b-d4e8-49c6-8d12-509ff69b15f4),
Universidad Industrial de Santander (2023), I adapted YOLOv5s to localize
nodules on 2D CT slices from LIDC-IDRI. Dylan Villalba led the Eigen-CAM
explainability work, and the project was advised by Prof. Fabio Martínez and
Prof. Franklin Sepúlveda. The original code stayed with the lab; this
repository is new code written from scratch.

### What this reimplementation changes

| | Thesis (2023) | This repository |
| --- | --- | --- |
| Data split | Mostly by 2D slice | By scan, using LUNA16's ten official subsets |
| False-positive rate in FROC/CPM | Per slice | Per scan, as in the LUNA16 challenge |
| Code | Kept by the lab | Open source, tested, with CI |

Splitting by slice lets nearly identical neighbouring slices of the same scan
land in both training and test sets, which inflates results. Rates per slice
are also far more lenient than per scan, since one CT scan has around 200
slices. The thesis reported **88.0% CPM** under those conditions. Expect this
repository's numbers to come out lower and more realistic, and both will be
reported side by side with their evaluation protocols.

## Results

Two full runs on a free Kaggle GPU with
[`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb), on the same
split: trained on LUNA16 subsets 0–7, model selection on subset 8, tested on
subset 9 (88 scans, 105 nodules). Both use Ultralytics YOLOv5s (`yolov5su`,
anchor-free head) on 512 px slices and are evaluated with the best validation
checkpoint.

| Input (sensitivity at FP per scan) | 0.125 | 0.25 | 0.5 | 1 | 2 | 4 | 8 | **CPM** (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single slice (v0.4.0, 100 epochs) | 0.486 | 0.590 | 0.724 | 0.800 | 0.867 | 0.876 | 0.886 | 0.747 (0.690–0.801) |
| Single slice, second seed (v0.10.0) | 0.581 | 0.600 | 0.714 | 0.781 | 0.838 | 0.857 | 0.886 | 0.751 (0.687–0.812) |
| 2.5D stack (v0.8.0, early stopping) | 0.714 | 0.781 | 0.838 | 0.876 | 0.933 | 0.943 | 0.943 | **0.861** (0.802–0.920) |
| 2.5D stack, second seed (v0.10.0) | 0.629 | 0.762 | 0.848 | 0.895 | 0.905 | 0.933 | 0.952 | **0.846** (0.775–0.907) |

- **The 2.5D input raises the CPM by 0.114**, with a paired 95% confidence
  interval of +0.060 to +0.176 (`lungnodule compare`, 1,000 resamples of the
  same 88 scans). The 2.5D run scored higher in every draw, and 10,000 draws
  give the same interval. The two separate intervals almost touch, which
  understates the evidence: a paired comparison removes the variation that
  comes from which scans are in the test set.
- The gain is largest where few false positives are allowed: at 1/8 per scan,
  sensitivity goes from 0.486 to 0.714. Both runs find 101 of the 105 nodules at
  some confidence; the 2.5D run ranks them above its false positives more often.
- **Control run.** The 2.5D run also used early stopping (it stopped at epoch
  81, best epoch 61), where the first run trained 100 epochs. A third run with
  single slices and the same early stopping stopped at epoch 56 and produced
  candidates byte-identical to the first run's: training is deterministic with
  seed 0, and the first run's best checkpoint was also epoch 32
  ([`summary.json`](results/luna16-subset9-gray-control/summary.json)). Early
  stopping therefore changed nothing, and the gain comes from the input.
- **A second training seed for each input.** Retrained with seed 1, the 2.5D
  model reaches 0.846
  ([`summary.json`](results/luna16-subset9-stack-seed1/summary.json)) and the
  single-slice model 0.751
  ([`summary.json`](results/luna16-subset9-gray-seed1/summary.json)). Neither
  input changes detectably between seeds (2.5D -0.015, 95% CI -0.047 to
  +0.016; single slice +0.004, -0.042 to +0.049). With seed 1 for both, the
  2.5D input is 0.095 higher (paired 95% CI +0.019 to +0.175). The gain is
  smaller than with seed 0 but holds, so it is not an accident of one
  training run.
- **Remaining caveats.** All runs are tested on one fold, and two seeds per
  input show the spread between runs only roughly. The 2.5D input was chosen
  from the size analysis below before the second run, not by comparing
  several models on the test set.
- **Checked independently:** both runs' candidates were re-scored offline with
  `compute_froc` and with the port of the official LUNA16 algorithm, giving the
  same seven sensitivities as Kaggle. Numbers, settings and candidates are in
  [`results/luna16-subset9/`](results/luna16-subset9/) (single slice) and
  [`results/luna16-subset9-stack/`](results/luna16-subset9-stack/) (2.5D), so
  anyone can re-score them with the official script or with `lungnodule score`
  (see [Score a candidates file](#score-a-candidates-file)).

![Scan-level FROC curve of the 2.5D run on 88 test scans, CPM 0.861](results/luna16-subset9-stack/froc.png)

### Detection by nodule size

The CPM averages over every nodule. Broken down by size
([single slice](results/luna16-subset9/by_size.json),
[2.5D](results/luna16-subset9-stack/by_size.json)), the first run's weak spot
was clear, and it is where the 2.5D input helped most:

| Nodule size | Nodules | 1/8 FP per scan: single slice | 1/8 FP: 2.5D | 1 FP per scan: single slice | 1 FP: 2.5D |
| --- | ---: | ---: | ---: | ---: | ---: |
| Under 6 mm | 45 | 16 (36%) | **25 (56%)** | 31 (69%) | **36 (80%)** |
| 6–10 mm | 34 | 18 (53%) | **24 (71%)** | 29 (85%) | 30 (88%) |
| 10–20 mm | 20 | 11 (55%) | **20 (100%)** | 18 (90%) | **20 (100%)** |
| 20 mm or more | 6 | 6 (100%) | 6 (100%) | 6 (100%) | 6 (100%) |

Small nodules are 43% of the test set. With single slices they accounted for
most of the misses: at one false positive per scan, 14 of the 21 missed nodules
were under 6 mm. On a 512 px slice such a nodule spans only a few pixels and
appears on few slices, so a 2D detector has little to go on. With the 2.5D
input the misses at that rate fall to 13, of which 9 are under 6 mm. The groups
above 6 mm are small (6 to 34 nodules), so their percentages are rough.

### Compared with the thesis

| | Thesis (2023) | This repository |
| --- | --- | --- |
| Data split | Mostly by 2D slice (LIDC-IDRI) | By scan: LUNA16 subset 9 held out |
| False positives counted | Per slice | Per scan |
| Model | YOLOv5s, anchor-based, tuned anchors | YOLOv5s, Ultralytics anchor-free head |
| CPM | 88.0% | **86.1%** with the 2.5D input (95% CI 80.2–92.0%); 74.7% with single slices |

The two numbers are not directly comparable, and the drop is expected. A scan
has around 200 slices, so "1 false positive per slice" allows about 200 per
scan; here it allows one. The held-out scans also share no slices with
training. The 74.7% is the honest estimate of how the single-slice approach
performs on unseen scans; the 2.5D input brings the stricter, per-scan figure
to 86.1%. (These runs split by scan; checked afterwards against the LIDC-IDRI
patient IDs, no test scan in subset 9 belongs to a patient with another scan
in LUNA16, so no patient is in both training and testing.) It is still well below
leading LUNA16 systems, which use 3D context and report averages over all ten
folds.

### Training curves

![Training and validation losses, precision, recall and mAP over 100 epochs](results/luna16-subset9/training_curves.png)

Training losses fall steadily, but validation losses reach their minimum
around epochs 25–45 and then rise, while validation mAP peaks near epoch 35 and
slowly declines: the model starts to overfit. Because `best.pt` keeps the best
validation epoch, the evaluated model is not the overfit final one, but the
second half of training spent GPU time without improving it. The notebook now
stops training 20 epochs after the best validation fitness (`PATIENCE`): the
2.5D run stopped at epoch 81, with its best epoch at 61
([curves](results/luna16-subset9-stack/training_curves.png)).

### 2.5D input (experiment)

A 2D detector sees one slice at a time. A small nodule and a vessel can look
the same there: the difference is in depth, where a vessel continues through
neighbouring slices and a nodule appears and fades within a few millimetres.
`--input stack` puts the slices about 2 mm on either side in the red and blue
channels, with the labeled slice in green, so the same YOLO network gets that
context without any change to its architecture.

- The distance is set in millimetres (`--stack-mm`) and converted per scan,
  since LUNA16 slice spacing ranges from about 0.6 to 2.5 mm. At 2 mm, a 6 mm
  nodule still crosses both neighbours.
- The choice is saved in `dataset/preprocessing.json` and read back by
  `evaluate`, so a model is always evaluated on the kind of image it was
  trained on.
- Ultralytics reads training images in BGR order and treats arrays passed to
  `predict` as BGR too, so the detector adapter reverses the stacked channels
  before predicting; a test checks that the two paths give the same array.
- Hue and saturation augmentation would mix the channels, so the notebook turns
  them off in `stack` mode.

**Result:** CPM 0.861 against 0.747 with single slices on the same 88 test
scans, a paired difference of +0.114 (95% CI +0.060 to +0.176), with the
largest gains on small nodules and at low false-positive rates. A single-slice
control run with the same early stopping reproduced the single-slice result
exactly, so the gain is due to the input (see [Results](#results)).

### Eigen-CAM explanations

The thesis used Eigen-CAM to show where the detector looks and to filter
candidates. Eigen-CAM projects a layer's activations onto their first
principal component, so it needs no gradients and works with a detector.
`lungnodule.explain` computes it for the layer that feeds the finest detection
scale (stride 8, a 64 x 64 map for a 512 px slice), the one that matters for
small nodules.

Looking at maps is not evidence on its own, so each map is also turned into a
number: the share of the map's weight inside the candidate's box. For the
highest-scoring candidates of an evaluation, `lungnodule explain` labels each
one with the LUNA16 hit criterion and reports the median box energy of real
nodules and of false positives, and the AUC of box energy as a separator. An
AUC near 0.5 would mean the maps cannot tell the two apart, which would argue
against using them as a filter.

```bash
lungnodule explain --luna-root path/to/luna16 --annotations annotations.csv \
  --excluded annotations_excluded.csv --candidates results/candidates.csv \
  --dataset dataset --weights best.pt --out results --top 200
```

It writes `eigencam.csv` (one row per candidate), `eigencam.json` (the
summary) and `eigencam.png` (maps of the top nodules and false positives).
Two implementation details are fixed explicitly: the arbitrary sign of the
principal component is oriented to follow the mean activation, and the
Ultralytics adapter checks that its hook captures every new image.

**Result on the 2.5D run** ([`eigencam.json`](results/luna16-subset9-stack/eigencam.json)):
among the top 200 candidates, 85 are nodules, 29 false positives and 86 lie on
excluded findings. The map is exactly zero inside 50 of the 85 nodule boxes,
even for detections with confidence near 0.9, and box energy does not separate
nodules from false positives (AUC 0.42). The single-slice control run gives the
same picture (AUC 0.50,
[`summary.json`](results/luna16-subset9-gray-control/summary.json)). The example maps show why: the first
principal component of this layer follows large structures such as the body
outline and lung borders, not the detected objects. In this setup, Eigen-CAM
cannot filter candidates. That is a result about this configuration (first
component, finest scale, sign following the mean activation), not about
saliency maps in general.

![Eigen-CAM maps for the top nodules and false positives of the 2.5D run](results/luna16-subset9-stack/eigencam.png)

**Local Eigen-CAM.** `--window N` restricts the decomposition to the feature
cells within N cells of each candidate (8 px per cell at the finest scale), so
the first component describes the candidate's neighbourhood rather than the
whole slice. Box energy then measures whether the candidate stands out
locally: a uniform map gives the box's share of the window. A synthetic test
checks the intended behaviour, a small spot that the whole-slice map misses
next to a large, strong pattern.

Both maps were computed for the top 200 candidates of the two seed-1 runs.
Energy AUC, nodules vs. false positives (95% CI):

| Run (top 200: nodules / false positives / scans) | Whole slice | Local, 4-cell window | Difference, paired |
| --- | ---: | ---: | ---: |
| 2.5D, seed 1 (89 / 43 / 69) | 0.561 (0.438–0.686) | 0.686 (0.583–0.777) | +0.124 (+0.016 to +0.221) |
| Single slice, seed 1 (75 / 41 / 70) | 0.633 (0.525–0.753) | 0.599 (0.490–0.721) | -0.034 (-0.137 to +0.056) |

The intervals resample scans, not candidates, since candidates from one scan
are not independent
([2.5D](results/luna16-subset9-stack-seed1/eigencam_comparison.json),
[single slice](results/luna16-subset9-gray-seed1/eigencam_comparison.json)).
On the 2.5D run the local map separated the groups better than the
whole-slice map; on the single-slice run it did not, and the whole-slice map
was slightly ahead. **The result does not replicate**, so local box energy is
not a reliable nodule signal in this setup. In both runs nodules have a
higher median local energy than false positives (0.26 vs. 0.11 and 0.19 vs.
0.10), but the overlap is large. An earlier version of this README reported
the local map as separating the groups from the first run alone; the second
run corrects that. All four energy AUCs measured so far (0.42 to 0.69) are
far from what a filter would need.

![Local Eigen-CAM maps for the top nodules and false positives of the 2.5D seed-1 run](results/luna16-subset9-stack-seed1/eigencam_local.png)

```bash
lungnodule explain ... --window 4      # writes eigencam_local.csv, .json and .png
lungnodule compare-explanations --baseline eigencam.csv --candidates eigencam_local.csv
```

### Architecture comparison (in progress)

Is the result specific to YOLOv5? The same pipeline now trains three other
detectors, each pretrained on COCO, on the same 2.5D slices, with the same
split, early stopping, seed setting and scan-level evaluation:

| Model | Family | Trained with |
| --- | --- | --- |
| YOLOv5su (current) | One-stage CNN | Ultralytics |
| YOLO26s | One-stage CNN, newest YOLO generation | Ultralytics |
| RT-DETR-L | Transformer detector | Ultralytics |
| Faster R-CNN (ResNet-50 FPN v2) | Two-stage CNN | torchvision, [`lungnodule.fasterrcnn`](src/lungnodule/fasterrcnn.py) |

How the comparison is kept fair:

- **One test set, one metric.** Every model is scored on the 88 subset-9 test
  scans with the same CPM, and differences are tested with the paired
  bootstrap (`lungnodule compare`).
- **The same best-epoch rule.** Ultralytics keeps the epoch with the highest
  validation mAP50-95; Faster R-CNN is trained with its own loop that applies
  the same rule ([`lungnodule.detection_metrics`](src/lungnodule/detection_metrics.py))
  and the same patience. Settings are chosen on the validation subset, never on
  the test scans.
- **Anchors sized for nodules.** Faster R-CNN's default anchors (32 to 512 px)
  are larger than most nodules in a 512 px slice, so they are set to 8 to
  128 px.
- **Cost as well as accuracy.** Each run writes `run.json` with the model's
  size, epochs, best epoch, training time and evaluation time per scan
  ([`lungnodule.runinfo`](src/lungnodule/runinfo.py)).
- **Two seeds per model,** as for the input comparison, since one run can
  mislead (see the local Eigen-CAM result above).

Three differences remain by design: each family keeps its usual augmentation
(Ultralytics' mosaic and color changes, horizontal flips for Faster R-CNN);
each model trains with its family's usual optimizer (Ultralytics' automatic
choice for the YOLO models, SGD with a cosine schedule for Faster R-CNN, and
AdamW at 1e-4 for RT-DETR, as in its paper, after Ultralytics' automatic
choice made its training unstable; see below); and Eigen-CAM is computed for the
Ultralytics models only.

**Results so far** (2.5D input, 88 test scans; the table is generated from the
result files by [`scripts/architecture_table.py`](scripts/architecture_table.py),
and a test fails if it drifts from them):

| Model | Seed | Sensitivity at 1/8 FP | at 1 FP | **CPM** (95% CI) | Parameters | Epochs (best) | Training | Evaluation per scan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv5su | 0 | 0.714 | 0.876 | 0.861 (0.802–0.920) | 9.2 M | 81 (61) | 1.7 h (77 s/epoch) | – |
| YOLOv5su | 1 | 0.629 | 0.895 | 0.846 (0.775–0.907) | 9.2 M | 71 (51) | 1.5 h (78 s/epoch) | – |
| YOLO26s | 0 | 0.695 | 0.905 | 0.872 (0.814–0.929) | 10.0 M | 68 (48) | 1.9 h (99 s/epoch) | 4.7 s |
| YOLO26s | 1 | 0.686 | 0.895 | 0.863 (0.801–0.914) | 10.0 M | 60 (40) | 1.7 h (103 s/epoch) | 4.7 s |
| RT-DETR-L | 0 | 0.438 | 0.848 | 0.770 (0.667–0.878) | 33.0 M | 27 (7) | 2.6 h (341 s/epoch) | 10.2 s |
| RT-DETR-L | 1 | 0.552 | 0.838 | 0.788 (0.721–0.856) | 33.0 M | 33 (13) | 3.2 h (351 s/epoch) | 10.0 s |
| Faster R-CNN | 0 | 0.610 | 0.781 | 0.756 (0.688–0.822) | 43.3 M | 30 (10) | 6.3 h (750 s/epoch) | 24.9 s |
| Faster R-CNN | 1 | 0.552 | 0.810 | 0.758 (0.689–0.813) | 43.3 M | 50 (30) | 10.7 h (770 s/epoch) | 21.5 s |

| Model | Seeds | Mean CPM | Spread between seeds |
| --- | ---: | ---: | ---: |
| YOLOv5su | 2 | 0.854 | 0.015 |
| YOLO26s | 2 | 0.867 | 0.010 |
| RT-DETR-L | 2 | 0.779 | 0.018 |
| Faster R-CNN | 2 | 0.757 | 0.001 |

- **YOLO26s and YOLOv5su are not detectably different.** With two seeds each,
  YOLO26s averages a CPM of 0.867 and YOLOv5su 0.854. Compared seed for seed
  on the same 88 scans, YOLO26s is ahead by +0.011 (paired 95% CI -0.025 to
  +0.044) and +0.016 (-0.027 to +0.057), smaller than the spread between
  seeds of one model (0.015 for YOLOv5su, 0.010 for YOLO26s). Seed 0's 0.872
  was the better draw of two, not a new level
  ([seed 0](results/luna16-subset9-yolo26s-stack/summary.json),
  [seed 1](results/luna16-subset9-yolo26s-stack-seed1/summary.json)).
- Both YOLO26s runs find 104 of the 105 nodules at some confidence
  (YOLOv5su: 101 and 103), but small nodules show no difference: 37 and 36 of
  the 45 under 6 mm at 1 false positive per scan, against 36 and 35.
- **Cost:** 9% more parameters and about 30% more training time per epoch
  (99 and 103 s vs. 77 and 78 s). YOLO26s reached its best epoch sooner (48
  and 40, against 61 and 51), so whole runs took about as long (1.9 and 1.7 h
  against 1.7 and 1.5 h). Kaggle does not record which GPU a session used, so
  times compare only roughly.
- **For this task the newer generation buys nothing measurable**: the 2.5D
  input (+0.114 CPM) matters far more than the choice between these two YOLO
  versions. The next runs test whether a different design, a two-stage
  detector (Faster R-CNN) or a transformer (RT-DETR), changes that.
- Eigen-CAM box energy does not separate nodules from false positives on
  YOLO26s either (AUC 0.563 and 0.540 whole slice, 0.570 and 0.574 local), in
  line with the negative result above.
- **Faster R-CNN is clearly worse, and the second seed confirms it: CPM 0.756
  and 0.758** (mean 0.757), the closest pair of seeds in this comparison
  (paired difference +0.001, 95% CI -0.042 to +0.036). Both seeds are below
  every YOLO run by 0.088 to 0.116, and all eight paired 95% intervals lie
  below zero (seed 1 against YOLOv5su seed 0: -0.103, -0.164 to -0.047)
  ([seed 0](results/luna16-subset9-fasterrcnn-stack/summary.json),
  [seed 1](results/luna16-subset9-fasterrcnn-stack-seed1/summary.json)).
  The validation subset had already shown it (best mAP50-95 0.399 and 0.412
  against 0.467 to 0.477 for the YOLO runs), so this is not a test-set
  accident.
- Where it loses on both seeds: at 1 false positive per scan it finds 18 and
  19 of the 20 nodules of 10 to 20 mm, where every YOLO run finds all 20, and
  33 and 30 of the 45 under 6 mm, against 35 to 37. It also finds fewer
  nodules at any score (100 and 98 of 105, against 101 to 104).
- Two things seed 0 suggested did not repeat. Its misses of 6 to 10 mm
  nodules (25 of 34 at 1 false positive per scan) were a property of that run:
  seed 1 finds 30, within the YOLO range of 30 to 33. And its 6,126
  candidates were not a trait of the architecture: seed 1 produces 3,171,
  within the YOLO range of 2,222 to 3,228. A conclusion from one seed would
  have been wrong on both points.
- **It is also the most expensive**: 4.3 times the parameters of YOLO26s
  (43.3 M), 750 and 770 s per epoch, and 24.9 and 21.5 s to evaluate a scan
  against 4.7 s for YOLO26s. Seed 0 peaked at epoch 10 and stopped at 30;
  seed 1 peaked at epoch 30 and stopped at 50, after 10.7 hours of training
  spread over two Kaggle sessions (see
  [Train and evaluate on Kaggle](#train-and-evaluate-on-kaggle)).
- **Caveat: this compares standard recipes, not tuned ones.** Ultralytics'
  training recipe (mosaic and scale augmentation, tuned schedules) has been
  refined on many detection tasks; the Faster R-CNN here uses torchvision's
  usual settings with horizontal flips only. In both seeds the validation
  mAP50-95 levels off at 0.38 to 0.41 within 10 to 20 epochs while the
  training loss keeps falling (seed 1: 0.0047 at its best epoch, 0.0026 at
  the last), the usual sign of overfitting. A tuned Faster R-CNN might close
  part of the gap, but any tuning would have to be chosen on the validation
  subset.

![Faster R-CNN seed 0 training loss and validation mAP50-95 by epoch](results/luna16-subset9-fasterrcnn-stack/training_curves.png)

![Faster R-CNN seed 1 training loss and validation mAP50-95 by epoch, with the resumed session shaded](results/luna16-subset9-fasterrcnn-stack-seed1/training_curves.png)

**RT-DETR-L with its own recipe lands between Faster R-CNN and the YOLO
models: CPM 0.770 and 0.788 (mean 0.779)**
([seed 0](results/luna16-subset9-rtdetr-l-stack/summary.json),
[seed 1](results/luna16-subset9-rtdetr-l-stack-seed1/summary.json)).

- **Below YOLO, level with Faster R-CNN.** Seed 1 is below all four YOLO
  runs, with every paired 95% interval below zero (-0.059 to -0.084); seed 0
  is 0.076 to 0.102 below them, with only one interval excluding zero.
  Against Faster R-CNN the four differences run from +0.012 to +0.031, all
  within chance. The two seeds differ by +0.018 (-0.086 to +0.120).
- **Its validation score does not carry over to the test scans.** Both seeds
  had the best validation mAP50-95 of any run (0.491 and 0.485, against 0.467
  to 0.477 for YOLO), peaked early (epochs 7 and 13) and trained stably
  (0.014 and 0.007 change per epoch after warmup; YOLO26s 0.012). Validation
  mAP50-95 scores boxes on single slices; CPM scores the per-scan candidates
  built from them, and RT-DETR-L loses ground in that step.
- **What repeats on both seeds:** weak ranking at the strict end (sensitivity
  0.438 and 0.552 at 1/8 false positive per scan, against 0.629 to 0.714 for
  YOLO), about 85,000 candidates, roughly 30 times as many as YOLO, and
  nodules never found despite a high-scoring candidate 4 to 14 mm away (for
  example 10.0 mm from a 4.7 mm nodule at 0.855). That pattern suggests the
  many low-confidence boxes still linked within 20 mm pull candidate centers
  off. The merge is not changed again on the strength of test scans: any
  further change will be chosen on scans outside the test subset and applied
  to every model.
- **What did not repeat:** seed 0 missed 4 of the 20 nodules of 10 to 20 mm,
  which seed 1 finds all of (with all 6 above 20 mm), and seed 0's lead on
  nodules under 6 mm (39 of 45 at 1 false positive per scan, against 35 to 37
  for YOLO) shrank to 33 on seed 1. As with Faster R-CNN, one seed would
  have suggested a size profile that a second seed does not support.
- **Cost:** 33.0 M parameters (3.3 times YOLO26s) and 341 and 351 s per
  epoch, but the early peak kept whole runs short (2.6 and 3.2 h, against
  1.7 to 1.9 h for YOLO26s and 6.3 and 10.7 h for Faster R-CNN). Evaluation
  takes 10 s per scan, twice YOLO26s and half of Faster R-CNN.

![Validation mAP50-95 by epoch of both RT-DETR-L AdamW seeds and both YOLO26s seeds](results/luna16-subset9-rtdetr-l-stack-seed1/training_curves.png)

**RT-DETR-L's first two runs used the wrong optimizer for it, and are kept as
a record, not in the table.** Both seeds trained with Ultralytics' automatic
choice, the same one that trained YOLO26s normally: MuSGD at a base learning
rate of 0.01, reaching 0.029 in its largest parameter group. Validation
mAP50-95 collapsed in both when the learning-rate warmup ended:

| Seed | Before the collapse | After | Best epoch | Epochs run | Test CPM (95% CI) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.309 (epoch 2) | 0.008 (epoch 3) | 2 (0.309) | 22 | 0.214 (0.153–0.289) |
| 1 | 0.129 (epoch 2) | 0.004 (epoch 6) | 55 (0.403) | 75 | 0.673 (0.580–0.760) |

- **Seed 1 recovered, but never settled.** After warmup, its validation
  mAP50-95 changed by 0.065 from one epoch to the next on average, against
  0.012 for YOLO26s, and was still falling to 0.031 at epoch 67. That points
  to a learning rate too high for this model, so a good epoch is partly luck:
  the same recipe gave one useless and one usable detector
  ([seed 0](results/luna16-subset9-rtdetr-l-stack-diverged/summary.json),
  [seed 1](results/luna16-subset9-rtdetr-l-stack-auto-optimizer-seed1/summary.json)).
- **Even the seed that recovered is clearly worse than every YOLO run,** by
  0.173 to 0.199 CPM, with all four paired 95% intervals below zero. Against
  Faster R-CNN the difference is not conclusive (-0.083 and -0.084, intervals
  from -0.189 to +0.018). It finds 96 of the 105 nodules at some score but
  ranks small ones low: none of the 45 under 6 mm at 1/8 false positive per
  scan, where YOLO26s seed 1 finds 22.
- **Why they stay out of the table:** the recipe was replaced in version
  0.15.0, after seed 0 failed on the validation subset and before seed 1's
  score was known. Leaving out only the low score, or keeping only the better
  one, would bias the comparison.

![Validation mAP50-95 by epoch of both RT-DETR-L seeds and of YOLO26s with the same optimizer choice](results/luna16-subset9-rtdetr-l-stack-auto-optimizer-seed1/training_curves.png)

The next runs train RT-DETR-L with its own recipe instead: AdamW at a
learning rate of 1e-4 with weight decay 1e-4, as in the RT-DETR paper (its
lower backbone learning rate and its gradient clipping have no Ultralytics
setting). Before spending more Kaggle quota, a local check on 50 subset-0
scans trained both recipes for four epochs: with MuSGD, validation mAP50-95
fell to 0 at epoch 3, when warmup reached the full learning rate, as on
Kaggle; with AdamW it rose every epoch, to 0.099 at epoch 4
([`recipe_check.json`](results/rtdetr-l-recipe-check/recipe_check.json)).
That shows training survives warmup, not how well RT-DETR-L will do.

**The first AdamW run exposed a bug in the pipeline, not in the model.**
Seed 0 trained stably (validation mAP50-95 changed by 0.014 per epoch after
warmup) and reached 0.493 at epoch 7, the highest validation score of any
run, yet scored CPM 0.605 on the test scans with 70,758 candidates. The cause
was the step that merges slice boxes into 3D candidates:

- RT-DETR keeps up to 300 boxes per slice. On 50 local scans, a quarter of
  its 220,414 boxes had a radius above 20 mm, up to 200 mm, nearly all with
  low confidence (median 0.017). YOLO26s's largest box radius is 15.6 mm.
- Two detections on neighboring slices were linked when their centers lay
  within the larger of their two radii. The lung-sized boxes therefore
  chained thousands of detections across a scan into one candidate, whose
  confidence-weighted center fell 60 to 170 mm from the nodule. The nodule's
  own strong detection disappeared into it.
- From 0.16.0 the linking reach is capped at 20 mm
  ([`candidates.py`](src/lungnodule/candidates.py)): a nodule is at most
  30 mm across, and the largest LUNA16 annotation is 32.3 mm.

Merging the same detections both ways on the 50 local subset-0 scans, which
both models trained on (so this checks the merge, not accuracy):

| Model | Merge | Candidates | Nodules found (of 61) | CPM |
| --- | --- | ---: | ---: | ---: |
| RT-DETR-L, AdamW, seed 0 | before 0.16.0 | 41,037 | 51 | 0.660 |
| RT-DETR-L, AdamW, seed 0 | capped at 20 mm | 49,484 | 60 | 0.843 |
| YOLO26s, seed 1 | before 0.16.0 | 2,058 | 61 | 0.934 |
| YOLO26s, seed 1 | capped at 20 mm | 2,058 | 61 | 0.934 |

([`merge_check.json`](results/rtdetr-l-merge-check/merge_check.json)). The
YOLO scores in the table should not change, since no YOLO box reaches the
cap. Every RT-DETR test score so far, including both MuSGD runs above,
understates the model. Seed 0 was trained again with the same recipe and
evaluated with the fixed merge: CPM 0.770 with 94 of 105 nodules found,
against 0.605 and 83 before, with a validation score within 0.003 of the
first training (RT-DETR is not deterministic on the GPU). That run is the one
in the table, a choice made before any re-scoring of the first weights.
Faster R-CNN's anchors reach 128 pixels, so its two runs, and one YOLO run as
a control, are evaluated again with `EVALUATE_ONLY` (from their saved weights,
without retraining). All three come out identical, every candidate unchanged:
6,126 and 3,171 for the two Faster R-CNN runs (CPM 0.756 and 0.758) and 3,204
for YOLO26s seed 1 (CPM 0.863), so the cap changes only RT-DETR-L
([`merge_check.json`](results/rtdetr-l-merge-check/merge_check.json)).

### Ten-fold cross-validation (planned)

Every result above is measured on one LUNA16 subset (88 scans, 105 nodules),
which is why the intervals are wide. The challenge itself scored all ten
subsets: each one tested once by a model trained without it. The next step
does the same with one fixed setting, YOLO26s on the 2.5D input with seed 0,
the best mean CPM in the table:

- **Folds.** Fold *k* tests subset *k*, validates on the subset before it
  (*k* − 1, and 9 for subset 0) and trains on the other eight. Subset 9 with
  validation on subset 8 is the split every run so far used, so the committed
  YOLO26s run is already fold 9. In the notebook only `TEST_SUBSET` changes;
  the validation subset follows from it and both are written to `run.json`.
- **Patients.** Two scans of one patient look alike and often show the same
  nodule, so a patient in both training and testing would inflate the score.
  Of LIDC-IDRI's 1,010 patients, 8 have two CT scans, and LUNA16 keeps both
  for only one, LIDC-IDRI-0332. The dataset builder keeps each patient in one
  split: if those two scans fall in different subsets, the one outside the
  test (or training) split is left out of that fold and listed in
  `dataset/patients.json` and `run.json`.
- **Cost.** The subset 9 run trained for 1.9 hours and evaluated in 7 minutes,
  so each fold needs roughly 2.5 to 3 GPU hours on Kaggle with preparation
  included, about 25 hours for the nine remaining folds. That fits in Kaggle's
  free weekly GPU quota over one to two weeks, with no paid compute.
- **Scoring.** [`lungnodule.crossval`](src/lungnodule/crossval.py) checks that
  the folds share model, input and seed and test disjoint scans, then scores
  all candidates together as one submission over the 888 scans, as the
  challenge did, with a bootstrap interval over scans. Each fold's own CPM is
  reported too: ten separately trained models need not put their
  probabilities on the same scale, and a pooled CPM well below the folds'
  mean would show it. On the subset 9 run alone it reproduces CPM 0.872 and
  its interval exactly.
- **Selection.** YOLO26s was chosen by its result on subset 9, so the CPM over
  the other nine folds, which played no part in that choice, is reported
  beside the ten-fold one.

Each fold's downloaded zip goes into `results/` with `import-run`, which
names the folder after the fold and copies the reports but never the weights:

```bash
# creates results/luna16-subset0-yolo26s-stack
lungnodule import-run lung_nodule_results_yolo26s_stack_seed0_test0.zip
lungnodule crossval --annotations path/to/annotations.csv \
  --excluded path/to/annotations_excluded.csv \
  --fold results/luna16-subset*-yolo26s-stack --out results/crossval-yolo26s-stack.json
```

## What is implemented

- **`lungnodule.froc`**: scan-level FROC curve and CPM (mean sensitivity at
  1/8 to 8 false positives per scan) using the LUNA16 hit criterion, with
  support for excluded findings.
- **`lungnodule.annotations`**: readers for LUNA16 annotation and candidate CSV
  files.
- **`lungnodule.geometry`**: conversion between world coordinates (mm) and
  voxel indices, including scans with flipped axes.
- **`lungnodule.preprocess`**: reads `.mhd` scans, applies a lung window and
  exports 2D slices with YOLO labels, as gray images or as 2.5D stacks of
  neighbouring slices. Each box is sized to the nodule's
  cross-section on that slice. Background slices are sampled only from slices
  that do not touch any nodule, so a barely visible nodule is never taught as
  background.
- **`lungnodule.folds`**: splits scans by LUNA16 subset, then keeps each
  patient in one split, using the LIDC-IDRI patient of every LUNA16 scan
  shipped in [`metadata/luna16_patients.csv`](src/lungnodule/metadata/luna16_patients.csv)
  (see [Data](#data)).
- **`lungnodule.dataset`** and the **`lungnodule build-dataset`** command:
  export a ready-to-train YOLO dataset with an Ultralytics `data.yaml`. Test
  scans are only listed in `splits.csv`, because scan-level evaluation runs
  the detector on every slice of each test scan.
- **`lungnodule.inference`**: runs any 2D detector over every slice of a scan,
  with an adapter for trained Ultralytics weights (YOLO or RT-DETR) and the
  list of architectures compared.
- **`lungnodule.fasterrcnn`**: Faster R-CNN trained on the same dataset with
  nodule-sized anchors, early stopping on validation mAP50-95
  (**`lungnodule.detection_metrics`**) and a detector adapter for evaluation.
- **`lungnodule.ultralytics_training`** and **`lungnodule.sessions`**:
  training split across sessions for every model, so runs longer than
  Kaggle's 12-hour limit pause and resume; `training_state.json` tells a
  paused run from a finished one.
- **`lungnodule.runinfo`**: epochs, best epoch, training time (added up over
  sessions), model size and evaluation time of a run, saved as `run.json`.
- **`lungnodule.candidates`**: merges detections of the same nodule on
  neighbouring slices into one 3D candidate in world coordinates, so a nodule
  seen on five slices is not counted as four false positives.
- **`lungnodule.breakdown`** and the **`lungnodule score`** and
  **`lungnodule breakdown`** commands: score any candidates file and report
  detected nodules by size at chosen false-positive rates.
- **`lungnodule.explain.compare_energy_auc`** and the
  **`lungnodule compare-explanations`** command: Eigen-CAM energy AUC with a
  bootstrap interval over scans, and a paired comparison of two maps.
- **`lungnodule.froc.compare_cpm`** and the **`lungnodule compare`** command:
  a paired bootstrap of the CPM difference between two models evaluated on the
  same scans.
- **`lungnodule.evaluation`** and the **`lungnodule evaluate`** command:
  scan-level FROC/CPM on whole test scans, writing `candidates.csv` in the
  LUNA16 submission format, `test_scans.txt` and `froc.json`, including a
  bootstrap confidence interval for the CPM.
- **`lungnodule.crossval`** and the **`lungnodule crossval`** command: pools
  several folds' candidates into one cross-validated FROC/CPM, after checking
  that the folds share their settings and test disjoint scans, with each
  fold's own CPM.
- **`lungnodule.results_import`** and the **`lungnodule import-run`** command:
  copy a Kaggle results zip into `results/` under the fold's name, without the
  weights.
- **`lungnodule.explain`**, **`lungnodule.explanations`** and the
  **`lungnodule explain`** command: Eigen-CAM maps for a trained detector and
  the box energy of the top candidates, compared between nodules and false
  positives.

### Matching the official LUNA16 evaluation

The metric is validated against the challenge's own evaluation code,
`noduleCADEvaluationLUNA16.py`, in three ways:

1. **Rules checked line by line:** a candidate hits a nodule only when it is
   strictly within the nodule's radius, findings without a recorded size count
   as 10 mm wide, a nodule found by several candidates counts once, candidates
   on excluded findings are ignored, and sensitivities are interpolated along
   the curve.
2. **Same numbers on the official example.** The evaluation package ships a
   sample submission and the FROC curve the official script produced for it.
   [`scripts/validate_official.py`](scripts/validate_official.py) evaluates the
   same 551,065 candidates over 888 scans:

   | FP/scan | 0.125 | 0.25 | 0.5 | 1 | 2 | 4 | 8 |
   | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | Official curve | 0.000000 | 0.000843 | 0.000843 | 0.001686 | 0.004216 | 0.007589 | 0.016020 |
   | This code | 0.000000 | 0.000843 | 0.000843 | 0.001686 | 0.004216 | 0.007589 | 0.016020 |

   The largest difference is 4e-10, and the found nodules (1,120) and
   duplicate detections (231) match the official report exactly. The sample
   is a deliberately weak submission, so its CPM is near zero.
3. **Same results as a port of the official algorithm** on 20 random cases
   with tied probabilities, excluded findings and negative diameters
   ([`tests/test_froc_official.py`](tests/test_froc_official.py)).

One documented discrepancy: the official example report ignores 1,294
candidates on excluded findings, while the script shipped next to it, and this
code, ignore 6,555. The difference is fully explained by the 10 mm rule for
findings without a size: with negative diameters taken literally, this code
reproduces the report's counts exactly (1,294 ignored, 548,420 false
positives), so the report was produced by an earlier version of the script.
The official script is Python 2 and does not run as is on Python 3.

### Train and evaluate on Kaggle

[`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) runs the whole
pipeline on a free Kaggle GPU with the `vafaeii/luna16` dataset attached: build
the dataset, train a detector and evaluate per scan. It starts in `QUICK_RUN`
mode, a short smoke test, before a full run. `MODEL` chooses the architecture
(`yolov5su`, `yolo26s`, `rtdetr-l` or `fasterrcnn`), `INPUT_MODE` the gray or
the 2.5D input, `PATIENCE` sets early stopping, `SEED` repeats a run with
another training seed, and `EIGENCAM_WINDOW` sets the local Eigen-CAM window.
Results are zipped as
`lung_nodule_results_<model>_<input>_seed<seed>_test<subset>.zip`;
`lungnodule import-run <zip>` copies a finished run's reports into `results/`
without `weights/best.pt`. `TEST_SUBSET` chooses the fold (see the
[cross-validation plan](#ten-fold-cross-validation-planned)).

Kaggle stops a version after 12 hours and keeps none of its output, which
ended the first attempt at Faster R-CNN's second seed: that run kept improving
for longer than seed 0 and needed more epochs than fit. Faster R-CNN training
therefore pauses after `MAX_TRAIN_HOURS` (9 by default), saving the model,
optimizer, learning-rate schedule and random generators, and the version
finishes with the paused run in its output. Adding that version as Input with
`RESUME = True` continues at the next epoch. Shortening training instead would
change the cosine schedule, and with it the comparison with seed 0; on the CPU,
a paused and resumed run ends with exactly the weights of an uninterrupted one
(`tests/test_fasterrcnn.py`).

Faster R-CNN's second seed was trained this way: epochs 1 to 40 in one
version, paused at `MAX_TRAIN_HOURS` (8.8 hours of training), and epochs 41
to 50 in a second version that resumed from it. The run record adds the
training time of both sessions, and the per-epoch time shows the switch
(about 790 s before, 684 s after; Kaggle does not record which GPU each
session got)
([`summary.json`](results/luna16-subset9-fasterrcnn-stack-seed1/summary.json)).
Resuming requires the package from 0.13.1 on, which loads the saved random
generator states onto the CPU.

A finished run can also be evaluated again after a change to the evaluation,
without training it again: add the finished version as Input, keep its
`MODEL`, `INPUT_MODE` and `SEED`, and set `EVALUATE_ONLY = True`. The version
writes only the scan split, copies the run's `best.pt` and training history,
and evaluates the test scans; `run.json` records `"evaluate_only": true`. If
the version is no longer available, the results zip downloaded from it, which
holds `weights/best.pt`, can be uploaded as a private dataset and added
instead (`lungnodule.sessions.copy_finished_run` accepts both layouts).

The Ultralytics models pause the same way from 0.14.0 on
([`lungnodule.ultralytics_training`](src/lungnodule/ultralytics_training.py)),
which matters for RT-DETR-L: it trains several times slower per epoch than
the YOLO models, so a full run may not fit in one version. After each epoch's
checkpoint is written, training pauses if the next epoch would pass
`MAX_TRAIN_HOURS`; the checkpoint is kept with its optimizer, and the next
version continues with Ultralytics' own resume, which restores the weights,
EMA, optimizer, learning-rate schedule and early-stopping counter. One
difference remains: Ultralytics does not save its random generators, so the
data order and augmentation after a resume differ from an uninterrupted
run. A resumed run is a fair continuation, not an exact replay, and each
run's summary says whether it was resumed. Ultralytics restarts its clock on
resume; `run.json` adds up the sessions. A test pauses and resumes a real
YOLO and RT-DETR training on the CPU (`tests/test_ultralytics_training.py`).

The
baseline model is Ultralytics'
YOLOv5s variant with an anchor-free head, so it differs from the thesis, which
used the original anchor-based YOLOv5s with tuned anchors.

### Score a candidates file

Any CSV in the LUNA16 submission format can be scored without images or a GPU:

```bash
lungnodule score --candidates results/luna16-subset9/candidates.csv \
  --annotations annotations.csv --excluded annotations_excluded.csv \
  --scans results/luna16-subset9/test_scans.txt      # CPM 0.7469 (95% CI 0.690-0.801)
lungnodule breakdown --candidates results/luna16-subset9/candidates.csv \
  --annotations annotations.csv --excluded annotations_excluded.csv \
  --scans results/luna16-subset9/test_scans.txt --fp-rate 0.125 1 8 --out by_size.json
lungnodule compare --baseline results/luna16-subset9/candidates.csv \
  --candidates results/luna16-subset9-stack/candidates.csv \
  --annotations annotations.csv --excluded annotations_excluded.csv \
  --scans results/luna16-subset9/test_scans.txt     # +0.114 (paired 95% CI +0.060 to +0.176)
```

`--scans` lists every evaluated scan, so scans without any candidate still
count towards false positives per scan. `compare` scores two models on the
same scans with a paired bootstrap.

### Build the training data

```bash
pip install -e ".[data]"
lungnodule build-dataset \
  --luna-root path/to/luna16 \          # folder containing subset0 ... subset9
  --annotations path/to/annotations.csv \
  --out dataset \
  --test-subset 9 --val-subset 8 \
  --patients path/to/lidc_metadata.csv  # optional: replaces the shipped patient table
```

Add `--max-scans 20` for a quick first run on a free GPU, and `--input stack`
(optionally `--stack-mm 2`) for the [2.5D input](#25d-input-experiment).

```python
from lungnodule.annotations import load_annotations, load_candidates
from lungnodule.froc import compute_froc

result = compute_froc(
    load_candidates("predictions.csv"),
    load_annotations("annotations.csv"),
    scan_ids=test_scan_ids,
)
print(f"CPM: {result.cpm:.3f}", dict(zip(result.fp_rates, result.sensitivities)))
```

```python
from lungnodule.annotations import load_annotations
from lungnodule.preprocess import export_slices, load_scan

nodules = load_annotations("annotations.csv")
scan = load_scan("subset0/<series_uid>.mhd")
export_slices(scan, nodules.get("<series_uid>", []), "<series_uid>", "dataset/train")
```

## Roadmap

- [x] Scan-level FROC/CPM evaluation
- [x] LUNA16 annotation readers and coordinate conversion
- [x] Preprocessing: read `.mhd` scans, apply a lung window and export slices with YOLO labels
- [x] Fold assignment from LUNA16 subsets, checking that no patient appears in two folds
- [x] Patient of every LUNA16 scan shipped with the package; each patient kept in one split
- [x] `build-dataset` command producing an Ultralytics-ready dataset
- [x] Training notebook for a free cloud GPU (Kaggle)
- [x] Merge 2D slice detections into 3D candidates per scan
- [x] Hit criterion checked against the official LUNA16 evaluation script
- [x] FROC validated numerically against the official example evaluation
- [x] Results: FROC curve and CPM with a confidence interval, compared with the thesis
- [x] Sensitivity by nodule size (small nodules are the main weakness)
- [x] Early stopping in the training notebook
- [ ] Augmentation study (validation loss rises after epoch ~35)
- [x] Eigen-CAM maps with a box-energy check of nodules against false positives
- [x] Eigen-CAM results from the 2.5D run (no separation in this setup)
- [x] Local Eigen-CAM on a window around each candidate (`--window`)
- [x] Local Eigen-CAM results on two runs (better on one, not on the other)
- [x] 2.5D input option: neighbouring slices as color channels
- [x] Kaggle run with the 2.5D input, compared with the single-slice run
- [x] Single-slice control run with the same early stopping (identical to the first run)
- [x] Seed setting in the notebook
- [x] Second seed for the 2.5D input (0.846)
- [x] Second seed for the single-slice input (0.751)
- [x] Architecture option in the notebook (YOLOv5su, YOLO26s, RT-DETR-L, Faster R-CNN) and `run.json`
- [x] Faster R-CNN with two seeds (0.756 and 0.758), the second trained across two Kaggle sessions
- [x] Pause and resume for the Ultralytics models (RT-DETR-L may need two Kaggle versions)
- [x] Evaluate-only mode, to re-score finished runs after the merge fix
- [x] RT-DETR-L AdamW seeds 0 and 1 with the capped merge
- [x] Re-evaluate Faster R-CNN and one YOLO run with the capped merge (all identical)
- [x] Architecture comparison on Kaggle, two seeds per model (test subset 9)
- [ ] Second stage: a 3D classifier of candidate cubes to remove false positives
- [x] Fold settings in the notebook and pooled cross-validated scoring (`lungnodule crossval`)
- [ ] All ten LUNA16 folds of YOLO26s (2.5D, seed 0), to report a cross-validated CPM

## Data

The model is trained on [LUNA16](https://luna16.grand-challenge.org/Data/),
a curated subset of LIDC-IDRI with 888 CT scans and 1,186 nodules accepted by at
least three of four radiologists. Medical images are never committed to this
repository. Download them from the official source and follow their terms of
use.

LUNA16 files carry no patient ID. The patient of each LUNA16 scan, in
[`src/lungnodule/metadata/luna16_patients.csv`](src/lungnodule/metadata/luna16_patients.csv),
comes from the public series metadata of the LIDC-IDRI collection on The
Cancer Imaging Archive (Armato et al., [doi:10.7937/K9/TCIA.2015.LO9QL9SX](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX),
CC BY 3.0): 888 scans from 887 patients.

## Development

```bash
pip install -e ".[dev]"   # includes SimpleITK and Pillow for the data tools
ruff check . && ruff format --check .
pytest --cov=lungnodule
```

## License

[AGPL-3.0](LICENSE), because the detector is built on Ultralytics YOLO, which
uses this license.
