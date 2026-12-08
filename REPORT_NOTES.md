# REPORT_NOTES: material for the AIN 320 technical report

Material only, not the report. Every number was read from a project file or computed from one,
and the source is given in *(italics)*. Anything that could not be verified is marked **TODO**.

Snapshot: 6 Dec 2026. These are the **final** trained runs: `runs/yolo11n_640` and `runs/yolo11n_960`.
yolo11s was planned, but there was no time to train it before the deadline, so it is listed as future work.
The comparative study is therefore **input size (640 vs 960) with the same model**.

Abbreviations: P = precision, R = recall, mAP50 = mean average precision at IoU 0.5,
mAP50-95 = mAP averaged over IoU 0.50 to 0.95 (the main COCO metric).

---

## 1. Project summary

**Problem and objectives.** See `CLAUDE.md` (you wrote this part already). The three objectives are:
vehicle localization, helmet classification and capacity monitoring (rider count).

### Key results for the abstract
- **Our own Cambodian dataset, made leak-free.**
  - Contents: 803 original photos and video frames from Phnom Penh streets, giving 1,837 images (960×960) with 15,725 labelled boxes in 4 classes.
  - The original Roboflow split leaked **10 of the 14 source videos** into val/test.
  - We re-split by source video or photo, which gave **0 leaked sources**.
  - *(computed from both dataset folders, see §2; `outputs/dataset_check/report.txt`)*
- **Best detector: yolo11n at 960 px.** Results on the held-out test split:
  - mAP50 **0.417** and mAP50-95 **0.228**;
  - motorcycle mAP50 **0.835**;
  - no_helmet recall **0.418** at precision 0.414.
  - Validation mAP50 is 0.524.
  - *(`outputs/eval/yolo11n_960_test/metrics.json`, `runs/yolo11n_960/results.csv`)*
- **Input size matters for small riders.** Moving from 640 to 960 px:
  - raised test mAP50 from 0.381 to 0.417 and no_helmet recall from 0.386 to 0.418;
  - cost 8.1 vs 7.2 ms of inference per image.
  - Reason: the share of boxes smaller than 32×32 px falls from 26.7% to 14.6%.
  - *(`outputs/eval/compare_test.csv`, §2 box sizes)*
- **Real time end to end.** Detection, ByteTrack tracking and the violation logic run at **about 50 FPS (960 px) and about 58 FPS (640 px)** on a laptop RTX 4060.
  - Measured: 49.5–51.3 FPS and 57.7–58.7 FPS over two runs.
  - On the demo video the system flagged 7 no-helmet motorcycles out of 18 tracked IDs (960 model).
  - *(measured with `scripts/track_violations.py`, §4.6)*

---

## 2. Dataset

### 2.1 Collection and export
- **Source.** Our own photos and phone videos of Phnom Penh traffic.
  - File names are iPhone-style: `IMG_xxxx_HEIC` for photos, `IMG_xxxx_mp4-NNNN` for video frames.
  - Videos were filmed in a **mix of ways**: handheld from the roadside, and from inside a vehicle (car or tuk-tuk). *(confirmed by you)*
  - The night test video IMG_2030 shows window reflections, so it was filmed from inside a vehicle *(visual check)*.
  - **TODO:** who collected the data, when (dates), which streets or areas, what phone, and how many people labelled it.
- **Labelling platform.** Roboflow project `helmet-detection-zwerd`, version 1, licence CC BY 4.0, exported on 5 Dec 2026 in YOLOv11 format.
  - *(`…yolov11/README.dataset.txt`, `README.roboflow.txt`, `data.roboflow.yaml`)*
- **Pre-processing (Roboflow).** Auto-orientation (EXIF stripped), then **resize to 960×960 by stretching**.
  - The originals are not square, so objects are distorted in aspect ratio.
  - *(`README.roboflow.txt`)*
  - All 1,837 images are 960×960 *(computed)*.
- **Augmentation (Roboflow).** 3 versions of each training source image:
  - 50% horizontal flip;
  - rotation between −10° and +10°;
  - brightness ±25%;
  - exposure ±15%;
  - Gaussian blur 0 to 1.5 px;
  - salt-and-pepper noise on 1.8% of pixels.
  - *(`README.roboflow.txt`)*
- **Video frames.** 14 source videos in total. Frames were extracted to images (e.g. `IMG_1854_mp4-0009_jpg`).
  - *(computed from file names, `src/groups.py`)*
  - **TODO:** frame sampling rate used when extracting frames in Roboflow.

### 2.2 Classes
*(`data.yaml` of the dataset, `config.yaml → classes`, `CLAUDE.md`)*

| ID | Name in labels | Shown as | Meaning |
|---|---|---|---|
| 0 | `motocycle` (sic) | motorcycle | the vehicle |
| 1 | `passenger` | passenger | person sitting **behind** the driver; helmet status not labelled |
| 2 | `with_helmet` | helmet | the driver (sometimes also a passenger) wearing a helmet |
| 3 | `without_helmet` | no_helmet | the driver (sometimes also a passenger) without a helmet |

**Labelling convention:**
- Rider boxes cover the **whole body**, not only the head. The median rider box is 2.3–2.6× taller than wide.
  - Share of boxes with height/width > 1.5: helmet 86%, no_helmet 93%, passenger 98%.
  - Median height at 960 px: helmet 143, no_helmet 218, passenger 170, motorcycle 141.
  - *(computed from labels)*
- **27.6% of passenger boxes** (635 of 2,301) also have a helmet or no_helmet box on the same person (IoU > 0.5).
  - By split: train 591/2154, val 27/93, test 17/54.
  - *(computed)*
  - So one person can carry two labels. This matters for the results (§4.3).

### 2.3 Split sizes (leak-free dataset actually used for training)
*(`…_grouped/` folder, `split_assignment.csv`, computed)*

| Split | Images | Original photos/frames | Source groups | Images from video frames | Videos | Empty images |
|---|---|---|---|---|---|---|
| train | 1,677 | 643 | 344 | 813 | 12 | 35 |
| val | 80 | 80 | 20 | 61 | IMG_1854 only | 0 |
| test | 80 | 80 | 26 | 55 | IMG_2030 only | 0 |
| **total** | **1,837** | **803** | **389 (+1 merged)** | 929 | 14 | 35 |

Notes on the split:
- **Train** keeps all Roboflow copies: 517 originals have 3 copies and 126 have 1.
- **Val and test** keep **one image per original**.
  - 126 of these 160 images are a Roboflow-augmented copy (rotated or noisy), because no clean original existed.
  - *(`split_assignment.csv`: old_split = train for 66 val and 60 test images)*

### 2.4 Boxes per class (class imbalance)
*(computed from label files; Figure `report_figures/fig01_class_distribution.png`)*

| Split | motorcycle | passenger | helmet | no_helmet | Total | Boxes/image (mean / median / max) |
|---|---|---|---|---|---|---|
| train | 6,152 | 2,154 | 4,157 | 1,450 | 13,913 | 8.3 / 7 / 56 |
| val | 467 | 93 | 431 | 89 | 1,080 | 13.5 / 14 / 24 |
| test | 486 | 54 | 109 | 83 | 732 | 9.2 / 9 / 27 |
| **all** | **7,105** | **2,301** | **4,697** | **1,622** | **15,725** | |

- **Imbalance in train:**
  - Shares: motorcycle 44.2%, helmet 29.9%, passenger 15.5%, **no_helmet 10.4%**.
  - Helmet outnumbers no_helmet **2.9 : 1**.
- **Val and test differ strongly.**
  - Helmet : no_helmet is 4.8 : 1 in val but 1.3 : 1 in test.
  - Test has relatively few helmet boxes (109).
- **Day and night also differ.** Share of dark images (heuristic: mean grey value < 70) is train 20%, val 8%, test 28%.
  - Val is dominated by a **daytime** video (IMG_1854, 61 of 80 images).
  - Test is dominated by a **night** video filmed through a car window (IMG_2030, 55 of 80).
  - *(computed; checked visually on `report_figures/fig03_labelled_samples.png`)*
  - This explains most of the val→test drop (§4).

### 2.5 Box sizes (small objects)
COCO size classes: small < 32² px, medium < 96² px, large ≥ 96² px.
*(computed; Figure `fig02_small_objects.png`)*

| Image size seen by the model | Small | Medium | Large |
|---|---|---|---|
| 960 px (native, imgsz=960) | 2,301 (14.6%) | 5,149 (32.7%) | 8,275 (52.6%) |
| 640 px (imgsz=640) | 4,204 (26.7%) | 5,312 (33.8%) | 6,209 (39.5%) |

Small share by class at 640 → 960 px: motorcycle 28% → 14%, passenger 29% → 16%, helmet 26% → 16%,
no_helmet 19% → 9%.

### 2.6 Data leakage check and re-split
- **Original Roboflow export.**
  - 2,089 images (train 1,929 / val 79 / test 81), from 803 originals and 390 sources.
  - **10 of the 14 videos had frames in more than one split.** Eight were in all three splits: IMG_1853, 1854, 1856, 1857, 2030, 2031, 2032, 2313 and 2314; IMG_1878 was in train and test.
  - Consecutive frames are near-identical, so val/test scores were inflated.
  - *(computed from `…yolov11/` folder names with `src/groups.py`)*
- **Grouping** *(`src/groups.py`, `scripts/resplit_dataset.py`)*:
  - Each image's group is its source video (regex on `_mp4-NNNN`) or its original photo (the Roboflow `.rf.<hash>` suffix is removed).
  - Groups whose images look near-identical are merged with UnionFind.
    - Similarity uses a 64-bit difference hash (dHash) with Hamming distance ≤ 5, also compared against the mirrored image because of Roboflow flips.
    - One merge happened: 390 sources became 389 groups.
- **Split rule.** Greedy, biggest groups first. Each group goes to the split with the largest relative deficit that still has room (target 80/10/10% of originals, seed 0).
  - Val/test keep one image per original, preferring un-augmented ones.
  - Everything is copied to a new folder; the original export is untouched.
- **Result.** Two checks:
  - 0 sources appear in more than one split;
  - 0 cross-split image pairs of different sources are near-identical (dHash ≤ 5).
  - *(`outputs/dataset_check/report.txt`)*
- **Cost of the honest split.** Val and test each depend on essentially one video plus about 20 photos, so the scores have high variance. Mention this as a limitation.

### 2.7 Suggested dataset table and figures
- **Table:** combine §2.3 and §2.4.
- **Figures:**
  - `report_figures/fig01_class_distribution.png`: boxes per class per split.
  - `fig02_small_objects.png`: share of small boxes at 640 vs 960 px.
  - `fig03_labelled_samples.png`: labelled samples (day val video, night test video, two train photos).
  - `fig11_label_statistics.jpg`: Ultralytics label statistics.
- All captions are in `report_figures/CAPTIONS.md`.

---

## 3. Methodology

### 3.1 Why YOLO11
- **One-stage detector.** It predicts boxes and classes in one forward pass, which makes it real-time capable; this matters for video.
- **COCO-pretrained weights** include the classes *person* and *motorcycle*, so transfer learning works well with only 643 training originals.
- **Size used:** `yolo11n` (nano), the smallest and fastest model.
  - `yolo11s` (small) was planned but not trained because of the deadline; it belongs in future work.
  - Measured for yolo11n with 4 classes: **2.61 M parameters**, 6.6 GFLOPs at 640 px and 15.0 GFLOPs at 960 px, best.pt = 5.5 MB.
  - *(computed with `ultralytics.utils.torch_utils.get_num_params/get_flops` on `runs/*/weights/best.pt`)*
  - Training log: "YOLO11n summary: 181 layers, 2,590,620 parameters, 6.5 GFLOPs".
  - *(`outputs/train_yolo11n_640.log`, an earlier run with identical settings)*
- **Library:** Ultralytics 8.4.228, PyTorch 2.14.1+cu126, Python 3.13.15. *(training log)*

### 3.2 Architecture in plain language
The layer table is printed in `outputs/train_yolo11n_640.log`; layer indices are given in brackets.

- **Backbone** (turns the image into feature maps at decreasing resolution):
  - stride-2 `Conv` layers (0, 1, 3, 5, 7) halve the resolution each time;
  - **C3k2** blocks (2, 4, 6, 8) are CSP-style blocks with two small bottleneck convolutions. They split the channels, process one part and concatenate, which gives cheap, rich features;
  - **SPPF** (9) is spatial pyramid pooling (fast): repeated 5×5 max-pooling that mixes context at several scales;
  - **C2PSA** (10) is a C2f-style block with **position-sensitive (self-)attention**. It lets features attend to other image regions, which helps in cluttered scenes.
- **Neck** (FPN + PAN style):
  - Top-down path: `Upsample` ×2 → `Concat` with the backbone feature of the same scale → C3k2 (layers 11–16).
  - Bottom-up path: stride-2 `Conv` → `Concat` → C3k2 (layers 17–22).
- **Head:** three **Detect** heads at strides 8, 16 and 32 (P3/P4/P5).
  - They suit small, medium and large objects respectively.
  - The heads are **anchor-free** and decoupled (separate box and class branches).
  - Box regression uses Distribution Focal Loss (DFL) plus CIoU. In the training hyper-parameters the loss weights are `box: 7.5`, `cls: 0.5`, `dfl: 1.5` *(`runs/*/args.yaml`)*.
  - The 80 COCO classes are replaced by 4: "Overriding model.yaml nc=80 with nc=4" *(log)*.

### 3.3 Full pipeline (steps for a diagram)
Draw it left to right:

1. **Data:** phone photos and videos → Roboflow (label, augment ×3, resize 960) → YOLO export.
2. **Leakage control:** group by source video/photo plus dHash → group-wise re-split 80/10/10 (`scripts/resplit_dataset.py`) → dataset check (`scripts/check_dataset.py`).
3. **Training:** YOLO11 COCO weights → fine-tune on 4 classes (`scripts/train.py` or `notebooks/local_train.ipynb`) → best.pt.
4. **Evaluation:** test split → mAP, per-class P/R, confusion matrix, PR curves (`scripts/evaluate.py`).
5. **Video inference** (`scripts/track_violations.py`), per frame:
   1. YOLO11 detects motorcycles and riders;
   2. **ByteTrack** gives each motorcycle a track ID;
   3. duplicate helmet/no_helmet boxes on one person are merged;
   4. rider boxes are **assigned** to motorcycles;
   5. each **per-ID memory** records the rider count and no-helmet frames;
   6. **flag once** when a rule fires;
   7. outputs: annotated video, violations CSV and FPS.

The notebook header also has this as ASCII art *(`notebooks/local_train.ipynb`, cell 0)*.

### 3.4 Training setup
*(`runs/yolo11n_640/args.yaml`, `runs/yolo11n_960/args.yaml`, `runs/*/results.csv`, log)*

| Setting | yolo11n_640 | yolo11n_960 |
|---|---|---|
| Initial weights | `yolo11n.pt` (COCO) | same |
| imgsz | 640 | 960 |
| Max epochs / **epochs actually run** | 100 / **61** | 100 / **60** |
| Best epoch (saved as best.pt) | 41 | 40 |
| Early stopping | patience 20 (stopped 20 epochs after best) | same |
| Batch | 16 (105 iterations per epoch) | 16 |
| Optimizer | `optimizer=auto` → **AdamW, lr 0.00125, momentum 0.9** | same |
| LR schedule | linear decay to lrf = 0.01 × lr0; warm-up 3 epochs (warm-up bias lr 0.1, momentum 0.8) | same |
| Weight decay | 0.0005 | same |
| Mixed precision | AMP on | same |
| Seed / deterministic | 0 / true | same |
| Training time | **12.2 min** (734.7 s) | **23.1 min** |
| Hardware | NVIDIA RTX 4060 Laptop GPU 8 GB; CPU Intel Core i7-14700HX | same |

How these were established:
- **Optimizer.** The log says *"optimizer=auto found, ignoring lr0=0.01 … AdamW(lr=0.00125, momentum=0.9)"*.
  - That log comes from an earlier run with the same settings.
  - The `lr/pg0` column of the current runs' `results.csv` matches it: epoch 59 has 0.000532 = 0.00125 × (0.42 × 0.99 + 0.01).
- **Mosaic for the whole run.** `close_mosaic: 10` would switch mosaic off for the last 10 of 100 epochs, but early stopping ended both runs at about 60 epochs, so it never triggered.
- **GPU memory.** 640 px used 2.93 GB *(earlier-run log)*. During 960 px training, `nvidia-smi` showed 5.3 GB used on the GPU in total.

**YOLO's own augmentation** (preset `default` = Ultralytics defaults, on top of Roboflow's) *(`args.yaml`, `scripts/train.py → AUGMENT_PRESETS`)*:
- mosaic 1.0;
- HSV: h 0.015, s 0.7, v 0.4;
- translate 0.1 and scale 0.5;
- horizontal flip 0.5;
- off: rotation (degrees 0), shear, perspective, vertical flip, mixup, copy-paste.
- (`erasing 0.4` and `auto_augment randaugment` appear in `args.yaml` but apply only to classification training in Ultralytics. **TODO:** verify in the Ultralytics docs before claiming this.)

Two more presets exist, `light` and `none`, but neither has been trained yet. Train one of them if you want an augmentation ablation.

### 3.5 Tracking: ByteTrack
*(`config.yaml → track.tracker`, `.venv/Lib/site-packages/ultralytics/cfg/trackers/bytetrack.yaml`)*

- Called as `model.track(frame, persist=True, tracker="bytetrack.yaml")` *(`scripts/track_violations.py`, `Detector._track`)*.
- **Settings:**
  - track_high_thresh 0.25;
  - track_low_thresh 0.1;
  - new_track_thresh 0.25;
  - track_buffer 30 frames, so a lost track is kept for 1 s at 30 fps;
  - match_thresh 0.8;
  - fuse_score true.
- **Idea, in two matching stages:**
  1. High-confidence detections are matched to existing tracks by IoU with Kalman-filter predicted boxes.
  2. Leftover **low-confidence** detections are then matched to the remaining tracks, so partly occluded bikes keep their ID instead of being dropped.
- **Detector thresholds in tracking mode:** conf 0.25, NMS IoU 0.5.
  - imgsz = the model's training size; it is read from the run's `args.yaml`.
  - *(`config.yaml → track`)*

### 3.6 Violation logic
All of it lives in `src/violation_logic.py` as pure functions, tested with synthetic boxes in
`tests/test_violation_logic.py` (26 tests, all passing). Thresholds come from `config.yaml → track`.

0. **Merging duplicate boxes of one person** (`merge_duplicate_riders`).
   - YOLO's NMS works **per class**, so an unsure model can put both a with_helmet and a without_helmet box on the same rider (seen in `fig10b`).
   - If two helmet-status boxes overlap with **IoU ≥ `duplicate_iou` = 0.7**, only the more confident one is kept.
   - Passenger boxes are never merged, because by our labelling convention one person may have a passenger box and a helmet box.
   - Without this step, `count_riders` counts the person twice.
1. **Assigning riders to motorcycles** (`assign_riders`). A helmet, no_helmet or passenger box belongs to a bike if all three hold:
   - (a) its **centre** lies inside the bike box extended **upward by `head_reach` = 0.6 × bike height** and **sideways by `side_margin` = 0.15 × bike width** on each side;
   - (b) its height ≥ **`min_height_ratio` = 0.3 × bike height**. This rejects small riders of bikes further back that only appear to sit on a close bike;
   - (c) **`must_touch` = true**: the box overlaps the bike box. This rejects pedestrians standing behind the bike.
   - If several bikes qualify, the one whose centre is **horizontally closest** (relative to bike width) wins.
   - Boxes that fit no bike are ignored as pedestrians.
   - **How the values were chosen.** A sweep on ground-truth val+test labels *(`outputs/dataset_check/report.txt`)*:
     - with the config values, **695 of 859 rider boxes (80.9%) are assigned**, and only 7 labelled bikes get 4+ riders;
     - with head_reach 0.6 and no height check, 83.1% are assigned but 9 bikes get 4+ riders;
     - riders per labelled motorcycle: 0: 506 (mostly parked bikes), 1: 272, 2: 135, 3: 33, 4+: 7.
2. **Rider count per frame** (`count_riders`): **riders = max(passengers + 1, helmet boxes)**, or 0 if no person box is assigned.
   - The +1 is the driver, because passenger boxes never include the driver.
   - Taking the maximum rather than the sum counts a passenger with both a passenger box and a helmet box only once.
3. **Robust count over frames** (`robust_rider_count`): the **75th percentile** (nearest rank) of the per-frame counts of a track ID.
   - Occlusion can only make a single frame's count too low, so a high percentile is used. It still ignores rare one-frame spikes.
4. **Flagging** (`ViolationMonitor.update`):
   - Only after the ID has been seen in **`min_frames` = 15** frames.
   - Then flag **once** if no_helmet appeared on the bike in **≥ `nohelmet_hits` = 5** frames, or if the robust rider estimate is **> `max_riders` = 2** (driver + one passenger).
   - Reason values: `no_helmet`, `too_many_riders`, or both joined with `+`.
5. **Outputs:**
   - an annotated video, with flagged IDs in red plus the reason;
   - a CSV with the columns `motorcycle_id, reason, time, time_s, first_flagged_frame, riders_at_flag, estimated_riders, no_helmet_frames, frames_seen`.
6. **Other modes:**
   - `coco_moto`: COCO yolo11n for motorcycles, our model for riders;
   - `coco_only`: pipeline test only, no helmet information.

---

## 4. Experiments and results

**Which numbers to report.**
- Use the **test split** for final numbers and validation only for model selection.
- Per-class P/R are taken at the confidence that maximises F1, which is Ultralytics' convention.
- mAP is computed at conf 0.001 and NMS IoU 0.7 *(`config.yaml → evaluate`)*.

### 4.1 Results table (all trained runs)
*(test: `outputs/eval/<run>_test/metrics.json`, `outputs/eval/compare_test.csv`;
val: best epoch row of `runs/<run>/results.csv`)*

| Run | Val mAP50 | Val mAP50-95 | **Test mAP50** | **Test mAP50-95** | Test P | Test R | **no_helmet R (test)** | no_helmet P (test) | Params | GFLOPs | Train time | Inference (GPU, ms/img) | Pipeline FPS (GPU) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo11n_640 | 0.486 | 0.252 | 0.381 | 0.220 | 0.432 | 0.451 | 0.386 | 0.380 | 2.61 M | 6.6 | 12.2 min | 3.0–7.2 | 57.7–58.7 |
| yolo11n_960 | **0.524** | **0.267** | **0.417** | **0.228** | **0.492** | **0.477** | **0.418** | **0.414** | 2.61 M | 15.0 | 23.1 min | 8.1 | 49.5–51.3 |

Notes on the measurements:
- **"Inference ms/img"** is Ultralytics `speed['inference']` during test evaluation on the GPU.
  - It is noisy on only 80 images: two evaluations of the same 640 model gave 7.2 and 3.0 ms, and the training-time validation reported 1.6 ms.
  - "Pipeline FPS" is the more meaningful figure: the full loop of detection, ByteTrack, logic, drawing and video writing on the 270-frame demo video.
  - *(re-measured with `scripts/track_violations.py`)*
- **CPU reference.** The test-split evaluation ran at about 79 ms per image at 960 px on the i7-14700HX.
  - The tracking pipeline on CPU ran at 5.1 FPS on a 20-frame check (960 px).
- **Reproducibility.** A CPU re-run reproduces mAP to ±0.001.
  - Per-class P/R at max-F1 can move by about ±0.03, because the max-F1 point shifts.
  - Example: no_helmet R on test is 0.418 on the GPU vs 0.393 on the CPU.
  - Quote the GPU `metrics.json` values and mention the ±0.03.

### 4.2 Per-class results
*(test: `metrics.json`; val: CPU re-evaluation of best.pt, computed)*

**Test split** (P / R / mAP50 / mAP50-95):

| Class | yolo11n_640 | yolo11n_960 |
|---|---|---|
| motorcycle | 0.757 / 0.811 / 0.823 / 0.482 | 0.737 / 0.829 / **0.835** / 0.463 |
| passenger | 0.282 / 0.259 / 0.173 / 0.081 | 0.409 / 0.278 / 0.237 / 0.106 |
| helmet | 0.311 / 0.349 / 0.242 / 0.156 | 0.410 / 0.385 / 0.280 / 0.164 |
| no_helmet | 0.380 / 0.386 / 0.287 / 0.162 | 0.414 / 0.418 / 0.316 / 0.180 |

**Validation split** (P / R / mAP50 / mAP50-95):

| Class | yolo11n_640 | yolo11n_960 |
|---|---|---|
| motorcycle | 0.691 / 0.734 / 0.765 / 0.423 | 0.713 / 0.782 / 0.796 / 0.439 |
| passenger | 0.712 / 0.080 / 0.183 / 0.083 | 0.748 / 0.096 / 0.244 / 0.099 |
| helmet | 0.618 / 0.629 / 0.637 / 0.308 | 0.598 / 0.675 / 0.672 / 0.333 |
| no_helmet | 0.722 / 0.233 / 0.356 / 0.197 | 0.522 / 0.326 / 0.388 / 0.195 |

Figure: `report_figures/fig06_test_per_class.png`.

### 4.3 Comparative study: input size (640 vs 960 px), same yolo11n model
- **960 px beats 640 px on every rider class:**
  - test mAP50 +0.036 (0.381 → 0.417);
  - passenger mAP50 +0.064;
  - helmet mAP50 +0.038;
  - no_helmet mAP50 +0.029 and no_helmet recall +0.032.
  - Validation agrees: mAP50 0.486 → 0.524.
- **Motorcycles barely change** (mAP50 +0.012, mAP50-95 even −0.019). Motorcycles are large; riders are thin, body-sized boxes and more often small (§2.5).
- **Cost of 960:**
  - about 2.3× FLOPs (6.6 → 15.0);
  - about 1.9× training time;
  - about 13% lower pipeline FPS (about 58 → about 50), still well above real time.
- **Uncertainty.**
  - The test split has only 83 no_helmet boxes, so +0.032 recall is about **3 more riders found**.
  - The direction is consistent on val and test, but the size of the gain is not statistically established.
- **Final model: yolo11n_960.** It has the highest no_helmet recall (the priority metric) and runs in real time.
- **Model size (yolo11n vs yolo11s) was not compared** because of time. State this honestly as a limitation and as future work. Do not guess yolo11s numbers.

### 4.4 Confusion matrix
- **Important pitfall.** The confusion-matrix PNGs that Ultralytics saved with mAP evaluation (`outputs/eval/*/confusion_matrix*.png`) were computed at **conf 0.001**.
  - Their "background" (false-alarm) column therefore holds thousands of near-zero-confidence boxes.
  - Example: 3,419 false motorcycles for yolo11n_960 on test *(computed)*.
  - **Do not use those for the report.**
- I recomputed the matrices at the **demo threshold conf 0.25**.
  - *(figures `fig07_confusion_yolo11n_960_test_conf025.png` and the `_640_` version)*
  - `scripts/evaluate.py` now does this automatically. It saves `confusion_matrix_conf25.png` and `confusion_matrix_normalized_conf25.png` and stores the counts in `metrics.json → confusion_matrix` *(`outputs/eval/<run>_test/`)*.
  - The counts below match `metrics.json` exactly.

**yolo11n_960, test, conf 0.25.** Rows are the true class; % is of that true class.

| True \ predicted | motorcycle | passenger | helmet | no_helmet | missed |
|---|---|---|---|---|---|
| motorcycle (486) | **396 (81%)** | 1 | 5 | 2 | 82 (17%) |
| passenger (54) | 0 | **10 (19%)** | 6 (11%) | 7 (13%) | 31 (57%) |
| helmet (109) | 0 | 5 (5%) | **41 (38%)** | 8 (7%) | 55 (50%) |
| no_helmet (83) | 3 (4%) | 2 (2%) | 5 (6%) | **24 (29%)** | 49 (59%) |
| false alarms (no object) | 131 | 12 | 39 | 27 | |

What it shows:
- **The main error is missed detections, not helmet ↔ no_helmet confusion.**
  - 59% of no_helmet riders are not detected at conf 0.25.
  - Only 6% are called helmet, which would be a missed violation that looks like compliance.
  - Implication: lowering the confidence threshold for no_helmet in the demo would raise recall. It is a cheap, testable change (§5.3).
- **Passenger is the weakest class.** On validation, 17 of 93 passengers are predicted as helmet and 64 are missed *(960 val matrix)*.
  - This follows from the labelling convention: the same person can have a passenger box and a helmet box (27.6% of passengers), so the classes overlap by design.
- **131 false motorcycle detections on test.**
  - **TODO:** look at test images to check whether many are real but unlabelled (e.g. parked, partly hidden) motorcycles. In that case it is a label-completeness issue, not model error.

| yolo11n_640 test, conf 0.25 | Correct | Missed |
|---|---|---|
| no_helmet | 19/83 | 50 |
| helmet | 35/109 | 58 |
| passenger | 4/54 | 33 |
| motorcycle | 371/486 | 108 |

All of these improve at 960.

### 4.5 Training curves
*(`runs/*/results.csv`; figures `fig04_val_map_curves.png`, `fig05_loss_curves_yolo11n_960.png`, also `runs/*/results.png`)*
- **Convergence.**
  - Validation mAP50-95 rises quickly for about 20 epochs, from 0.12 to about 0.22, then slowly to its best at epoch 40/41.
  - It then plateaus at about 0.23–0.26 until early stopping at epoch 60/61.
  - The 960 curve sits above 640 from about epoch 20 on.
- **Over-fitting.**
  - Training losses keep falling to the end (960 box loss 1.65 → 0.98).
  - Validation box and DFL losses flatten after about epoch 30 (about 1.55 and 1.53), and validation class loss flattens around 1.2–1.3.
  - The widening train/val gap is mild over-fitting. Early stopping caught it, which is why best.pt comes from epoch 40/41, not the last epoch.
  - Validation losses do not rise sharply, so more data (rather than more regularisation) is the main lever.
- Validation mAP fluctuates by about ±0.02 between epochs because there are only 80 validation images.

### 4.6 Tracking and violation results on the demo video
- **Video:** `Helmet Detection/data/demo/demo_from_images.mp4`, 640×640, 15 fps, 270 frames = 18 s.
  - It is a **slideshow of 6 still photos** with a slow zoom, made by an older prototype (`Helmet Detection/scripts/make_demo_video.py`).
  - The photos come from a **different public dataset** (`BikesHelmets…` images of the earlier merged dataset), not from Phnom Penh and not from our training data.
  - So it tests generalisation qualitatively, but it is not real traffic and **has no ground truth**.
- **Results, final pipeline with duplicate merging** *(measured with `scripts/track_violations.py`, default config)*:

| Model | Unique motorcycle IDs | Violating motorcycles | Reasons | Pipeline FPS (RTX 4060) | Detection + tracking time per frame |
|---|---|---|---|---|---|
| yolo11n_640 | 19 | 8 | no_helmet 7, too_many_riders 1 | 58.7 | 14 ms |
| **yolo11n_960** | 18 | 7 | no_helmet 7 | 51.3 | 16 ms |

- **Effect of the duplicate-merge step** (an ablation you can report, same video):
  - **yolo11n_640:** 9 → 8 flagged motorcycles.
    - Two `no_helmet+too_many_riders` flags became plain `no_helmet` or disappeared.
    - The worst over-count (ID 2: 5 estimated riders on one bike) dropped to 3.
    - Double-counted riders were causing false overloading flags.
  - **yolo11n_960:** the same 7 IDs are flagged.
    - ID 1's no-helmet frames went from 24 to 6, and it was flagged at frame 32 instead of 14. When the more confident box says "helmet", the no_helmet box on the same person is dropped.
    - Trade-off: fewer false overloading flags, but slightly slower and fewer no-helmet observations when the model is unsure.

- **Known errors seen in the demo:**
  - *ID switches.* A still photo zoomed for 3 s should give one ID per bike, but 18–19 IDs appear for about 6 photos × a few bikes. Some bikes get new IDs during the zoom.
  - *Crowded scenes inflate the rider count.* With the 640 model, ID 2 still has an estimated 3 riders after merging (riders of neighbouring bikes attached).
  - *Second reasons are lost.* With the 640 model, IDs 2 and 3 were flagged for no_helmet before their estimate rose to 3, and because each ID is flagged only once, the later too_many_riders reason is not recorded.
  - *Under-counting.* Check `fig13` for bikes showing fewer riders than are visible (e.g. a "riders:1" label with two visible riders).
- The FPS printed in the video's banner starts low (8 FPS at frame 14) because of GPU warm-up. The overall figure above is the honest average.
- Figure: `fig13_tracking_demo_frames.png`.
- **TODO:**
  - record the real Phnom Penh demo video and run `track_violations.py --video <file>` with yolo11n_960;
  - count the true violations by hand;
  - report correct flags, false flags and missed violators, plus FPS.

### 4.7 Plots copied to report_figures/ (one-line captions)
All captions are in `report_figures/CAPTIONS.md`.

| File | Caption |
|---|---|
| fig01 | Boxes per class per split |
| fig02 | Small-object share at 640 vs 960 |
| fig03 | Labelled samples |
| fig04 | Val mAP50-95 curves |
| fig05 | Loss curves of yolo11n_960 |
| fig06 | Per-class test mAP50 and recall |
| fig07 | Confusion matrices at conf 0.25 (both models) |
| fig08 | PR curve, 960 test |
| fig09 | F1-confidence curve, 960 test |
| fig10a/b | 16 test images: labels vs predictions |
| fig11 | Label statistics |
| fig12 | Augmented training mosaic |
| fig13 | Tracking demo frames |

---

## 5. Discussion and conclusion

### 5.1 What worked and why
- **Motorcycle localization works well:** test mAP50 0.835, recall 0.83.
  - Bikes are large, numerous (44% of boxes) and already a COCO class, so transfer learning helps directly.
- **Larger input (960) helps the rider classes.** It halves the share of small boxes.
- **Leak-free evaluation.** Re-splitting by source video removed the inflated scores. The remaining val/test numbers are honest, if noisy.
- **Rule-based logic.** Temporal voting (min_frames 15, nohelmet_hits 5, 75th-percentile rider count) turns weak per-frame detections into more stable decisions per vehicle. It is also fully unit-tested.
- **Real time** on a laptop GPU: 50–58 FPS.

### 5.2 Main failure cases
Seen in `fig10a/b`, the test samples in `outputs/eval/yolo11n_960_test/samples/` and the confusion matrices:
- **Night scenes through a car window** (test video IMG_2030): low light, glare, reflections, motion blur → many missed riders.
  - Most of the val→test drop (mAP50 0.524 → 0.417) comes from this domain shift: val is daytime, test is mostly night.
- **Small, distant riders** in wide street photos (e.g. IMG_1777 in `fig10b`) are missed.
- **Crowded, overlapping riders** (traffic waiting at lights): body boxes overlap heavily, so riders merge or are missed.
- **Duplicate class predictions on one person.** Example: a `with_helmet 0.3` box and a `without_helmet` box on the same rider (`fig10b`).
  - Uncertain helmet status splits into two boxes.
  - This caused double-counted riders and false `too_many_riders` flags. It is now handled by `merge_duplicate_riders` (§3.6, step 0; §4.6 ablation).
- **Passenger vs helmet ambiguity.** This comes from the labelling convention (§2.2).
- **Rotation borders and salt-and-pepper noise** appear in 126 of the 160 val/test images, because they are Roboflow-augmented copies.

### 5.3 Limitations
- **Only one model size (yolo11n) was trained.** The comparison covers input size only; yolo11s could not be trained before the deadline.
- **Small dataset.**
  - 803 originals; val and test have 80 images each, mostly one video each.
  - The no_helmet test set is 83 boxes, so metrics have high variance (±0.03 just from the evaluation device).
- **Class imbalance:** no_helmet is only 10.4% of training boxes, and helmet : no_helmet = 2.9 : 1.
- **Day/night imbalance between splits** (val 8% dark vs test 28%).
  - We kept the current split to stay consistent with the trained models. Mention it as a known bias.
  - Future work: stratify the split by time of day.
- **Labels:**
  - body boxes rather than head boxes;
  - passenger helmet status is not labelled, so passenger-only riders are never flagged for no helmet;
  - one person can have two boxes;
  - possibly incomplete motorcycle labels (TODO, §4.4);
  - images stretched to 960×960 (aspect distortion).
- **No ground truth for the video demo**, so violation-level precision and recall are not measured yet.
- **Tracking:**
  - ID switches create duplicate flags;
  - flag-once hides a second violation type;
  - the demo video consists of still photos.
- **No licence-plate recognition** and no identification of the offender, so the system only flags.
- **Rule thresholds** (head_reach, min_height_ratio, nohelmet_hits …) were tuned on ground-truth boxes, not on detections.

### 5.4 Concrete future work
1. **More data:** especially no_helmet, passengers and night scenes. Use active learning on the model's misses.
2. **Class-specific confidence threshold** for no_helmet, chosen on validation from the F1/recall curve (`fig09`).
3. **Head-box labels** (or a second-stage helmet classifier on the head crop). Helmets are a head feature, and body boxes dilute it.
4. **Smarter duplicate handling.** Instead of dropping the less confident helmet/no_helmet box, keep it as a "helmet uncertain" observation, so no-helmet evidence is not lost (§4.6 trade-off).
5. **Stratified split** by time of day and k-fold or repeated evaluation to get confidence intervals.
6. **Larger models** (yolo11s/m; the training code supports them directly via `MODEL = 'yolo11s.pt'`) and SAHI-style tiling for small riders. Try the `light` / `none` augmentation presets, since the data is already augmented.
7. **Licence-plate detection plus OCR** for enforcement. Evaluate on real recorded Phnom Penh videos with hand-counted violations.

---

## 6. Code preparation (15% of the grade)

### 6.1 Structure: what each file does
About 1,700 lines of Python *(wc -l)*.

| File | Purpose |
|---|---|
| `config.yaml` | single place for all paths and settings (dataset, train, evaluate, track); CLI arguments override it |
| `src/config.py` | load the config, resolve relative paths, CLI overrides, default run name/weights, device choice, display names, `train_imgsz()` |
| `src/groups.py` | source-group key from file names, dHash fingerprints, UnionFind (leakage) |
| `src/violation_logic.py` | pure logic: duplicate-box merging, rider assignment, rider count, robust count, ViolationMonitor (flag once) |
| `src/draw.py` | Unicode-safe image read/write, box and banner drawing |
| `scripts/check_dataset.py` | split and class statistics, leakage check (names + fingerprints), assignment sweep on GT, sample images, fixes data.yaml paths |
| `scripts/resplit_dataset.py` | group-wise leak-free re-split into a new folder + `split_assignment.csv` |
| `scripts/train.py` | training with augmentation presets, resume guard (Ultralytics pitfall), `--fraction` smoke test |
| `scripts/evaluate.py` | test/val metrics, per-class table, no_helmet highlight, confusion matrix also at conf 0.25, sample predictions, `--compare` table |
| `scripts/track_violations.py` | video pipeline: detection + ByteTrack + duplicate merge + logic, annotated video, CSV, FPS; modes own/coco_moto/coco_only |
| `tests/test_violation_logic.py` | 26 unit tests with synthetic boxes (all pass: `python -m pytest -q`) |
| `notebooks/local_train.ipynb` | step-by-step notebook for the professor: dataset check → training with live progress → curves → evaluation → comparison → tests → video |
| `notebooks/colab_train.ipynb` | self-contained Colab alternative |
| `report_figures/` | figures for the report (+ `CAPTIONS.md`) |

Good practices already in place:
- no hard-coded paths in the `.py` files (verified with grep);
- every script has `--config` and CLI overrides;
- the logic is separated from I/O and tested;
- `.gitignore` excludes the dataset, weights, runs, outputs and videos;
- the README has setup, workflow and argument tables.

### 6.2 Review findings
**Applied (6 Dec, with your OK):**
- ✅ **Duplicate rider boxes.**
  - Added `merge_duplicate_riders()` to `src/violation_logic.py`.
  - It is used in `scripts/track_violations.py`, with the new setting `track.duplicate_iou: 0.7` and `--duplicate-iou`.
  - Added 3 new tests (26 in total, all pass). README and CLAUDE.md are updated.
  - The `track_violations.py` docstring ("remove duplicate boxes of one person") is now true.
- ✅ **Confusion matrix at conf 0.25.**
  - `scripts/evaluate.py` saves `confusion_matrix*_conf25.png` and the counts in `metrics.json`, using the new setting `evaluate.cm_conf: 0.25`.
  - The notebook (section 5) now shows these. Both runs were re-evaluated; their metrics are unchanged.
- ✅ The notebook settings cell is set to the final model (yolo11n, 960), so **Run All shows the final results without retraining**.

**Still open (not applied):**
1. **Notebook outputs on GitHub.** The committed notebook has no outputs. **Do this:** Run All in VS Code (a few minutes, no training), save, then commit and push.
2. **Missing docstrings:**
   - `evaluate.py` → `evaluate_one`, `_split_images_dir`, `main`;
   - `track_violations.py` → `fmt_time`, `Detector._track`, `Detector.__call__`, `main`;
   - `train.py`, `check_dataset.py`, `resplit_dataset.py` → `main`;
   - `src/violation_logic.py` → `Rider`, `TrackState`, `Violation`, `box_center`, `point_in_box`, `estimate_riders`;
   - `src/draw.py` → `write_image`;
   - `src/groups.py` → `UnionFind` methods.
   - These are small, but graders read them.
3. **README gaps:**
   - it doesn't mention `notebooks/local_train.ipynb`, the main entry point for reviewers;
   - nor `report_figures/` or a results table.
   - **Fix:** add a "Results" section (the table from §4.1) and a "Run the notebook" section.
4. **Flag-once loses information.** If a bike is flagged for no_helmet first, a later overloading is never reported. **Fix:** record the extra reason in the CSV as an update instead of a new flag. Otherwise, document it as designed.
5. **Test coverage.** There are tests only for `violation_logic`. **Fix:** add 3–4 tests for `src/groups.py` (video-frame regex, Roboflow suffix removal, UnionFind) and for `src/config.py` override and path resolution.
6. **Reproducibility.** `requirements.txt` uses `>=`. **Fix:** add the exact versions used (ultralytics 8.4.228, torch 2.14.1+cu126, Python 3.13) in a comment or a `requirements-lock.txt`.
7. **Absolute paths in `config.yaml`** (dataset folder, demo video) are fine by design, since there is one place to edit. The README should say clearly that a reviewer must change `paths.dataset_dir` first.
8. **Unused or stray files.**
    - `yolo11n.pt` in the project root is auto-downloaded and git-ignored; that's fine.
    - `outputs/train_yolo11n_*.log` belong to the archived runs (`runs_archive/`). Mention this or delete them so they are not confused with the current runs.

---

## 7. Literature review and bibliography pointers
Topics the project actually uses. **All of these are TODO: verify source.** Find the original paper or official
documentation and check the details. The "candidate" works below are what I believe the
standard references are, written from memory, so they are unverified. Do not cite them without checking.

| Topic | Where it is used | Candidate reference (unverified) |
|---|---|---|
| YOLO (one-stage detection) | whole project | Redmon et al., "You Only Look Once", CVPR 2016. TODO: verify |
| YOLO11 / Ultralytics | detector, training, tracking API | Ultralytics YOLO11 docs / software citation (Jocher & Qiu?). TODO: verify |
| CSP blocks (C3k2), SPPF, PAN/FPN neck | architecture §3.2 | CSPNet (Wang et al.), SPP (He et al.), FPN (Lin et al.), PANet (Liu et al.). TODO: verify |
| Attention block (C2PSA) | architecture | Ultralytics docs / YOLOv10 PSA. TODO: verify |
| Anchor-free decoupled head, DFL, CIoU | loss | Generalized Focal Loss (Li et al.), CIoU (Zheng et al.). TODO: verify |
| Mosaic augmentation | training | YOLOv4 (Bochkovskiy et al.). TODO: verify |
| AdamW | optimizer | Loshchilov & Hutter, "Decoupled Weight Decay Regularization". TODO: verify |
| COCO dataset and mAP metric | pre-training, evaluation | Lin et al., "Microsoft COCO". TODO: verify |
| Transfer learning / fine-tuning | training | TODO: pick a survey |
| ByteTrack | tracking | Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box". TODO: verify |
| Kalman filter / SORT | inside ByteTrack | Bewley et al., "SORT". TODO: verify |
| Roboflow | labelling, augmentation, export | Roboflow website/docs (cite as software). TODO: verify |
| Data leakage in ML evaluation | re-split by video | TODO: find a reference (e.g. Kaufman et al. on leakage). TODO: verify |
| Perceptual image hashing (dHash) | near-duplicate check | TODO: find a reference |
| Prior helmet-detection work | related work | TODO: search, e.g. motorcycle helmet use detection with deep learning (Siebert & Lin, Myanmar?), Indian/Vietnamese helmet datasets. TODO: verify |
| Road safety context, Cambodia | introduction | WHO Global Status Report on Road Safety; Cambodian traffic law on helmets. TODO: get the official numbers, don't estimate |

---

## 8. Presentation support: likely Q&A

1. **Why did you re-split the dataset, and isn't 80 test images too few?**
   - Roboflow's random split put frames of the same video in train and test (10 of 14 videos), which inflates scores.
   - We grouped by source video or photo and split whole groups; the check found 0 leaked sources.
   - The cost is a small, noisy test set (80 images, essentially one video). We report that uncertainty (±0.03 on per-class P/R).
2. **Why is validation better than test (mAP50 0.52 vs 0.42)?**
   - Val is mostly a daytime video and test mostly a night video filmed through a car window (28% dark images vs 8%).
   - Test also has a different class balance (helmet : no_helmet 1.3 : 1 vs 4.8 : 1).
   - It is a domain shift, not over-fitting to test; we never tuned on test.
3. **Why 960 px, and why not always use it?**
   - Riders are thin and often small. At 640 px, 26.7% of boxes are smaller than 32×32 px; at 960 px it is 14.6%.
   - The 960 model gained +0.036 mAP50 and +0.032 no_helmet recall, for 2.3× FLOPs and 15% lower FPS (still about 50 FPS).
4. **How do you know which motorcycle a rider belongs to?**
   - The rider box centre must lie in the bike box extended upward by 0.6× its height and sideways by 0.15× its width.
   - The box must also be at least 0.3× the bike height and must touch the bike. If several bikes qualify, the horizontally closest wins.
   - On ground-truth labels this assigns 80.9% of rider boxes (`check_dataset.py` sweep). The logic is unit-tested (26 tests).
5. **How do you count riders if people are hidden?**
   - Per frame: max(passengers + 1, helmet boxes).
   - Over the whole track: the 75th percentile of the per-frame counts. Occlusion only lowers single-frame counts, and the percentile still ignores rare spikes.
   - A bike is judged only after 15 frames and flagged once.
6. **Why only yolo11n, not a bigger model?**
   - Time: each run takes 12–23 min plus evaluation, and the 960 px input-size experiment gave a clear gain.
   - yolo11n_960 already runs at about 50 FPS, but a bigger model might recall more no-helmet riders.
   - The code supports yolo11s with a one-line change, and it is the first item of future work.
7. **What is the biggest weakness, and what would you do next?**
   - no_helmet recall is about 0.42. Most errors are *missed* riders (59% at conf 0.25), not confusing helmet with no helmet (6%).
   - Next steps: more no_helmet and night data, a lower confidence threshold for no_helmet, head-level labels, a bigger model (yolo11s), and testing on real recorded Phnom Penh video with hand-counted violations.

---

## All TODOs (you need to provide or do these)
1. Data collection details: who, when (dates), where (streets), phone model, number of labellers, and the frame-extraction rate in Roboflow (§2.1).
2. Check whether the 131 false motorcycle detections on test are unlabelled real bikes (§4.4). Optional; otherwise just name it as a possible cause.
3. Record the real Phnom Penh demo video, run the 960 model on it, count the true violations by hand, and report FPS plus correct, false and missed flags (§4.6). This can be done for the presentation, after the report.
4. Verify that `erasing` and `auto_augment` have no effect on detection training in Ultralytics (§3.4), or leave that sentence out.
5. Literature: find and verify every reference in §7, including the Cambodian road-safety statistics and helmet law.
6. Run All in the notebook (no training, a few minutes), save it, then commit and push the code changes, the notebook and `report_figures/` (§6.2).
