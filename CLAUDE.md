# Motorcycle Helmet Compliance Detection (YOLO11)

University Computer Vision final project. A real-time system that detects motorcycles in Phnom Penh traffic, checks whether every rider wears a helmet, counts riders per motorcycle, and flags violations. The final deliverable is a **demo on recorded traffic videos** for the professor (no edge deployment).

## Problem

Motorcycles make up most vehicles on Cambodian roads, and helmet enforcement currently relies on manual police checkpoints that are hard to scale. This project automates detection of helmet and overloading violations.

## Objectives

1. **Vehicle localization:** detect and track individual motorcycles in dense, slow-moving traffic, such as vehicles waiting at a red light.
2. **Helmet classification:** detect every rider and classify them as helmet or no helmet.
3. **Capacity monitoring:** count riders per tracked motorcycle to detect overloading.

## Dataset

- Our **own dataset**, collected on Phnom Penh streets, already **labelled and augmented** in Roboflow (3 versions per photo: flip, ±10° rotation, brightness, exposure, blur, noise; 960×960).
- Format: YOLO (`train/ valid/ test/`, each with `images/` and `labels/`, plus `data.yaml`).
- Location (leak-free copy used for training, set in `config.yaml → paths.dataset_dir`):
  `C:/Users/Local-Admin/Desktop/Helmet Detection.v1-augmented-dataset.yolov11_grouped`
  (original Roboflow export: same path without `_grouped`; zipped for Colab as `Desktop/helmet_grouped.zip`).
- Classes (exact names and IDs from `data.yaml`; always read them from there, never assume):
  - `0 motocycle` (spelled this way in the labels; shown as "motorcycle"): the vehicle.
  - `1 passenger`: a person sitting **behind** the driver. Never the driver. Helmet status is not labelled, so a passenger-only box counts as a rider but is never flagged for no helmet.
  - `2 with_helmet` (shown as "helmet") and `3 without_helmet` (shown as "no_helmet"): the **driver** (and sometimes also a passenger) with or without a helmet.
  - **Boxes cover the whole body, not only the head** (about 92% of helmet boxes are body-sized).
  - About 1/3 of passengers have both a `passenger` box and a helmet box.
- **Data leakage:** many images are frames cut from the same video (`IMG_1854_mp4-0009_jpg.rf.<hash>.jpg`) or Roboflow augmented copies (`IMG_1773_HEIC.rf.<hash>.jpg`). Images are grouped by **source video, or original photo** (`src/groups.py`); near-identical images are merged into one group by image fingerprint. The original Roboflow split leaked 10 videos into val/test, so the data was re-split by group (`scripts/resplit_dataset.py`): train 643 / val 80 / test 80 original photos, no leakage.
- Test videos for the demo: will be recorded for the presentation (path passed with `--video`). For pipeline tests: `C:/Users/Local-Admin/Desktop/Helmet Detection/data/demo/demo_from_images.mp4` (a slideshow of still photos).

## Environment

- Develop, test **and train locally**: Windows laptop with an **NVIDIA RTX 4060 Laptop GPU (8 GB)**, project venv `.venv` with the CUDA build of PyTorch. Scripts pick the GPU automatically and fall back to CPU.
- Alternative: **Google Colab (T4 GPU)** with the standalone notebook `notebooks/colab_train.ipynb`.
- All paths and settings come from `config.yaml` or CLI arguments. Never hard-code paths.
- Python 3.10+, `ultralytics` (brings `torch`, `opencv-python`, `numpy`, `matplotlib`), `lap`, `pyyaml`, `pytest`.

## Folder structure

```
cv-project/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── config.yaml              # paths, model, training and violation settings
├── scripts/
│   ├── check_dataset.py     # stats, sample visualizations, leakage check, fix data.yaml paths
│   ├── resplit_dataset.py   # re-split by source video/photo group (writes a NEW dataset folder)
│   ├── train.py             # train YOLO11 (with resume)
│   ├── evaluate.py          # metrics, confusion matrix, compare runs
│   └── track_violations.py  # tracking + violation logic on video
├── src/
│   ├── violation_logic.py   # pure functions: rider assignment, rider count, flag decision
│   ├── config.py            # config loading + CLI overrides
│   ├── groups.py            # grouping images by source (leakage)
│   └── draw.py              # drawing helpers
├── tests/
│   └── test_violation_logic.py
├── notebooks/
│   └── colab_train.ipynb    # STANDALONE Colab notebook: upload dataset zip, train, evaluate, download results
├── runs/                    # training outputs (git-ignored)
└── outputs/                 # dataset check, evaluation and tracking results (git-ignored)
```

## Pipeline

1. **Check dataset:** classes, images per split, boxes per class, empty labels, leakage, absolute paths in `data.yaml`.
2. **Train:** YOLO11 from COCO-pretrained weights.
   - Models: `yolo11n.pt`, then `yolo11s.pt` for comparison.
   - Defaults: `imgsz=640` (try 960 for small, far-away riders), `epochs=100`, `batch=16`, `patience=20`.
   - The data is already augmented, so YOLO's built-in augmentation is configurable: `--augment default|light|none`.
3. **Evaluate:** mAP50, mAP50-95, per-class precision and recall, confusion matrix, sample predictions, and a table comparing runs.
4. **Track and flag violations** on video (see below).
5. **Demo:** annotated output video + violations CSV + processing speed (FPS).

## Violation logic

- Tracker: Ultralytics built-in **ByteTrack** (`tracker="bytetrack.yaml"`, `persist=True`). Each motorcycle gets a track ID.
- **Assignment to motorcycles:** each with_helmet / without_helmet / passenger box belongs to the motorcycle it sits on: its centre lies inside the motorcycle box extended upward by `head_reach` (HEAD_REACH) × bike height and sideways by `side_margin` × width. Because boxes are bodies, two extra checks reject wrong matches: the box must be ≥ `min_height_ratio` × bike height (riders of bikes further back) and must touch the bike box (pedestrians behind it). If several bikes qualify, the horizontally closest wins.
- **Rider count (capacity monitoring):** per frame, riders = `max(passengers + 1, helmet boxes)`: passenger boxes plus 1 for the driver, cross-checked with the number of with_helmet + without_helmet boxes, taking the larger since either can miss a hidden rider. A bike with no person boxes has 0 riders. Counts are collected per motorcycle ID over all frames and the estimate is the 75th percentile, since riders are often hidden in single frames.
- **Helmet check:** a without_helmet box assigned to the bike (driver or passenger) counts as a no-helmet observation.
- **Flag once per motorcycle ID** when it has been seen for at least `min_frames` (MIN_FRAMES) frames and either:
  - a without_helmet box appears on it in at least `nohelmet_hits` (NOHELMET_HITS) frames, or
  - the estimated rider count exceeds `max_riders` (MAX_RIDERS = 2: driver + one passenger).
- **Outputs:** annotated video (flagged IDs in red with the reason) and a CSV: `motorcycle_id, reason, time, time_s, first_flagged_frame, riders_at_flag, estimated_riders, no_helmet_frames, frames_seen`.
- **Modes:** `own` (our model for everything), `coco_moto` (COCO-pretrained `yolo11n.pt` for motorcycles, our model for riders; the fallback if a dataset has no motorcycle class), `coco_only` (COCO motorcycles + persons, no helmet info; pipeline tests only).

## Evaluation priorities

- **No-helmet recall** is the most important metric: a missed violation is worse than a false alarm.
- Report results for each model size and input size so the trade-off between accuracy and speed is clear.
- Val/test are small (80 images each, one video each plus stills): mention the uncertainty in the report.

## Coding conventions

- Keep code **simple and well commented**: this is a student project and the code must be explained in the report.
- Put logic that doesn't need a model (assigning riders to motorcycles, rider counting, flag decisions) in `src/violation_logic.py` as pure functions, and test them in `tests/` with synthetic boxes.
- Scripts take `--config` and allow overriding key settings from the command line.
- Print clear summaries; save all outputs under the run folder.

## How to work in this repo

- Before writing code for a new step, read `data.yaml` and the relevant files, then share a short plan.
- After changes, run the tests (`python -m pytest -q`) and the dataset check locally.
- To confirm the pipeline end to end without a trained model, run `track_violations.py --mode coco_only` on a short clip.
- Tell the user what you assumed and anything they must do manually (for example, correcting labels).
- Don't commit large files (datasets, videos, weights, `runs/`, `outputs/`).
- Ultralytics pitfall: `resume=True` on a FINISHED run silently starts a new training on its demo dataset; `train.py` and the notebook guard against this.
