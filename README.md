# Motorcycle Helmet Compliance System (YOLO11 + ByteTrack)

University Computer Vision final project. The system detects motorcycles in Phnom Penh
traffic videos, checks whether riders wear a helmet, counts riders per motorcycle, and
flags each violating motorcycle **once**.

```
video frame ──► YOLO11 (motorcycle, helmet, no_helmet, passenger)
            ──► ByteTrack gives every motorcycle a stable ID
            ──► riders assigned to the motorcycle they sit on
            ──► per-ID memory over many frames (rider counts, no-helmet frames)
            ──► flag once: no_helmet in >= K frames  OR  riders > MAX_RIDERS
            ──► annotated video + violations CSV + summary/FPS
```

## 1. Setup

Requires Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/Mac: source .venv/bin/activate)
# NVIDIA GPU only: install the CUDA build of PyTorch FIRST (skip on CPU-only machines)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pytest -q               # 26 tests of the decision logic should pass
```

Check the GPU is used: `python -c "import torch; print(torch.cuda.is_available())"` should
print `True`. Scripts pick the GPU automatically when it is available.

All paths and settings live in **`config.yaml`**. Every script accepts `--config other.yaml`,
and command-line arguments override the config. Relative paths are resolved relative to the
config file, so nothing is hard-coded.

## 2. Folder structure

```
cv-project/
├── config.yaml              all paths and settings
├── requirements.txt
├── src/                     shared code imported by the scripts
│   ├── config.py            loading config + CLI overrides, device selection
│   ├── violation_logic.py   PURE decision logic (assignment, rider count, violations)
│   ├── groups.py            grouping images by source photo/video (leakage)
│   └── draw.py              drawing helpers
├── scripts/
│   ├── check_dataset.py     1. dataset statistics, leakage check, data.yaml rewrite
│   ├── resplit_dataset.py   leak-free re-split (writes a NEW dataset folder)
│   ├── train.py             2. train YOLO11
│   ├── evaluate.py          3. metrics, confusion matrix, compare runs
│   └── track_violations.py  4. tracking + violation detection on a video
├── tests/test_violation_logic.py   synthetic-box tests
├── notebooks/colab_train.ipynb   standalone Colab alternative (upload dataset zip, train, evaluate)
├── runs/                    training runs (created automatically)
└── outputs/                 dataset check, evaluation and tracking results
```

## 3. Dataset

Own dataset collected in Phnom Penh, labelled in Roboflow and exported in YOLO format at
960×960. Roboflow augmentation (3 versions per photo): flip, ±10° rotation, brightness,
exposure, blur and noise.

| id | name in data.yaml | shown as | meaning for the system |
|---|---|---|---|
| 0 | `motocycle` | motorcycle | tracked object |
| 1 | `passenger` | passenger | rider, helmet status **unknown** (counts as a rider, never flagged for no-helmet) |
| 2 | `with_helmet` | helmet | rider wearing a helmet |
| 3 | `without_helmet` | no_helmet | rider without a helmet |

Roles are set by name in `config.yaml → classes`, so the original label names (including
the `motocycle` spelling) do not need to change. Most helmet boxes cover the rider's
**whole body**, not just the head, which is why riders are matched to bikes with the rules
in section 6.

### Data leakage (important for the report)

Many images are **frames cut from the same video** (`IMG_1854_mp4-0009_jpg...`). In the
original Roboflow split, frames of 10 videos were in train **and** val/test: 85 of the 160
val/test images showed scenes the model had already seen, which inflates the scores.
`resplit_dataset.py` fixed this by assigning whole videos/photos to one split:

| split | original photos | images | contents |
|---|---|---|---|
| train | 643 | 1677 | 12 videos + stills, all augmented copies |
| val | 80 | 80 | video IMG_1854 + 19 stills |
| test | 80 | 80 | video IMG_2030 + 25 stills |

The leak-free copy is `...yolov11_grouped` (the original export is untouched).
Val/test are small, so metrics have noticeable uncertainty; 126 of the 160 val/test images
are mildly augmented copies, because no clean original existed for those photos.

## 4. Workflow (run in this order)

| step | where | command |
|---|---|---|
| 1. check data | local | `python scripts/check_dataset.py` |
| (fix leakage) | local | `python scripts/resplit_dataset.py`, then point `paths.dataset_dir` to the new folder and re-run step 1 |
| 2. train | local GPU | `python scripts/train.py` (see experiments below) |
| 3. evaluate | local | `python scripts/evaluate.py` (one run) or `--compare <run folders>` |
| 4. demo | local | `python scripts/track_violations.py --video demo.mp4` |

**Experiments for the report** (each saved in its own `runs/<name>` folder):

```bash
python scripts/train.py                                   # yolo11n_640 (baseline)
python scripts/train.py --imgsz 960                       # yolo11n_960
python scripts/train.py --model yolo11s.pt                # yolo11s_640
python scripts/train.py --augment light --name yolo11n_640_light
python scripts/evaluate.py --compare runs/yolo11n_640 runs/yolo11n_960 runs/yolo11s_640 runs/yolo11n_640_light
```

**Alternative: Google Colab.** `notebooks/colab_train.ipynb` is self-contained: upload it
to Colab, upload `helmet_grouped.zip` (the leak-free dataset) in Colab's Files panel, and
run the cells top to bottom. It trains, evaluates, compares runs and downloads a results
zip. Put the downloaded `best.pt` in the project and pass it with `--weights` for the demo.

## 5. Scripts and arguments

All arguments are optional; the default is the value in `config.yaml`.

### `scripts/check_dataset.py`
| argument | meaning |
|---|---|
| `--dataset-dir` | folder that contains `data.yaml` |
| `--output-dir` | report folder (default `outputs/dataset_check`) |
| `--samples-per-split N` | images saved with labels drawn |
| `--no-near-dup` | skip the image-fingerprint leakage check |
| `--no-rewrite` | don't rewrite `data.yaml` (otherwise rewritten with absolute paths; original kept as `data.roboflow.yaml`) |

Outputs `report.txt`, `near_duplicates.csv`, `samples/`. The report also tests the
rider-to-motorcycle rules on the ground-truth labels, which helps you tune them.

### `scripts/resplit_dataset.py`
| argument | meaning |
|---|---|
| `--dataset-dir` | original dataset |
| `--output-dir` | new folder (default `<dataset>_grouped`) |
| `--val 0.1 --test 0.1` | share of original photos per split |
| `--seed` | random seed for tie-breaking |
| `--hash-max-distance` | how similar two images must be to be merged into one group |
| `--overwrite` | replace an existing output folder |

### `scripts/train.py`
| argument | meaning |
|---|---|
| `--model` | `yolo11n.pt` (fast) or `yolo11s.pt` (more accurate) |
| `--imgsz` | 640 or 960 |
| `--epochs --batch --patience` | 100 / 16 / 20 by default |
| `--augment default/light/none` | YOLO's built-in augmentation (see below) |
| `--data` | data.yaml (default from config) |
| `--project --name` | run saved to `<project>/<name>` (default name `<model>_<imgsz>`) |
| `--device` | `0` = GPU, `cpu`; default automatic |
| `--workers` | dataloader processes |
| `--fraction` | train on a fraction of images (quick tests) |
| `--resume` | continue `<project>/<name>/weights/last.pt` |

**Augmentation:** the images are already augmented by Roboflow, and YOLO adds its own
(mosaic, HSV, scale, flip...) on top. `default` keeps Ultralytics' defaults; `light` halves
mosaic and removes repeated rotation/brightness changes; `none` turns it off. Fine-tune
single values with `train.augment_overrides` in `config.yaml`, e.g. `{mosaic: 0.5}`.
Compare the presets with `evaluate.py --compare`.

### `scripts/evaluate.py`
| argument | meaning |
|---|---|
| `--weights` | `best.pt` **or** a run folder |
| `--compare RUN [RUN ...]` | evaluate several runs and print one table (+ `compare_<split>.csv`) |
| `--split val/test` | which split to evaluate |
| `--imgsz` | default: the size the run was trained with |
| `--conf --iou` | NMS settings for computing mAP |
| `--num-samples` | sample prediction images to save |
| `--data --device --output-dir` | as above |

Prints mAP50, mAP50-95 and per-class precision/recall; **no_helmet recall** (the share of
helmetless riders the model finds) is highlighted. Saves the confusion matrix, PR curves,
`metrics.json` and sample predictions to `outputs/eval/<run>_<split>/`. The confusion matrix
is also saved at the demo threshold (`confusion_matrix*_conf25.png`, `evaluate.cm_conf`),
because at the mAP threshold (conf 0.001) its false-alarm column is meaningless.

### `scripts/track_violations.py`
| argument | meaning |
|---|---|
| `--video` | input video |
| `--mode own/coco_moto/coco_only` | where motorcycles and riders come from (below) |
| `--weights` | your trained model |
| `--coco-model` | COCO model for the coco modes (`yolo11n.pt`) |
| `--tracker` | `bytetrack.yaml` (Ultralytics built-in) |
| `--imgsz --conf --iou --device` | detector settings |
| `--duplicate-iou` | IoU above which a helmet and a no_helmet box are one person (0.7) |
| `--head-reach` | how far above the bike a rider may be (× bike height) |
| `--side-margin` | sideways tolerance (× bike width) |
| `--min-height-ratio` | rider box must be ≥ this × bike height |
| `--must-touch true/false` | rider box must overlap the bike box |
| `--nohelmet-hits` | frames with a no_helmet rider needed to flag |
| `--max-riders` | flag if estimated riders > this (default 2) |
| `--min-frames` | frames a bike must be seen before it can be flagged |
| `--percentile` | percentile used for the robust rider estimate |
| `--max-frames` | stop early (quick tests) |
| `--output-dir`, `--show` | output folder; show a live window |

Modes:
* `own`: your model detects motorcycles **and** riders (normal use).
* `coco_moto`: COCO `yolo11n.pt` detects motorcycles, your model the riders. Use it if your
  model's motorcycle detection is weak, or with a dataset without a motorcycle class.
* `coco_only`: COCO motorcycles + persons, **no helmet info**. Only for testing the pipeline.

Outputs `<video>_<mode>_annotated.mp4` and `<video>_<mode>_violations.csv` with columns
`motorcycle_id, reason, time, time_s, first_flagged_frame, riders_at_flag, estimated_riders,
no_helmet_frames, frames_seen`.

## 6. How the violation logic works (`src/violation_logic.py`)

Labelling convention: the **driver** has a `with_helmet` / `without_helmet` box; people
**behind** the driver have a `passenger` box (some also have a helmet box). Boxes cover
the whole body.

0. **Duplicates:** if a `with_helmet` and a `without_helmet` box overlap with IoU ≥
   `duplicate_iou` (0.7), they are the same person and only the more confident box is kept
   (YOLO's NMS works per class, so an unsure model can output both). Passenger boxes are
   never merged.
1. **Assignment:** a person box belongs to a motorcycle if its centre lies in the bike box
   extended upward by `head_reach` × height (HEAD_REACH) and sideways by `side_margin` ×
   width, it is at least `min_height_ratio` × the bike height (rejects riders of bikes
   further back), and it touches the bike box (rejects pedestrians standing behind it).
   If several bikes qualify, the horizontally closest wins.
2. **Riders in one frame** = `max(passengers + 1, helmet boxes)`: passenger boxes plus the
   driver, cross-checked with the number of `with_helmet` + `without_helmet` boxes. Taking
   the larger covers a hidden driver or a missed passenger box, and a passenger with both
   a passenger box and a helmet box is still counted once. No person boxes = 0 riders.
3. **Robust rider count over time:** riders hide behind each other, so a single frame
   usually *under*-counts. The estimate is the 75th percentile of the per-frame counts: the
   count seen in at least a quarter of the frames. A one-frame false detection is ignored.
4. **Decision, once per ID:** after the bike has been seen in ≥ `min_frames` frames
   (MIN_FRAMES), it is flagged `no_helmet` if a `without_helmet` box was on it in
   ≥ `nohelmet_hits` frames (NOHELMET_HITS), and/or `too_many_riders` if the estimate is
   > `max_riders` (MAX_RIDERS = 2: driver + one passenger).

The assignment thresholds were checked on the ground-truth labels (`check_dataset.py`
report): with `head_reach 0.6`, `min_height_ratio 0.3` and `must_touch`, about 81% of
labelled person boxes are attached to a labelled bike. Most of the rest belong to bikes
that are hidden or unlabelled.

## 7. Known limitations

* Passengers labelled only `passenger` have no helmet status, so a helmetless passenger
  is not flagged. Labelling passenger helmet status would fix this.
* If ByteTrack loses a motorcycle and gives it a new ID (long occlusion), it can be
  flagged twice.
* A person detected twice (e.g. full body + upper body, same class) can inflate the rider
  count. This was seen with the COCO model in `coco_only` mode.
* Val/test contain one video each plus still photos (80 images each), so scores have
  wide error bars.
