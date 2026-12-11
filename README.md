# Automated Motorcycle Safety Compliance System

**Helmet Detection and Passenger Capacity Monitoring at Cambodian Intersections**
(YOLO11 + ByteTrack)

Final project for AIN 320 (Computer Vision).
**Team:** HUON Sokraingsey, LIM Bunheng, CHENG Mengsrun, OU Dewyn.
**Supervisor:** Dr. Rottana LY.

Motorcycles are most of the vehicles on Phnom Penh roads, riding without a helmet and
carrying 3 or more riders are common, and checks currently need police at checkpoints,
which is hard to scale. This system checks recorded traffic video instead. It has three
goals:

1. **Find bikes:** detect every motorcycle and follow it with a tracking ID.
2. **Check helmets:** decide for each rider whether they wear a helmet.
3. **Count riders:** more than 2 riders (driver + one passenger) is overloading.

Each violating motorcycle is flagged **once**. The output is an annotated video with
violations in red and a CSV list (bike ID, reason, time) that a person can review.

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
python -m pytest -q               # 30 tests of the decision logic should pass
```

Check the GPU is used: `python -c "import torch; print(torch.cuda.is_available())"` should
print `True`. Scripts pick the GPU automatically when it is available.

All paths and settings live in **`config.yaml`**. Every script accepts `--config other.yaml`,
and command-line arguments override the config. Relative paths are resolved relative to the
config file, so nothing is hard-coded.

### Quick start: run the demo (no dataset or training needed)

The final trained model is committed in `models/`, so after the setup above you can go
straight to the demo:

```bash
python scripts/demo_app.py                                # web demo: open http://127.0.0.1:7860
python scripts/track_violations.py --video traffic.mp4    # command line: annotated video + CSV
```

Both use `models/best.pt` (yolo11n trained at 960 px) by default. iPhone `.MOV` videos
work directly. On a CPU-only computer everything still runs, only slower (about 15 FPS
instead of about 51 FPS on an RTX 4060 laptop GPU).

**Training and evaluating** need the dataset, which is not in this repository: set
`paths.dataset_dir` in `config.yaml` to the folder that contains `data.yaml` on your computer.

## 2. Folder structure

```
helmet_detection_yolo11/
├── config.yaml              all paths and settings
├── requirements.txt
├── src/                     shared code imported by the scripts
│   ├── config.py            loading config + CLI overrides, device selection
│   ├── violation_logic.py   PURE decision logic (duplicates, assignment, rider count, violations)
│   ├── groups.py            grouping images by source photo/video (leakage)
│   └── draw.py              drawing helpers
├── scripts/
│   ├── check_dataset.py     1. dataset statistics, leakage check, data.yaml rewrite
│   ├── resplit_dataset.py   leak-free re-split (writes a NEW dataset folder)
│   ├── train.py             2. train YOLO11
│   ├── evaluate.py          3. metrics, confusion matrix, compare runs
│   ├── track_violations.py  4. tracking + violation detection on a video
│   └── demo_app.py          5. local web demo (Gradio): images and videos
├── models/                  final trained weights (committed for the demo)
│   ├── best.pt              yolo11n_960: final model, best no_helmet recall
│   └── best_640.pt          yolo11n_640: for comparison
├── tests/test_violation_logic.py   synthetic-box tests
├── notebooks/
│   ├── local_train.ipynb    whole workflow on the local GPU, with all results saved
│   └── colab_train.ipynb    standalone Colab alternative (upload dataset zip, train, evaluate)
├── report_figures/          figures for the report (captions in CAPTIONS.md)
├── slides/                  presentation (Quarto source presentation.qmd -> presentation.html)
├── runs/                    training runs (created automatically, not committed)
└── outputs/                 dataset check, evaluation and tracking results (not committed)
```

## 3. Dataset

Our own photos and videos of Phnom Penh streets (public datasets, mostly from India or
Vietnam, look different). Boxes were drawn in Roboflow and exported in YOLO format at
960×960, with augmented copies (3 versions per photo): flip, ±10° rotation, brightness,
exposure, blur and noise.

| original photos | images after augmentation | labelled boxes |
|---|---|---|
| 803 | 1,837 | 15,725 |

| id | name in data.yaml | shown as | meaning for the system |
|---|---|---|---|
| 0 | `motocycle` | motorcycle | tracked object |
| 1 | `passenger` | passenger | rider, helmet status **unknown** (counts as a rider, never flagged for no-helmet) |
| 2 | `with_helmet` | helmet | rider wearing a helmet |
| 3 | `without_helmet` | no_helmet | rider without a helmet |

Roles are set by name in `config.yaml → classes`, so the original label names (including
the `motocycle` spelling) do not need to change. About 92% of helmet boxes cover the
rider's **whole body**, not just the head, which is why riders are matched to bikes with
the rules in section 7.

**Class imbalance:** `no_helmet` is only **10.4%** of all boxes (helmet to no_helmet is
about 2.9 to 1), so the most important class is the rarest. That is why **no_helmet
recall** is our key metric: of all riders really without a helmet, how many did we find?

### Data leakage

Many images are **frames cut from the same video** (`IMG_1854_mp4-0009_jpg...`), and two
frames one second apart look almost the same. Roboflow split single pictures at random, so
**10 of our 14 source videos** ended up in train **and** val/test (8 of them in all three
splits): 85 of the 160 val/test images showed scenes the model had already trained on,
which inflates the scores.

`resplit_dataset.py` fixes this by splitting whole videos instead of single pictures:

1. **Find the group** of each image: its source video (the `_mp4-NNNN` part of the file
   name) or its original photo (Roboflow's `.rf.<hash>` suffix removed).
2. **Find look-alikes:** every image gets a 64-bit difference hash (dHash). Two images
   within 5 bits, also checked against the mirrored image because of Roboflow's flips, are
   merged into one group (390 sources became 389 groups).
3. **Move whole groups** into train, val or test (80/10/10, biggest groups first, seed 0).
   Val and test keep one image per original photo.

Result: videos in more than one split went from **10/14 to 0**. Scores are lower, but honest.

| split | original photos | images | contents |
|---|---|---|---|
| train | 643 | 1677 | 12 videos + stills, all augmented copies |
| val | 80 | 80 | video IMG_1854 + 19 stills |
| test | 80 | 80 | video IMG_2030 + 25 stills |

The leak-free copy is `...yolov11_grouped` (the original export is untouched).
Val and test are each mostly one video, so scores are noisy (about ±0.03); 126 of the 160
val/test images are mildly augmented copies, because no clean original existed for those
photos.

## 4. Workflow (run in this order)

| step | where | command |
|---|---|---|
| 1. check data | local | `python scripts/check_dataset.py` |
| (fix leakage) | local | `python scripts/resplit_dataset.py`, then point `paths.dataset_dir` to the new folder and re-run step 1 |
| 2. train | local GPU | `python scripts/train.py` (see experiments below) |
| 3. evaluate | local | `python scripts/evaluate.py` (one run) or `--compare <run folders>` |
| 4. demo | local | `python scripts/track_violations.py --video demo.mp4` |
| 5. web demo | local | `python scripts/demo_app.py` |

**Training runs in the results** (each saved in its own `runs/<name>` folder):

```bash
python scripts/train.py                                   # yolo11n_640
python scripts/train.py --imgsz 960                       # yolo11n_960 (final model)
python scripts/evaluate.py --compare runs/yolo11n_640 runs/yolo11n_960
```

Training setup: YOLO11n (2.6 M parameters) starting from COCO-pretrained weights,
`epochs 100` with early stopping (`patience 20`), `batch 16`, on an RTX 4060 Laptop GPU.
The best epoch was 41 at 640 px and 40 at 960 px; after that the validation loss flattens.

Other options for further experiments: `--model yolo11s.pt` (bigger model) and
`--augment light` / `none` (less built-in augmentation).

**Alternative: Google Colab.** `notebooks/colab_train.ipynb` is self-contained: upload it
to Colab, upload `helmet_grouped.zip` (the leak-free dataset) in Colab's Files panel, and
run the cells top to bottom. It trains, evaluates, compares runs and downloads a results
zip. Put the downloaded `best.pt` in the project and pass it with `--weights` for the demo.

**Notebook with results:** `notebooks/local_train.ipynb` runs the same steps on the local
GPU (dataset check, training, evaluation, tracking) by calling the scripts above, and is
saved with its outputs so the results can be read on GitHub.

## 5. Results

yolo11n fine-tuned from COCO weights, evaluated on the held-out **test** split (80 images):

| run | mAP50 | mAP50-95 | precision | recall | **no_helmet recall** | no_helmet precision | val mAP50 | speed (RTX 4060 laptop) |
|---|---|---|---|---|---|---|---|---|
| yolo11n_640 | 0.381 | 0.220 | 0.432 | 0.451 | 0.386 | 0.380 | 0.486 | ~58 FPS |
| **yolo11n_960 (final)** | **0.417** | **0.228** | **0.492** | **0.477** | **0.418** | **0.414** | **0.524** | ~51 FPS |

Speed is for the whole pipeline (detection + ByteTrack + violation logic); 30 FPS or more
means real-time video.

* **960 px wins on every class** and is still real-time. A bigger input is like zooming
  in: at 640 px, 26.7% of boxes are smaller than 32×32 px, at 960 px only 14.6%. The
  biggest gain is on passenger (mAP50 0.17 → 0.24).
* Per class (960, test, P / R / mAP50): motorcycle 0.737 / 0.829 / **0.835**, passenger
  0.409 / 0.278 / 0.237, helmet 0.410 / 0.385 / 0.280, no_helmet 0.414 / 0.418 / 0.316.
  Motorcycles are easy (big, clear shape); riders are hard (small, overlapping).
* The model finds about **4 in 10** no-helmet riders **per single image**. In video the
  same rider is seen in many frames, so a rider missed in one frame can be caught in the next.

**Where it fails** (confusion matrix, 960 px, test, conf 0.25): **59%** of no-helmet riders
are missed (49 of 83, predicted as background), but only **6%** (5 of 83) are called
*helmet*. The main issue is that riders are **missed**, not **mixed up**. The drop from
validation (0.52) to test (0.42) is mainly a day-to-night shift: the test video is mostly
at night through a car window, while the training data is mostly daytime. Val/test have
only 80 images each, so these numbers carry uncertainty.

Figures (training curves, confusion matrix, PR curve, sample predictions) are in
`report_figures/`.

## 6. Scripts and arguments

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
| `--weights` | your trained model (default `models/best.pt`) |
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

### `scripts/demo_app.py` (Gradio web demo)
```
python scripts/demo_app.py            # open http://127.0.0.1:7860
python scripts/demo_app.py --port 7861 --config other.yaml
```
| argument | meaning |
|---|---|
| `--config` | config file (settings come from its `track:` and `demo_app:` sections) |
| `--host --port` | where the app runs (default `127.0.0.1:7860`, only this computer) |

The app runs the **same pipeline** as `track_violations.py` (it imports it). In the UI
you can choose the model, mode, confidence threshold and violation rule settings.
* **Live demo:** upload an image (frame-based check) or a video (full tracking pipeline),
  or click an example: frames and clips from the held-out val/test videos (IMG_1854 day,
  IMG_2030 night). Shows the annotated result, a table per motorcycle, the FPS and
  downloads (CSV + video). Video has a frame limit (`demo_app.video_max_frames`, 0 = all).
* **Training results:** yolo11n_640 vs yolo11n_960 table and the report figures.
* **How it works:** the pipeline and violation rules.
* The model dropdown lists `models/*.pt` (committed: `best.pt` = yolo11n_960, the final
  model and default; `best_640.pt` = yolo11n_640) and any `runs/*/weights/best.pt`.
  The input size (960/640) is read from the checkpoint. Without trained weights the app
  starts in `coco_only` mode.
* **Image vs video:** a single image has no tracking, so it is checked frame by frame
  (any `no_helmet` rider, or too many riders, in that one picture). Videos use the full
  rules of section 7.
* The example clips (`demo_app.example_videos`) are not in the repository; if they are
  missing the app simply shows no examples. Results are saved to `outputs/demo_app/`.

## 7. How the violation logic works (`src/violation_logic.py`)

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

## 8. Limits and next steps

| limitation | next step |
|---|---|
| Small test set (80 images) | Record more video |
| Weak at night | Add night data |
| Few no-helmet boxes | Collect more no-helmet riders |
| Whole-body boxes: the helmet is a small part of the box | Label **heads only**, try the bigger YOLO11s |

Other known limitations:

* Passengers labelled only `passenger` have no helmet status, so a helmetless passenger
  is not flagged. Labelling passenger helmet status would fix this.
* ID switches in crowded scenes: if ByteTrack loses a motorcycle and gives it a new ID
  (long occlusion), it can be flagged twice, and the number of tracked motorcycles is
  higher than the real number. Tuning the tracker is a next step.
* Each ID is flagged once and never un-flagged. A bike seen for only `min_frames` frames
  can be flagged `too_many_riders` because of a few noisy frames, even if its final rider
  estimate (`estimated_riders` in the CSV) is within the limit. Compare `riders_at_flag`
  and `estimated_riders` in the CSV to spot this.
* A person detected twice (e.g. full body + upper body, same class) can inflate the rider
  count. This was seen with the COCO model in `coco_only` mode.
* The system has not yet been checked on a real Phnom Penh video with violations counted
  by hand; that is the next evaluation step.
