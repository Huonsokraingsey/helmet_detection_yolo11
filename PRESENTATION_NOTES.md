# Presentation Notes (AIN 320 Final Presentation)

Source basis: `CLAUDE.md`, `REPORT_NOTES.md`, `report_figures/CAPTIONS.md`, `config.yaml`, `README.md`, `src/violation_logic.py`, and `outputs/eval/*` metrics. No numbers invented. Items needing your input are marked `TODO`.

## 1. Introduction (10%)

### Key points
- Problem: motorcycles dominate Cambodian roads; helmet enforcement relies on manual checkpoints that are hard to scale.
- Goal: automate helmet-compliance monitoring from traffic video in Phnom Penh.
- Three objectives (from project spec): vehicle localization (detect/track motorcycles), helmet classification (helmet vs no_helmet per rider), capacity monitoring (count riders per motorcycle).
- Deliverable: a demo on recorded traffic video (no edge deployment).

### Important numbers (meaning)
- 4 detection classes: `motorcycle`, `passenger`, `helmet` (`with_helmet`), `no_helmet` (`without_helmet`) — defines exactly what the model must recognize.
- Violation rule: flag once per motorcycle ID after `min_frames=15`, if `no_helmet` appears in `>= nohelmet_hits=5` frames OR estimated riders `> max_riders=2` (`config.yaml`) — turns noisy frame detections into one decision per vehicle.

### Best supporting figure
- `report_figures/fig13_tracking_demo_frames.png` — shows the end result (IDs, rider count, red violation flags) so the audience sees the goal immediately.

### Say it out loud (simple)
- "In Cambodia, many people ride motorcycles, but checking helmets by hand does not scale. Our project uses computer vision on traffic video to find motorcycles, check if riders wear helmets, count how many riders are on each bike, and flag violations automatically."

## 2. Literature Review (10%)

### Key points
- YOLO11 (Ultralytics) as a one-stage detector: predicts boxes/classes in one pass, good for real-time video.
- Transfer learning: start from COCO-pretrained weights (already knows person/motorcycle) and fine-tune on our 4 classes.
- ByteTrack for multi-object tracking: keeps a stable motorcycle ID across frames (important for "flag once per motorcycle").
- Evaluation metric context: mAP50 / mAP50-95 (COCO-style); project prioritizes no-helmet recall because missing a violator is worse than a false alarm.

### Important numbers (meaning)
- YOLO11n model size: 2.61M parameters, 6.6 GFLOPs at 640 px / 15.0 GFLOPs at 960 px, `best.pt` 5.5 MB (`REPORT_NOTES.md`) — small model chosen for speed.
- ByteTrack settings used: `track_high_thresh 0.25`, `track_low_thresh 0.1`, `track_buffer 30` frames, `match_thresh 0.8` (`config.yaml` / tracker config) — keeps IDs through short occlusions.

### Best supporting figure
- `report_figures/fig13_tracking_demo_frames.png` (tracking result) or `report_figures/fig12_train_batch_mosaic.jpg` (shows YOLO training input style). If you need a method diagram, use the pipeline steps in Methodology (no dedicated literature figure in `report_figures/`).

### Say it out loud (simple)
- "We used YOLO11 because it is fast enough for video and easy to fine-tune. We started from pretrained weights instead of training from scratch. Then we used ByteTrack so the same motorcycle keeps the same ID over time, which lets us make one decision per motorcycle instead of per frame."

## 3. Dataset (15%) — highlight: our own Cambodian dataset (bonus)

### Key points
- **Our own dataset collected on Phnom Penh streets** (iPhone photos/videos; mix of roadside and from inside vehicle). This is not a downloaded public benchmark.
- Labelled and augmented in Roboflow (project `helmet-detection-zwerd`, v1, CC BY 4.0, exported 5 Dec 2026, YOLOv11 format). Images resized/stretched to 960x960.
- 4 classes with project-specific meaning: `motorcycle`, `passenger` (behind driver, helmet status unknown), `with_helmet`, `without_helmet`. Boxes cover whole body (not just head).
- Data-quality issue found and fixed: original Roboflow split leaked frames from the same videos across splits; we re-split by source video/photo group (dHash near-duplicate check) into a new leak-free dataset.
- Honest limitation: val/test are small and each dominated by one video (day vs night), so metrics have uncertainty.

### Important numbers (meaning)
- 803 original photos/frames -> 1,837 images total; 15,725 labeled boxes; 4 classes (`REPORT_NOTES.md`) — real, labeled local dataset.
- Leak-free split: train 1,677 images (643 originals, 12 videos), val 80 (1 video: IMG_1854 + 19 stills), test 80 (1 video: IMG_2030 + 25 stills), 0 leaked sources — prevents inflated scores.
- Original split had leakage: 10 of 14 source videos appeared in more than one split; 8 were in all three splits — why the re-split was necessary.
- Class imbalance (train): motorcycle 6,152 / helmet 4,157 / passenger 2,154 / no_helmet 1,450 (no_helmet 10.4%, helmet:no_helmet 2.9:1) — no_helmet is hardest/rarest.
- Small objects: at 640 px, 26.7% of boxes are small (<32x32); at 960 px, 14.6% — explains why larger input helps.
- Box style: median rider box 2.3-2.6x taller than wide; ~27.6% of passenger boxes also have a helmet/no_helmet box (same person can have two labels) — affects counting logic.

### Best supporting figure
- `report_figures/fig03_labelled_samples.png` (best for showing real Cambodian scenes + labels). Also `fig01_class_distribution.png` (imbalance) and `fig02_small_objects.png` (small riders).

### Say it out loud (simple)
- "We collected our own dataset in Phnom Penh traffic, then labeled and augmented it in Roboflow. It has almost 1,840 images and 15,700 boxes across four classes. We also found a big problem: the original split leaked frames from the same video into train and test. We fixed that by regrouping images by source video/photo, so our evaluation is honest. The dataset is still small and imbalanced, especially for riders without helmets."

## 4. Methodology (15%)

### Key points
- Detector: YOLO11n fine-tuned from COCO-pretrained `yolo11n.pt` for 4 classes (nano model for speed).
- Two input-size experiments: 640 vs 960 (same model). `yolo11s` planned but not trained before deadline (future work).
- Training setup: 100 max epochs, patience 20, batch 16, AdamW (auto), seed 0, RTX 4060 Laptop 8 GB; best checkpoint selected by validation.
- Augmentation: Roboflow already augmented data; YOLO built-in augmentation kept as `default` (mosaic/HSV/scale/flip etc., configurable).
- Tracking + logic pipeline per frame: detect -> ByteTrack ID -> merge duplicate helmet/no_helmet boxes (IoU >= 0.7) -> assign riders to motorcycle (spatial rules) -> update per-ID memory -> flag once.
- Assignment rule (because boxes are whole bodies): rider center must be inside bike box extended upward by `head_reach=0.6*h` and sideways by `side_margin=0.15*w`; rider height >= `0.3*bike_h`; must touch bike box; if multiple bikes qualify, pick horizontally closest.
- Rider counting: per frame `max(passengers + 1, helmet_boxes)`; robust over time = 75th percentile; flag when seen >=15 frames and (`no_helmet` in >=5 frames or riders > 2).

### Important numbers (meaning)
- Training result: yolo11n_640 best epoch 41 / ran 61 epochs (12.2 min); yolo11n_960 best epoch 40 / ran 60 epochs (23.1 min) — early stopping worked.
- Inference speed (test eval, GPU): 7.2 ms/img (640 run in compare) and 8.1 ms/img (960) but noisy on 80 images; full pipeline FPS is the practical metric (see Results/Demo).
- Logic thresholds (`config.yaml`): `duplicate_iou=0.7`, `head_reach=0.6`, `side_margin=0.15`, `min_height_ratio=0.3`, `must_touch=true`, `min_frames=15`, `nohelmet_hits=5`, `max_riders=2`, `rider_percentile=75`.

### Best supporting figure
- `report_figures/fig12_train_batch_mosaic.jpg` (training/augmentation) + `report_figures/fig13_tracking_demo_frames.png` (pipeline output). For the logic, a simple verbal walkthrough is best (no separate logic diagram figure).

### Say it out loud (simple)
- "We fine-tuned a small YOLO11n model on our four classes. During video, YOLO detects objects and ByteTrack gives each motorcycle an ID. Then our own rule-based code assigns each rider to the right motorcycle, counts riders over time, and flags a bike only once when there is enough evidence. We used a 75th percentile for rider count because people are often hidden in some frames."

## 5. Experiments and Results (15%)

### Key points
- Compared input size 640 vs 960 with same model (yolo11n); reported on held-out test split (val used for model selection).
- 960 is better overall, especially for rider classes/small objects; motorcycle detection is already strong.
- Main error mode: missed detections (especially at night/small riders), not helmet/no_helmet confusion.
- System runs in real time on laptop RTX 4060.

### Important numbers (meaning)
- Test (best model yolo11n_960): mAP50 0.417, mAP50-95 0.228, precision 0.492, recall 0.477 (`outputs/eval/yolo11n_960_test/metrics.json`) — overall detection quality on unseen test split.
- Test (yolo11n_640): mAP50 0.381, mAP50-95 0.220, precision 0.432, recall 0.451 (`outputs/eval/compare_test.csv`) — baseline for comparison.
- No-helmet (priority): recall 0.418 / precision 0.414 (960) vs recall 0.386 / precision 0.380 (640) — 960 catches more violators.
- Motorcycle class (960 test): mAP50 0.835, recall 0.829 — vehicle localization works well.
- Confusion matrix at conf 0.25 (960 test): no_helmet correct 24/83 (29%), missed 49/83 (59%), predicted as helmet 5/83 (6%) — misses dominate; confusing helmet/no_helmet is rarer.
- Speed: full pipeline ~49.5-51.3 FPS (960) and ~57.7-58.7 FPS (640) on RTX 4060; ~5.1 FPS on CPU (960, 20-frame check) — real-time on GPU.
- Val->test drop: 960 mAP50 0.524 (val) to 0.417 (test) — mainly day/night domain shift (val mostly day IMG_1854, test mostly night IMG_2030).

### Best supporting figure
- `report_figures/fig06_test_per_class.png` (clear per-class comparison) and `report_figures/fig07_confusion_yolo11n_960_test_conf025.png` (shows misses vs confusion). Also `fig04_val_map_curves.png` for training behavior.

### Say it out loud (simple)
- "Our best model is YOLO11n with 960-pixel input. It got 0.417 mAP50 on the test set and found about 42% of no-helmet riders, which is better than the 640 version. The model is very good at finding motorcycles, but misses some riders, especially in night scenes and small far-away cases. The good news is that most no-helmet mistakes are misses, not calling a no-helmet rider 'helmet'. The full system still runs around 50 frames per second on our laptop GPU."

## 6. Demo (15%)

### Key points
- Use the 960 model (best no-helmet recall) and show the annotated output video plus CSV/terminal summary.
- Explain what the overlay means: motorcycle bounding box + track ID, rider boxes, estimated rider count, red flag + reason when violated.
- Be transparent: tested demo video is a slideshow of still photos (not real traffic video) with no ground truth; real Phnom Penh demo video is TODO.

### Demo command / model / video
- Recommended model: `runs/yolo11n_960/weights/best.pt` (from config: `train` name yolo11n_960, `track.mode: own`).
- Tested demo video (available): `C:/Users/Local-Admin/Desktop/Helmet Detection/data/demo/demo_from_images.mp4` (640x640, 15 fps, 270 frames, slideshow of 6 still photos; different public dataset, no ground truth).
- Command (uses config defaults):
  - `python scripts/track_violations.py`
- Explicit command (recommended for presentation clarity):
  - `python scripts/track_violations.py --video "C:/Users/Local-Admin/Desktop/Helmet Detection/data/demo/demo_from_images.mp4" --weights runs/yolo11n_960/weights/best.pt --mode own`
- Real Phnom Penh demo (TODO for presentation):
  - `python scripts/track_violations.py --video <YOUR_RECORDED_PHNOM_PENH_VIDEO.mp4> --weights runs/yolo11n_960/weights/best.pt --mode own`

### What the audience should notice
- Each motorcycle gets a stable ID (ByteTrack) that stays across frames.
- Rider assignment: rider boxes are linked to the motorcycle they sit on (not pedestrians/background).
- Violation flag appears once per motorcycle ID and shows reason (`no_helmet`, `too_many_riders`, or both).
- Outputs produced: annotated MP4 (`*_own_annotated.mp4`), violations CSV (`*_own_violations.csv`), and printed FPS/summary.

### Important numbers (meaning)
- On tested demo video (960, own mode): 18 unique motorcycle IDs, 7 violating motorcycles, reasons = no_helmet 7, pipeline ~51.3 FPS (RTX 4060) — shows end-to-end system works in real time.
- On same video (640): 19 IDs, 8 violating motorcycles (no_helmet 7, too_many_riders 1), ~58.7 FPS — slightly faster but a bit less stable/more over-count issues.

### Known weaknesses that may show up
- ID switches: the same bike can get a new ID during motion/zoom (demo video showed 18-19 IDs for ~6 photos worth of bikes).
- Crowded scenes can inflate rider count by attaching nearby riders to wrong bike.
- Missed riders in low light / blur / small distant riders (night test performance drops).
- Duplicate helmet/no_helmet predictions on one person can happen; merge rule reduces double-counting but can drop uncertain no-helmet evidence.
- Flag-once design means a second reason later may not be added as a new flag.
- Demo video has no ground truth, so we cannot claim violation precision/recall from it. Real Phnom Penh video + hand-counted violations = `TODO`.

### Best supporting figure
- `report_figures/fig13_tracking_demo_frames.png` (use as backup slide/frame if live demo fails).

### Say it out loud (simple)
- "In the demo, I run our trained 960 model on a video. The system draws boxes, gives each motorcycle an ID, counts riders, and marks a violating bike in red with the reason. This demo runs in real time. I also want to be honest: this test clip is a photo slideshow, not real traffic, so for the real evaluation we still need a recorded Phnom Penh video with hand-counted violations."

## 7. Individual Performance (10%)

### Key points (fill with your actual contribution)
- `TODO (team):` Add each member's name and exact contributions (data collection, labeling, training, evaluation, tracking logic, demo/video, report/slides).
- Suggested evidence to mention (only if true for you): dataset re-split/leakage fix (`scripts/resplit_dataset.py`), dataset check (`scripts/check_dataset.py`), training/evaluation runs (`runs/yolo11n_640`, `runs/yolo11n_960`), violation logic/tests (`src/violation_logic.py`, `tests/test_violation_logic.py`), demo pipeline (`scripts/track_violations.py`).

### Important numbers (meaning)
- Project evidence available in repo: 2 final trained runs (640/960), 26 passing logic tests, 13 report figures, end-to-end demo pipeline — use these as concrete proof of work.
- `TODO:` personal metrics (e.g., "I labeled X images", "I trained X runs", "I wrote X scripts") — not in project files.

### Best supporting figure
- `report_figures/fig04_val_map_curves.png` (training work) or `report_figures/fig13_tracking_demo_frames.png` (system work), depending on who presents.

### Say it out loud (simple)
- "My main contribution was [TODO: your part]. For example, I worked on [TODO], and I can show the result in [figure/script/output]." 

## 8. Individual Q&A (10%)

### Key points
- Answer from project facts; if not measured, say "not measured / TODO" instead of guessing.
- Prioritize safety-critical metric: no-helmet recall.
- Be ready to explain the dataset leakage fix and why test is harder than val.

### Likely questions and short answers (10-15)

1. **Q: Why did you build your own dataset?**
   - A: We needed Phnom Penh traffic scenes and our specific classes/labels. Our dataset was collected on Phnom Penh streets and labeled in Roboflow (803 originals, 1,837 images, 15,725 boxes).

2. **Q: What are the classes and what do they mean?**
   - A: 4 classes: `motorcycle`, `passenger` (behind driver, helmet unknown), `with_helmet`, `without_helmet`. Helmet/passenger boxes cover the whole body, not only the head.

3. **Q: What was wrong with the original split?**
   - A: It leaked video frames across splits: 10 of 14 videos appeared in more than one split (8 in all three), which inflates scores.

4. **Q: How did you fix leakage?**
   - A: We grouped images by source video/original photo and used dHash to merge near-identical images, then re-split by group (80/10/10 by originals). Result: 0 leaked sources.

5. **Q: Why is test performance lower than validation?**
   - A: Domain shift. Val is mostly a daytime video (IMG_1854), test is mostly a night video filmed through a car window (IMG_2030, 28% dark vs 8% val), and class balance differs.

6. **Q: Why use YOLO11n?**
   - A: It is small and fast (2.61M params) and good for real-time video. We fine-tuned COCO-pretrained weights on our 4 classes.

7. **Q: Why compare 640 vs 960?**
   - A: Many riders are small. Small boxes drop from 26.7% (640) to 14.6% (960). The 960 model improved test mAP50 (0.381 -> 0.417) and no-helmet recall (0.386 -> 0.418).

8. **Q: What is your most important metric?**
   - A: No-helmet recall, because missing a real violation is worse than a false alarm. Best model (960) no-helmet recall is 0.418 on test.

9. **Q: Why is no-helmet recall still low?**
   - A: Main issue is missed detections (49/83 missed at conf 0.25), especially night/small/crowded cases. Only 5/83 were confused as helmet.

10. **Q: How do you assign a rider to the correct motorcycle?**
    - A: Rider box center must fall inside the bike box expanded upward/sideways (`head_reach=0.6`, `side_margin=0.15`), rider must be tall enough (`min_height_ratio=0.3`) and touch the bike; if several bikes match, choose the horizontally closest.

11. **Q: How do you count riders when they are occluded?**
    - A: Per frame: `max(passengers + 1, helmet_boxes)`. Over time: 75th percentile across frames, and only judge after 15 frames. This reduces under-counting from occlusion and ignores one-frame spikes.

12. **Q: How does tracking work?**
    - A: ByteTrack (`bytetrack.yaml`) assigns stable IDs to motorcycles across frames (`persist=True`). This lets us aggregate evidence and flag each motorcycle once.

13. **Q: Is the system real-time?**
    - A: Yes on GPU. Full pipeline measured about 49.5-51.3 FPS (960) and 57.7-58.7 FPS (640) on RTX 4060 laptop; CPU was about 5.1 FPS (960, 20-frame check).

14. **Q: What are the main limitations?**
    - A: Small/noisy val/test (80 each), class imbalance (no_helmet rare), day/night domain shift, no passenger helmet labels, ID switches/duplicate-count risks, and no ground-truth violation evaluation on demo video.

15. **Q: What would you do next?**
    - A: Collect more no-helmet/night data, try class-specific confidence threshold for no_helmet, consider head-level labels/second-stage classifier, train larger model (yolo11s), and evaluate on a real Phnom Penh video with hand-counted violations.

## Quick figure map (for slides)

- Dataset: `fig01_class_distribution.png`, `fig02_small_objects.png`, `fig03_labelled_samples.png`
- Training/method: `fig12_train_batch_mosaic.png` (actually `fig12_train_batch_mosaic.jpg`), `fig04_val_map_curves.png`, `fig05_loss_curves_yolo11n_960.png`
- Results: `fig06_test_per_class.png`, `fig07_confusion_yolo11n_960_test_conf025.png`, `fig08_pr_curve_yolo11n_960_test.png`, `fig09_f1_curve_yolo11n_960_test.png`, `fig10a_test_labels.jpg`, `fig10b_test_predictions.jpg`
- Demo: `fig13_tracking_demo_frames.png`

## TODOs to fill before presenting
- Add team member names and exact individual contributions (Section 7).
- Record a real Phnom Penh demo video and report hand-counted violation results (correct/false/missed).
- Add data-collection details if asked (who/when/streets/phone/frame-extraction rate) — not in repo.
- Verify literature citations before naming papers in slides (REPORT_NOTES lists candidates as unverified).
