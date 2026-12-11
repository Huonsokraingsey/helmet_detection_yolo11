"""Step 4 - Track motorcycles in a video and flag helmet / overloading violations.

For every frame:
  1. detect + track motorcycles with YOLO and the built-in ByteTrack tracker
     (each motorcycle keeps the same ID while it is visible)
  2. detect riders (helmet / no_helmet / passenger boxes)
  3. remove duplicate boxes of one person, then assign each rider to the
     motorcycle they sit on                                (src/violation_logic.py)
  4. update that motorcycle's memory: rider count per frame and number of
     frames with a no-helmet rider; flag the ID ONCE if a rule is broken
Outputs: annotated video, CSV of violations, printed summary and FPS.

The frame loop lives in process_video() so the demo web app
(scripts/demo_app.py) runs exactly the same pipeline as this script.

Modes (--mode):
  own        your trained model detects motorcycles AND riders  (normal use)
  coco_moto  COCO-pretrained yolo11n.pt detects motorcycles, your model the riders
             (for a dataset without a motorcycle class, or to compare detectors)
  coco_only  COCO model for motorcycles and persons - NO helmet information;
             only for testing the pipeline before you have a trained model

Usage:
  python scripts/track_violations.py --video traffic.mp4
  python scripts/track_violations.py --video traffic.mp4 --mode coco_moto --weights runs/x/weights/best.pt
  python scripts/track_violations.py --video traffic.mp4 --mode coco_only --max-frames 150
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (default_weights, display_name, load_config, override, pick_device,  # noqa: E402
                        resolve_path, train_imgsz)
from src.draw import GREEN, RED, WHITE, YELLOW, draw_banner, draw_box  # noqa: E402
from src.violation_logic import (HELMET, NO_HELMET, PASSENGER, PERSON, Rider,  # noqa: E402
                                 ViolationMonitor, assign_riders, merge_duplicate_riders)

STATUS_COLOR = {HELMET: GREEN, NO_HELMET: RED, PASSENGER: YELLOW, PERSON: YELLOW}

# Columns of the violations CSV (also used by the demo app's table)
CSV_COLUMNS = ["motorcycle_id", "reason", "time", "time_s", "first_flagged_frame",
               "riders_at_flag", "estimated_riders", "no_helmet_frames", "frames_seen"]


def fmt_time(seconds):
    m, s = divmod(seconds, 60)
    return f"{int(m):02d}:{s:04.1f}"


def class_ids(model, wanted_names):
    """Class indices of a model whose names are in wanted_names."""
    return [i for i, n in model.names.items() if n in wanted_names]


class Detector:
    """Hides the difference between the three modes.

    __call__(frame, track=True) returns:
      motos  - {track_id: (x1, y1, x2, y2)}
      riders - [Rider, ...]
    With track=False (single images) there is no tracker: motorcycles are
    simply numbered 1, 2, 3, ... in the order YOLO returns them.

    Raises FileNotFoundError / ValueError for a missing or unsuitable model,
    so both the command line and the web app can show a clear message.
    """

    def __init__(self, cfg, t, device):
        from ultralytics import YOLO

        self.t, self.device = t, device
        self.mode = t["mode"]
        roles = cfg["classes"]
        self.imgsz = t["imgsz"] or 640       # null in config = decided below

        if self.mode in ("own", "coco_moto"):
            weights = resolve_path(cfg, t["weights"]) if t["weights"] else default_weights(cfg)
            if not weights.exists():
                raise FileNotFoundError(
                    f"Trained weights not found: {weights}\n"
                    f"Train first, pass --weights, or use --mode coco_only to test the pipeline.")
            self.own = YOLO(str(weights))
            # run the model at the image size it was trained with (e.g. 960)
            self.imgsz = t["imgsz"] or train_imgsz(weights) or 640
            # helmet status of each rider class of YOUR model
            self.status = {}
            for i, n in self.own.names.items():
                if n in roles["no_helmet"]:
                    self.status[i] = NO_HELMET
                elif n in roles["helmet"]:
                    self.status[i] = HELMET
                elif n in roles["rider"]:
                    self.status[i] = PASSENGER
            self.own_moto_ids = class_ids(self.own, roles["motorcycle"])
            if self.mode == "own" and not self.own_moto_ids:
                raise ValueError(f"Model has no motorcycle class {roles['motorcycle']} "
                                 f"(names: {self.own.names}). Use mode coco_moto.")
        if self.mode in ("coco_moto", "coco_only"):
            self.coco = YOLO(t["coco_model"])
            self.coco_moto_id = class_ids(self.coco, ["motorcycle"])[0]
            self.coco_person_id = class_ids(self.coco, ["person"])[0]

    def _run(self, model, frame, classes=None, track=True):
        t = self.t
        if track:
            # persist=True keeps the tracker's memory between frames (needed for IDs).
            # Note: track() only returns boxes that belong to a track.
            return model.track(frame, persist=True, tracker=t["tracker"], conf=t["conf"], iou=t["iou"],
                               imgsz=self.imgsz, device=self.device, classes=classes, verbose=False)[0]
        return model.predict(frame, conf=t["conf"], iou=t["iou"], imgsz=self.imgsz,
                             device=self.device, classes=classes, verbose=False)[0]

    def __call__(self, frame, track=True):
        motos, riders = {}, []

        def add_moto(box, tid):
            if not track:
                tid = len(motos) + 1          # single image: just number the bikes
            if tid is not None:
                motos[tid] = box

        if self.mode == "own":
            res = self._run(self.own, frame, track=track)
            for box, cls, conf, tid in _iter_boxes(res):
                if cls in self.own_moto_ids:
                    add_moto(box, tid)
                elif cls in self.status:
                    riders.append(Rider(box, self.status[cls], conf, self.own.names[cls]))
        else:
            classes = [self.coco_moto_id] if self.mode == "coco_moto" else [self.coco_moto_id, self.coco_person_id]
            res = self._run(self.coco, frame, classes, track=track)
            for box, cls, conf, tid in _iter_boxes(res):
                if cls == self.coco_moto_id:
                    add_moto(box, tid)
                elif cls == self.coco_person_id:                      # coco_only
                    riders.append(Rider(box, PERSON, conf, "person"))
            if self.mode == "coco_moto":                              # riders from your model
                res = self._run(self.own, frame, list(self.status), track=False)
                for box, cls, conf, _ in _iter_boxes(res):
                    riders.append(Rider(box, self.status[cls], conf, self.own.names[cls]))
        return motos, riders


def _iter_boxes(result):
    """Yield (box, class_id, confidence, track_id or None) for one YOLO result."""
    b = result.boxes
    if b is None or len(b) == 0:
        return
    ids = b.id.int().tolist() if b.id is not None else [None] * len(b)
    for xyxy, cls, conf, tid in zip(b.xyxy.tolist(), b.cls.int().tolist(), b.conf.tolist(), ids):
        yield tuple(xyxy), cls, conf, tid


def detect_and_assign(detector, frame, t, track=True):
    """Steps 1-3 for one frame: detect, merge duplicate boxes, assign riders.

    Returns (motos, assigned) with assigned = {motorcycle_id: [Rider, ...]}.
    """
    motos, riders = detector(frame, track=track)
    riders = merge_duplicate_riders(riders, t.get("duplicate_iou", 0.7))
    assigned = assign_riders(motos, riders, t["head_reach"], t["side_margin"],
                             t["min_height_ratio"], t["must_touch"])
    return motos, assigned


def draw_detections(frame, cfg, motos, assigned, bike_labels):
    """Draw the riders that sit on a bike, then the bikes themselves.

    bike_labels: {motorcycle_id: (label_text, is_violation)}
    """
    for rs in assigned.values():
        for r in rs:   # only riders that sit on a bike are drawn
            draw_box(frame, r.box, STATUS_COLOR[r.status], display_name(cfg, r.cls_name), 2)
    for tid, box in motos.items():
        label, flagged = bike_labels[tid]
        draw_box(frame, box, RED if flagged else WHITE, label, 3 if flagged else 2)


def open_video_writer(path, fps, size):
    """OpenCV writer for .mp4 (mp4v codec: plays in VLC / media players)."""
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def process_video(cfg, t, video, out_dir, show=False, log=print, progress=None):
    """Run the full pipeline on one video and write the annotated video + CSV.

    t        - the track: section of the config (with any overrides applied)
    log      - function used for printing (the web app passes its own)
    progress - optional callback(frames_done, frames_total)
    Returns a dict with the output paths, the CSV rows and a summary.
    """
    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(t["device"])

    detector = Detector(cfg, t, device)
    monitor = ViolationMonitor(t["nohelmet_hits"], t["max_riders"], t["min_frames"], t["rider_percentile"])

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {video}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_video = out_dir / f"{video.stem}_{t['mode']}_annotated.mp4"
    writer = open_video_writer(out_video, fps_in, (w, h))

    log(f"Video: {video} ({w}x{h}, {fps_in:.1f} fps, {n_total} frames) | mode={t['mode']} | "
        f"imgsz={detector.imgsz} | device={device}")
    log(f"Rules: after a bike is seen {t['min_frames']} frames, flag if no_helmet in >= {t['nohelmet_hits']} "
        f"frames or riders > {t['max_riders']}\n"
        f"       riders = {t['rider_percentile']:.0f}th percentile of max(passengers + 1, helmet boxes)\n")

    violations = []          # Violation objects, in the order they happened
    frame_idx, t_start, t_detect = 0, time.perf_counter(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok or (t["max_frames"] and frame_idx >= t["max_frames"]):
            break

        t0 = time.perf_counter()
        motos, assigned = detect_and_assign(detector, frame, t, track=True)
        t_detect += time.perf_counter() - t0

        for tid, rs in assigned.items():
            v = monitor.update(tid, frame_idx, rs)
            if v:
                violations.append(v)
                log(f"[{fmt_time(frame_idx / fps_in)}] VIOLATION motorcycle #{tid}: {v.reason} "
                    f"(riders now ~{v.riders_at_flag})")

        # ---------------- drawing ----------------
        labels = {}
        for tid in motos:
            state = monitor.tracks[tid]
            text = f"#{tid} riders:{monitor.estimate_riders(tid)}"
            if state.flagged:
                text += f" {state.reason.upper()}"
            labels[tid] = (text, state.flagged)
        draw_detections(frame, cfg, motos, assigned, labels)
        elapsed = time.perf_counter() - t_start
        draw_banner(frame, [
            f"time {fmt_time(frame_idx / fps_in)}   processing {(frame_idx + 1) / elapsed:.1f} FPS",
            f"motorcycles seen: {len(monitor.tracks)}   violations: {len(violations)}",
        ])
        writer.write(frame)
        if show:
            cv2.imshow("helmet compliance", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_idx += 1
        if progress:
            progress(frame_idx, n_total)
        if frame_idx % 100 == 0:
            log(f"  ...{frame_idx}/{n_total} frames, {frame_idx / (time.perf_counter() - t_start):.1f} FPS")

    cap.release()
    writer.release()
    if show:
        cv2.destroyAllWindows()
    total_time = time.perf_counter() - t_start

    # ---------------- CSV: one row per flagged motorcycle ----------------
    rows = []
    for v in violations:
        s = monitor.tracks[v.track_id]
        # estimated riders uses ALL frames of the track, not just those before the flag
        rows.append([v.track_id, v.reason, fmt_time(v.frame / fps_in), round(v.frame / fps_in, 2), v.frame,
                     v.riders_at_flag, monitor.estimate_riders(v.track_id), s.no_helmet_frames,
                     len(s.rider_counts)])
    csv_path = out_dir / f"{video.stem}_{t['mode']}_violations.csv"
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(CSV_COLUMNS)
        wr.writerows(rows)

    # ---------------- summary ----------------
    reasons = {}
    for v in violations:
        for r in v.reason.split("+"):
            reasons[r] = reasons.get(r, 0) + 1
    summary = {
        "frames": frame_idx,
        "video_seconds": frame_idx / fps_in,
        "unique_motorcycles": len(monitor.tracks),
        "violating_motorcycles": len(violations),
        "reasons": reasons,
        "fps": frame_idx / total_time if total_time > 0 else 0.0,
        "ms_per_frame": 1000 * t_detect / max(frame_idx, 1),
        "device": device,
    }
    log("\n================ SUMMARY ================")
    log(f"Frames processed:       {frame_idx} ({summary['video_seconds']:.1f} s of video)")
    log(f"Motorcycles tracked:    {len(monitor.tracks)} unique IDs")
    log(f"Violating motorcycles:  {len(violations)}  {reasons if reasons else ''}")
    log(f"Processing speed:       {summary['fps']:.1f} FPS overall "
        f"(detection+tracking {summary['ms_per_frame']:.0f} ms/frame) on {device}")
    log(f"Annotated video:        {out_video}")
    log(f"Violations CSV:         {csv_path}")
    if t["mode"] == "coco_only":
        log("NOTE: coco_only mode has no helmet classes - only the rider-count rule can trigger.")
    return {"video": out_video, "csv": csv_path, "rows": rows, "summary": summary}


def main():
    ap = argparse.ArgumentParser(description="Track motorcycles and flag helmet/rider-count violations.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None, help="input video file")
    ap.add_argument("--mode", default=None, choices=["own", "coco_moto", "coco_only"])
    ap.add_argument("--weights", default=None, help="your trained model (default: best.pt of the config run)")
    ap.add_argument("--coco-model", dest="coco_model", default=None)
    ap.add_argument("--tracker", default=None, help="bytetrack.yaml (default) or a custom tracker yaml")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--iou", type=float, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--duplicate-iou", dest="duplicate_iou", type=float, default=None,
                    help="IoU above which a helmet and a no_helmet box are the same person")
    ap.add_argument("--head-reach", dest="head_reach", type=float, default=None,
                    help="how far above the bike riders may be (x bike height)")
    ap.add_argument("--side-margin", dest="side_margin", type=float, default=None)
    ap.add_argument("--min-height-ratio", dest="min_height_ratio", type=float, default=None)
    ap.add_argument("--must-touch", dest="must_touch", type=lambda s: s.lower() in ("1", "true", "yes"),
                    default=None, help="true/false: rider box must overlap the bike box")
    ap.add_argument("--nohelmet-hits", dest="nohelmet_hits", type=int, default=None,
                    help="frames with a no_helmet rider needed to flag")
    ap.add_argument("--max-riders", dest="max_riders", type=int, default=None)
    ap.add_argument("--min-frames", dest="min_frames", type=int, default=None,
                    help="frames a bike must be seen before it can be flagged")
    ap.add_argument("--percentile", dest="rider_percentile", type=float, default=None)
    ap.add_argument("--max-frames", dest="max_frames", type=int, default=None, help="stop after N frames")
    ap.add_argument("--output-dir", dest="output_dir", default=None)
    ap.add_argument("--show", action="store_true", help="also show the video in a window (not in Colab)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    t = override(cfg["track"], args, ["video", "mode", "weights", "coco_model", "tracker", "imgsz", "conf", "iou",
                                      "device", "duplicate_iou", "head_reach", "side_margin", "min_height_ratio",
                                      "must_touch", "nohelmet_hits", "max_riders", "min_frames",
                                      "rider_percentile", "max_frames", "output_dir"])
    if not t["video"]:
        sys.exit("No video given: use --video path/to/video.mp4 (or set track.video in config.yaml)")
    try:
        process_video(cfg, t, resolve_path(cfg, t["video"]), resolve_path(cfg, t["output_dir"]), show=args.show)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
