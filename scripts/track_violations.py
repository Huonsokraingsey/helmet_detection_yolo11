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


def fmt_time(seconds):
    m, s = divmod(seconds, 60)
    return f"{int(m):02d}:{s:04.1f}"


def class_ids(model, wanted_names):
    """Class indices of a model whose names are in wanted_names."""
    return [i for i, n in model.names.items() if n in wanted_names]


class Detector:
    """Hides the difference between the three modes.

    __call__(frame) returns:
      motos  - {track_id: (x1, y1, x2, y2)}
      riders - [Rider, ...]
    """

    def __init__(self, cfg, t, device):
        from ultralytics import YOLO

        self.t, self.device = t, device
        self.mode = t["mode"]
        roles = cfg["classes"]
        self.imgsz = t["imgsz"] or 640       # null in config = decided below

        if self.mode in ("own", "coco_moto"):
            weights = Path(t["weights"]) if t["weights"] else default_weights(cfg)
            if not weights.exists():
                sys.exit(f"Trained weights not found: {weights}\n"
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
                sys.exit(f"Model has no motorcycle class {roles['motorcycle']} (names: {self.own.names}).\n"
                         f"Use --mode coco_moto.")
        if self.mode in ("coco_moto", "coco_only"):
            self.coco = YOLO(t["coco_model"])
            self.coco_moto_id = class_ids(self.coco, ["motorcycle"])[0]
            self.coco_person_id = class_ids(self.coco, ["person"])[0]

    def _track(self, model, frame, classes=None):
        # persist=True keeps the tracker's memory between frames (needed for IDs).
        # Note: track() only returns boxes that belong to a track.
        t = self.t
        return model.track(frame, persist=True, tracker=t["tracker"], conf=t["conf"], iou=t["iou"],
                           imgsz=self.imgsz, device=self.device, classes=classes, verbose=False)[0]

    def __call__(self, frame):
        motos, riders = {}, []
        if self.mode == "own":
            res = self._track(self.own, frame)
            for box, cls, conf, tid in _iter_boxes(res):
                if cls in self.own_moto_ids:
                    if tid is not None:
                        motos[tid] = box
                elif cls in self.status:
                    riders.append(Rider(box, self.status[cls], conf, self.own.names[cls]))
        else:
            classes = [self.coco_moto_id] if self.mode == "coco_moto" else [self.coco_moto_id, self.coco_person_id]
            res = self._track(self.coco, frame, classes)
            for box, cls, conf, tid in _iter_boxes(res):
                if cls == self.coco_moto_id and tid is not None:
                    motos[tid] = box
                elif cls == self.coco_person_id:                      # coco_only
                    riders.append(Rider(box, PERSON, conf, "person"))
            if self.mode == "coco_moto":                              # riders from your model
                res = self.own.predict(frame, conf=self.t["conf"], iou=self.t["iou"], imgsz=self.imgsz,
                                       device=self.device, classes=list(self.status), verbose=False)[0]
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
                                      "device", "duplicate_iou", "head_reach", "side_margin", "min_height_ratio", "must_touch",
                                      "nohelmet_hits", "max_riders", "min_frames",
                                      "rider_percentile", "max_frames", "output_dir"])
    if not t["video"]:
        sys.exit("No video given: use --video path/to/video.mp4 (or set track.video in config.yaml)")
    video = resolve_path(cfg, t["video"])
    out_dir = resolve_path(cfg, t["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(t["device"])

    detector = Detector(cfg, t, device)
    monitor = ViolationMonitor(t["nohelmet_hits"], t["max_riders"], t["min_frames"], t["rider_percentile"])

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Cannot open video {video}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_video = out_dir / f"{video.stem}_{t['mode']}_annotated.mp4"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    print(f"Video: {video} ({w}x{h}, {fps_in:.1f} fps, {n_total} frames) | mode={t['mode']} | imgsz={detector.imgsz} | device={device}")
    print(f"Rules: after a bike is seen {t['min_frames']} frames, flag if no_helmet in >= {t['nohelmet_hits']} "
          f"frames or riders > {t['max_riders']}\n"
          f"       riders = {t['rider_percentile']:.0f}th percentile of max(passengers + 1, helmet boxes)\n")

    violations = []          # Violation objects, in the order they happened
    frame_idx, t_start, t_detect = 0, time.perf_counter(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok or (t["max_frames"] and frame_idx >= t["max_frames"]):
            break

        t0 = time.perf_counter()
        motos, riders = detector(frame)
        t_detect += time.perf_counter() - t0
        # one helmet-status box per person (the model may give helmet AND no_helmet to one rider)
        riders = merge_duplicate_riders(riders, t["duplicate_iou"])

        assigned = assign_riders(motos, riders, t["head_reach"], t["side_margin"],
                                 t["min_height_ratio"], t["must_touch"])
        for tid, rs in assigned.items():
            v = monitor.update(tid, frame_idx, rs)
            if v:
                violations.append(v)
                print(f"[{fmt_time(frame_idx / fps_in)}] VIOLATION motorcycle #{tid}: {v.reason} "
                      f"(riders now ~{v.riders_at_flag})")

        # ---------------- drawing ----------------
        on_a_bike = {id(r) for rs in assigned.values() for r in rs}
        for r in riders:
            if id(r) in on_a_bike:      # only draw riders that sit on a tracked bike
                draw_box(frame, r.box, STATUS_COLOR[r.status], display_name(cfg, r.cls_name), 2)
        for tid, box in motos.items():
            state = monitor.tracks[tid]
            label = f"#{tid} riders:{monitor.estimate_riders(tid)}"
            if state.flagged:
                label += f" {state.reason.upper()}"
            draw_box(frame, box, RED if state.flagged else WHITE, label, 3 if state.flagged else 2)
        elapsed = time.perf_counter() - t_start
        draw_banner(frame, [
            f"time {fmt_time(frame_idx / fps_in)}   processing {(frame_idx + 1) / elapsed:.1f} FPS",
            f"motorcycles seen: {len(monitor.tracks)}   violations: {len(violations)}",
        ])
        writer.write(frame)
        if args.show:
            cv2.imshow("helmet compliance", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  ...{frame_idx}/{n_total} frames, {frame_idx / (time.perf_counter() - t_start):.1f} FPS")

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()
    total_time = time.perf_counter() - t_start

    # ---------------- CSV: one row per flagged motorcycle ----------------
    csv_path = out_dir / f"{video.stem}_{t['mode']}_violations.csv"
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["motorcycle_id", "reason", "time", "time_s", "first_flagged_frame",
                     "riders_at_flag", "estimated_riders", "no_helmet_frames", "frames_seen"])
        for v in violations:
            s = monitor.tracks[v.track_id]
            # estimated riders uses ALL frames of the track, not just those before the flag
            wr.writerow([v.track_id, v.reason, fmt_time(v.frame / fps_in), round(v.frame / fps_in, 2), v.frame,
                         v.riders_at_flag, monitor.estimate_riders(v.track_id), s.no_helmet_frames, len(s.rider_counts)])

    # ---------------- summary ----------------
    reasons = {}
    for v in violations:
        for r in v.reason.split("+"):
            reasons[r] = reasons.get(r, 0) + 1
    print("\n================ SUMMARY ================")
    print(f"Frames processed:       {frame_idx} ({frame_idx / fps_in:.1f} s of video)")
    print(f"Motorcycles tracked:    {len(monitor.tracks)} unique IDs")
    print(f"Violating motorcycles:  {len(violations)}  {reasons if reasons else ''}")
    print(f"Processing speed:       {frame_idx / total_time:.1f} FPS overall "
          f"(detection+tracking {1000 * t_detect / max(frame_idx, 1):.0f} ms/frame) on {device}")
    print(f"Annotated video:        {out_video}")
    print(f"Violations CSV:         {csv_path}")
    if t["mode"] == "coco_only":
        print("NOTE: coco_only mode has no helmet classes - only the rider-count rule can trigger.")


if __name__ == "__main__":
    main()
