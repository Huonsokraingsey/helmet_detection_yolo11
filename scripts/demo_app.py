"""Local demo web app: upload an image or a video and see the violations.

Run:
  python scripts/demo_app.py                # then open http://127.0.0.1:7860
  python scripts/demo_app.py --config other.yaml --port 7861

Tabs:
  * Live demo         - Image: YOLO detection -> merge duplicate helmet/no_helmet
                        boxes -> assign riders to motorcycles -> FRAME-BASED rules
                        (one still image has no tracking, so min_frames /
                        nohelmet_hits do not apply).
                        Video: the full pipeline of scripts/track_violations.py
                        (YOLO + ByteTrack + duplicate merge + rider assignment +
                        ViolationMonitor).
  * Training results  - comparison of the trained runs + report figures.
  * How it works      - the pipeline and the violation rules in plain words.
No new detection logic: everything is reused from track_violations.py and
src/violation_logic.py. Defaults come from config.yaml (track: and demo_app:).
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (checkpoint_train_args, load_config, pick_device,  # noqa: E402
                        resolve_path)
from src.draw import draw_banner, read_image, write_image  # noqa: E402
from src.violation_logic import (HELMET, NO_HELMET, PASSENGER, count_riders,  # noqa: E402
                                 frame_violation)

# track_violations.py lives next to this file; import its pipeline pieces
sys.path.insert(0, str(Path(__file__).resolve().parent))
from track_violations import (CSV_COLUMNS, Detector, detect_and_assign,  # noqa: E402
                              draw_detections, process_video)

IMAGE_COLUMNS = ["motorcycle", "riders_in_frame", "helmet_count", "no_helmet_count",
                 "passenger_count", "violation_reason"]
MODES = ["own", "coco_moto", "coco_only"]
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# Finding the trained models
# ---------------------------------------------------------------------------
def find_weights(cfg):
    """All trained models as (label, path) pairs, the demo model first.

    Looks in models/*.pt (weights committed for the demo) and
    <train.project>/<run>/weights/best.pt (local training runs).
    "First" = demo_app.weights (yolo11n_960 in our report).
    """
    runs_dir = resolve_path(cfg, cfg["train"]["project"])
    models_dir = resolve_path(cfg, "models")
    found = sorted(runs_dir.glob("*/weights/best.pt")) if runs_dir.exists() else []
    found += sorted(models_dir.glob("*.pt")) if models_dir.exists() else []
    preferred = resolve_path(cfg, cfg["demo_app"]["weights"])
    found.sort(key=lambda p: p.resolve() != preferred)     # False sorts first
    return [(model_label(p, p.resolve() == preferred), str(p)) for p in found]


def model_label(path, is_default=False):
    """e.g. 'yolo11n_960 (960 px) - models/best.pt', name read from the checkpoint."""
    args = checkpoint_train_args(path)
    name = args.get("name") or Path(path).parent.parent.name
    size = f" ({args['imgsz']} px)" if args.get("imgsz") else ""
    short = "/".join(Path(path).parts[-2:])
    return f"{name}{size} - {short}" + ("  [final model]" if is_default else "")


def model_name(t):
    """Run name of the model used (read from the checkpoint), for the result summaries."""
    if not t.get("weights") or t["mode"] == "coco_only":
        return t["coco_model"]
    return checkpoint_train_args(t["weights"]).get("name") or Path(t["weights"]).name


def device_text():
    import torch

    if torch.cuda.is_available():
        return f"GPU ({torch.cuda.get_device_name(0)})"
    return "CPU (no CUDA build of PyTorch / no GPU found: expect about 5 FPS on video)"


# ---------------------------------------------------------------------------
# Settings from the UI -> a copy of the track: config section
# ---------------------------------------------------------------------------
def make_settings(cfg, weights, mode, conf, max_riders, nohelmet_hits, min_frames, duplicate_iou,
                  max_frames=0):
    """Start from config.yaml's track: section and apply the UI values."""
    t = dict(cfg["track"])
    t.update(mode=mode, conf=float(conf), max_riders=int(max_riders), nohelmet_hits=int(nohelmet_hits),
             min_frames=int(min_frames), duplicate_iou=float(duplicate_iou),
             max_frames=int(max_frames) or None)               # 0 = whole video
    weights = (weights or "").strip().strip('"')      # Windows "Copy as path" adds quotes
    if mode in ("own", "coco_moto"):
        if not weights:
            raise ValueError("No trained model selected. Put best.pt in models/ (git pull) or runs/<run>/weights/ "
                             "and press Refresh models, or choose mode 'coco_only'.")
        path = resolve_path(cfg, weights)
        if not path.exists():
            raise FileNotFoundError(f"Weights not found: {path}\n"
                                    f"Fix the path, or choose mode 'coco_only' to test without a trained model.")
        t["weights"] = str(path)
    return t


# ---------------------------------------------------------------------------
# Image: frame-based check
# ---------------------------------------------------------------------------
def run_image(cfg, t, image_path, out_dir):
    """Detect, merge duplicates, assign riders and apply the frame-based rules."""
    if Path(image_path).suffix.lower() not in IMAGE_TYPES:
        raise ValueError(f"Unsupported image type '{Path(image_path).suffix}' (iPhone .HEIC photos must be "
                         f"converted to .jpg first).")
    img = read_image(image_path)
    if img is None:
        raise ValueError(f"Cannot read the image: {image_path}")
    t0 = time.perf_counter()
    detector = Detector(cfg, t, pick_device(t["device"]))
    motos, assigned = detect_and_assign(detector, img, t, track=False)

    rows, labels = [], {}
    for idx, riders in assigned.items():
        reason = frame_violation(riders, t["max_riders"])
        n = count_riders(riders)
        rows.append([idx, n,
                     sum(r.status == HELMET for r in riders),
                     sum(r.status == NO_HELMET for r in riders),
                     sum(r.status == PASSENGER for r in riders),
                     reason or "-"])
        labels[idx] = (f"#{idx} riders:{n}" + (f" {reason.upper()}" if reason else ""), bool(reason))
    draw_detections(img, cfg, motos, assigned, labels)
    n_bad = sum(1 for r in rows if r[-1] != "-")
    draw_banner(img, [f"frame-based check   motorcycles: {len(motos)}   violations: {n_bad}"])

    out_path = Path(out_dir) / f"{Path(image_path).stem}_{t['mode']}_annotated.jpg"
    write_image(out_path, img)
    summary = (f"### Frame-based result (single image, no tracking)\n"
               f"- Model: `{model_name(t)}` "
               f"at {detector.imgsz} px, mode `{t['mode']}`\n"
               f"- Motorcycles found: **{len(motos)}**\n"
               f"- Motorcycles with a violation: **{n_bad}**\n"
               f"- Rules used: a `no_helmet` rider on the bike, or riders > **{t['max_riders']}** "
               f"(min_frames and nohelmet_hits only apply to video)\n"
               f"- Time: {time.perf_counter() - t0:.1f} s (includes loading the model)")
    if t["mode"] == "coco_only":
        summary += "\n- Note: coco_only has no helmet classes, so only the rider-count rule can trigger."
    return str(out_path), rows, summary


# ---------------------------------------------------------------------------
# Video: the full tracking pipeline
# ---------------------------------------------------------------------------
def to_browser_mp4(path):
    """Re-encode OpenCV's mp4v video to H.264 so it plays inside the browser.

    Uses the ffmpeg binary shipped with the imageio-ffmpeg package. If that
    is not installed, the original file is returned (still downloadable).
    """
    try:
        import imageio_ffmpeg
    except ImportError:
        return path, False
    out = path.with_name(path.stem + "_h264.mp4")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(path),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    if subprocess.run(cmd).returncode != 0 or not out.exists():
        return path, False
    return out, True


def run_video(cfg, t, video_path, out_dir, progress):
    lines = []          # log lines from the pipeline (shown in the terminal too)

    def log(msg):
        print(msg)
        lines.append(msg)

    def on_progress(done, total):
        total = min(total, t["max_frames"]) if t["max_frames"] else total
        if total:
            progress(min(done / total, 1.0), desc=f"frame {done}/{total}")

    result = process_video(cfg, t, video_path, out_dir, log=log, progress=on_progress)
    playable, ok = to_browser_mp4(result["video"])
    s = result["summary"]
    reasons = ", ".join(f"{k}: {v}" for k, v in s["reasons"].items()) or "none"
    summary = (f"### Video result (tracking, {s['frames']} frames = {s['video_seconds']:.1f} s)\n"
               f"- Model: `{model_name(t)}`, mode `{t['mode']}`\n"
               f"- Processing speed: **{s['fps']:.1f} FPS** on {s['device']} "
               f"({s['ms_per_frame']:.0f} ms/frame for detection + tracking)\n"
               f"- Unique motorcycles: **{s['unique_motorcycles']}**\n"
               f"- Violating motorcycles: **{s['violating_motorcycles']}** ({reasons})\n"
               f"- Rules: seen >= {t['min_frames']} frames, then no_helmet in >= {t['nohelmet_hits']} frames "
               f"or riders > {t['max_riders']}")
    if t["max_frames"]:
        summary += f"\n- Only the first {t['max_frames']} frames were processed (frame limit; 0 = whole video)."
    if not ok:
        summary += ("\n- Note: could not convert the video for the browser "
                    "(`pip install imageio-ffmpeg`); download it with the file box instead.")
    if t["mode"] == "coco_only":
        summary += "\n- Note: coco_only has no helmet classes, so only the rider-count rule can trigger."
    return str(playable), result["rows"], [str(result["csv"]), str(result["video"])], summary


# ---------------------------------------------------------------------------
# Training results tab
# ---------------------------------------------------------------------------
# Final numbers from REPORT_NOTES.md section 4.1 / 4.6 (GPU, test split).
# Used when outputs/eval/compare_test.csv is not on this computer.
REPORT_TABLE = """
| Run | Test mAP50 | Test mAP50-95 | Precision | Recall | **no_helmet recall** | no_helmet precision | Val mAP50 | Pipeline FPS (RTX 4060) |
|---|---|---|---|---|---|---|---|---|
| yolo11n_640 | 0.381 | 0.220 | 0.432 | 0.451 | 0.386 | 0.380 | 0.486 | 57.7-58.7 |
| **yolo11n_960 (final)** | **0.417** | **0.228** | **0.492** | **0.477** | **0.418** | **0.414** | **0.524** | 49.5-51.3 |

**Per class, yolo11n_960 on test** (precision / recall / mAP50): motorcycle 0.737 / 0.829 / **0.835**,
passenger 0.409 / 0.278 / 0.237, helmet 0.410 / 0.385 / 0.280, no_helmet 0.414 / 0.418 / 0.316.
"""


def results_markdown(cfg):
    """Run comparison table: the CSV written by evaluate.py if present, else the report numbers."""
    eval_dir = resolve_path(cfg, cfg["evaluate"]["output_dir"])
    csv_path = eval_dir / "compare_test.csv"
    text = ("## Why yolo11n_960 is the demo model\n"
            "Two YOLO11-nano models were fine-tuned from COCO weights on our leak-free Phnom Penh dataset "
            "(643 train / 80 val / 80 test original photos, 4 classes). The **960 px** model wins on every "
            "accuracy metric, most importantly **no_helmet recall** (a missed violation is worse than a false "
            "alarm), and still runs in real time (~50 FPS on an RTX 4060).\n\n")
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            rows = list(csv.reader(f))
        if rows:
            text += f"**From `{csv_path.name}` (evaluate.py output):**\n\n"
            text += "| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]) + "\n"
            text += "".join("| " + " | ".join(r) + " |\n" for r in rows[1:]) + "\n"
    text += "**Final results (from the report):**\n" + REPORT_TABLE
    text += ("\n*Val and test have only 80 images each (one video each plus stills), so the numbers carry "
             "noticeable uncertainty (about ±0.03 on per-class recall).*")
    return text


def load_figures(cfg):
    """(image path, caption) for every figure listed in <figures_dir>/CAPTIONS.md."""
    fig_dir = resolve_path(cfg, cfg["demo_app"].get("figures_dir") or "report_figures")
    captions_file = fig_dir / "CAPTIONS.md"
    items = []
    if captions_file.exists():
        for line in captions_file.read_text(encoding="utf-8").splitlines():
            # lines look like: - `fig04_val_map_curves.png`: Validation mAP50-95 ...
            if line.startswith("- `") and "`:" in line:
                name, caption = line[3:].split("`:", 1)
                if (fig_dir / name).exists():
                    items.append((str(fig_dir / name), f"{name.split('_')[0]}: {caption.strip()}"))
    return items


HOW_IT_WORKS = """
## Pipeline
1. **Detect** (YOLO11, our model): `motorcycle`, `passenger`, `helmet` (with_helmet), `no_helmet` (without_helmet).
   Boxes cover the **whole body** of a rider, not only the head.
2. **Track** (ByteTrack): every motorcycle keeps the same ID across frames.
3. **Merge duplicates**: a helmet and a no_helmet box on the same person (IoU >= `duplicate_iou`) -> keep the more confident one.
4. **Assign riders to bikes**: a rider belongs to a motorcycle when its centre is inside the bike box extended
   **upward** (head reach) and sideways, it is tall enough (not a rider of a bike further back) and it touches the bike.
5. **Count riders** per frame = `max(passengers + 1, helmet + no_helmet boxes)`; over the whole track the estimate is
   the 75th percentile (riders are often hidden in single frames).
6. **Flag once per motorcycle ID** after it was seen `min_frames` frames, if
   - a `no_helmet` box was on it in >= `nohelmet_hits` frames -> **no_helmet**, or
   - the estimated rider count > `max_riders` (2 = driver + one passenger) -> **too_many_riders**.

## Image vs video
- **Image**: no tracking, so the rules are frame-based (any `no_helmet` rider, or too many riders, in this one picture).
- **Video**: full tracking + the frame thresholds above; outputs an annotated video and a violations CSV.

## Modes
- `own`: our trained model for everything (the real demo).
- `coco_moto`: COCO `yolo11n.pt` for motorcycles, our model for riders.
- `coco_only`: COCO motorcycles + persons, **no helmet information** (pipeline test without a trained model).

## Colours
- Motorcycles: **white** = no violation, **thick red** = flagged (label shows ID, estimated riders and the reason).
- Riders: **green** = helmet, **red** = no_helmet, **yellow** = passenger (helmet status unknown).
  Only riders assigned to a motorcycle are drawn.
"""


# ---------------------------------------------------------------------------
# User interface
# ---------------------------------------------------------------------------
def existing(cfg, paths):
    """Config paths that exist on this computer (absolute strings)."""
    out = []
    for p in paths or []:
        p = resolve_path(cfg, p)
        if p.exists():
            out.append(str(p))
    return out


def example_frames(cfg, videos, out_dir):
    """Cut a few clean frames from the example videos to use as example images.

    Frames are saved once in <output_dir>/examples and reused on the next start.
    """
    import cv2

    n = int(cfg["demo_app"].get("example_frames_per_video", 2))
    ex_dir = Path(out_dir) / "examples"
    frames = []
    for video in videos:
        for k in range(n):
            path = ex_dir / f"{Path(video).stem}_frame{k + 1}.jpg"
            if not path.exists():
                cap = cv2.VideoCapture(video)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (k + 1) / (n + 1)))   # evenly spread
                ok, frame = cap.read()
                cap.release()
                if not ok:
                    continue
                write_image(path, frame)
            frames.append(str(path))
    return frames


def build_app(cfg):
    import gradio as gr

    t, d = cfg["track"], cfg["demo_app"]
    out_dir = resolve_path(cfg, d["output_dir"])
    weights_list = find_weights(cfg)
    have_model = bool(weights_list)
    # without trained weights only coco_only can run -> start in that mode
    start_mode = t["mode"] if have_model else "coco_only"

    def run(kind, image, video, weights, mode, conf, max_riders, nohelmet_hits, min_frames, duplicate_iou,
            max_frames, progress=gr.Progress()):
        """Called by the Run Demo button. kind = the input tab that is open."""
        try:
            settings = make_settings(cfg, weights, mode, conf, max_riders, nohelmet_hits, min_frames,
                                     duplicate_iou, max_frames)
            if kind == "image":
                if not image:
                    raise ValueError("No image uploaded: drop an image in the Image tab first (or click an example).")
                img, rows, summary = run_image(cfg, settings, image, out_dir)
                return (gr.update(value=img, visible=True), gr.update(value=None, visible=False),
                        gr.update(value=rows, headers=IMAGE_COLUMNS), None, summary)
            if not video:
                raise ValueError("No video uploaded: drop a video in the Video tab first (or click an example).")
            vid, rows, files, summary = run_video(cfg, settings, video, out_dir, progress)
            return (gr.update(value=None, visible=False), gr.update(value=vid, visible=True),
                    gr.update(value=rows, headers=CSV_COLUMNS), files, summary)
        except (FileNotFoundError, ValueError) as e:
            raise gr.Error(str(e))

    def refresh_models():
        found = find_weights(cfg)
        mode_value = "own" if found else "coco_only"
        return (gr.update(choices=found, value=found[0][1] if found else None),
                gr.update(value=mode_value), model_status(found))

    def model_status(found):
        if found:
            return (f"**Model:** `{found[0][0]}` ({len(found)} trained model(s) found). "
                    f"**Device:** {device_text()}")
        return ("⚠️ **No trained model found** in `models/*.pt` or `runs/*/weights/best.pt`, so the app starts in "
                "`coco_only` mode (motorcycles + persons, no helmet check). Run `git pull` (models/best.pt) and "
                f"press **Refresh models**. **Device:** {device_text()}")

    with gr.Blocks(title="Helmet Compliance Demo") as app:
        gr.Markdown("# 🏍️ Motorcycle Helmet Compliance Detection\n"
                    "YOLO11 + ByteTrack on Phnom Penh traffic: detect motorcycles, check every rider's helmet, "
                    "count riders per motorcycle and flag violations.")
        status = gr.Markdown(model_status(weights_list))

        with gr.Tabs():
            # =================== tab 1: live demo ===================
            with gr.Tab("Live demo"):
                kind = gr.State("image")      # which input tab is open
                with gr.Row():
                    # ---------------- left: input and settings ----------------
                    with gr.Column(scale=1):
                        with gr.Tabs():
                            with gr.Tab("Image") as tab_image:
                                image_in = gr.Image(type="filepath", label="Upload an image")
                                ex_vid = existing(cfg, d.get("example_videos"))
                                ex_img = existing(cfg, d.get("example_images")) + example_frames(cfg, ex_vid,
                                                                                                 out_dir)
                                if ex_img:
                                    gr.Examples(ex_img, inputs=image_in,
                                                label="Example frames from the held-out videos")
                            with gr.Tab("Video") as tab_video:
                                video_in = gr.Video(label="Upload a video")
                                if ex_vid:
                                    gr.Examples(ex_vid, inputs=video_in,
                                                label="Held-out videos (never trained on): IMG_1854 day, "
                                                      "IMG_2030 night")
                                max_frames = gr.Number(value=d.get("video_max_frames", 0), precision=0,
                                                       label="Frame limit (0 = whole video)")
                        tab_image.select(lambda: "image", None, kind)
                        tab_video.select(lambda: "video", None, kind)

                        with gr.Row():
                            weights = gr.Dropdown(weights_list, value=weights_list[0][1] if have_model else None,
                                                  allow_custom_value=True, scale=4,
                                                  label="Trained model (best.pt; you can also paste a path)")
                            refresh = gr.Button("Refresh models", scale=1)
                        mode = gr.Dropdown(MODES, value=start_mode, label="Mode")
                        conf = gr.Slider(0.05, 0.95, value=t["conf"], step=0.05, label="Confidence threshold")
                        with gr.Accordion("Violation rule settings", open=False):
                            with gr.Row():
                                max_riders = gr.Number(value=t["max_riders"], precision=0, label="max_riders")
                                nohelmet_hits = gr.Number(value=t["nohelmet_hits"], precision=0,
                                                          label="nohelmet_hits (video)")
                            with gr.Row():
                                min_frames = gr.Number(value=t["min_frames"], precision=0,
                                                       label="min_frames (video)")
                                duplicate_iou = gr.Slider(0.3, 1.0, value=t.get("duplicate_iou", 0.7), step=0.05,
                                                          label="duplicate_iou")
                        run_btn = gr.Button("Run Demo", variant="primary", size="lg")

                    # ---------------- right: results ----------------
                    with gr.Column(scale=2):
                        image_out = gr.Image(label="Annotated image (frame-based)", visible=True)
                        video_out = gr.Video(label="Annotated video", visible=False)
                        summary = gr.Markdown()
                        table = gr.Dataframe(headers=IMAGE_COLUMNS, label="Results per motorcycle",
                                             interactive=False, wrap=True)
                        files = gr.File(label="Downloads (violations CSV, annotated video)", file_count="multiple")

            # =================== tab 2: training results ===================
            with gr.Tab("Training results"):
                gr.Markdown(results_markdown(cfg))
                figures = load_figures(cfg)
                if figures:
                    gr.Gallery(figures, label="Report figures (click to enlarge)", columns=3, height="auto",
                               object_fit="contain")

            # =================== tab 3: how it works ===================
            with gr.Tab("How it works"):
                gr.Markdown(HOW_IT_WORKS)

        refresh.click(refresh_models, None, [weights, mode, status])
        run_btn.click(run, [kind, image_in, video_in, weights, mode, conf, max_riders, nohelmet_hits,
                            min_frames, duplicate_iou, max_frames],
                      [image_out, video_out, table, files, summary])
    return app


def main():
    ap = argparse.ArgumentParser(description="Local demo web app for helmet compliance detection.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    d = cfg["demo_app"]
    out_dir = resolve_path(cfg, d["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    # keep Gradio's uploaded files next to our outputs (not on a full C: drive)
    tmp = out_dir / "uploads"
    shutil.rmtree(tmp, ignore_errors=True)
    os.environ.setdefault("GRADIO_TEMP_DIR", str(tmp))

    # folders the browser may load files from: outputs, figures and example inputs
    allowed = {str(out_dir), str(resolve_path(cfg, d.get("figures_dir") or "report_figures"))}
    allowed |= {str(Path(p).parent) for p in existing(cfg, d.get("example_images", []) + d.get("example_videos", []))}

    app = build_app(cfg)
    app.queue().launch(server_name=args.host or d["host"], server_port=args.port or d["port"],
                       allowed_paths=sorted(allowed))


if __name__ == "__main__":
    main()
