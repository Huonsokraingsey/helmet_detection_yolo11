"""Step 3 - Evaluate trained model(s) on the val or test split.

Reports mAP50, mAP50-95 and per-class precision/recall (no_helmet recall
is highlighted: it is the share of riders WITHOUT a helmet that the model
actually finds - missing them means missing violations). Saves the
confusion matrix (also at the demo confidence, *_conf25.png), PR curves
and sample prediction images.

Usage:
  python scripts/evaluate.py                               # best.pt of the config run, test split
  python scripts/evaluate.py --weights path/to/best.pt --split val
  python scripts/evaluate.py --compare runs/yolo11n_640 runs/yolo11s_960
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (data_yaml_path, default_weights, display_name, load_config,  # noqa: E402
                           override, pick_device, resolve_path, train_imgsz)
from src.draw import write_image  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def weights_from(path):
    """Accept either a .pt file or a run folder (-> run/weights/best.pt)."""
    p = Path(path)
    return p if p.suffix == ".pt" else p / "weights" / "best.pt"


def run_label(weights):
    """Readable name for a model: its run folder name, e.g. 'yolo11n_640'."""
    if weights.parent.name != "weights":
        return weights.stem
    run = weights.parent.parent.name
    return run if weights.stem == "best" else f"{run}/{weights.stem}"   # e.g. 'yolo11n_640/last'


def evaluate_one(cfg, weights, e, data, device, out_root):
    from ultralytics import YOLO

    imgsz = e["imgsz"] or train_imgsz(weights) or 640
    label = run_label(weights)
    print(f"\n##### Evaluating {label}  ({weights})  split={e['split']}  imgsz={imgsz}")
    model = YOLO(str(weights))
    m = model.val(data=str(data), split=e["split"], imgsz=imgsz, conf=e["conf"], iou=e["iou"],
                  device=device, plots=True, project=str(out_root), name=f"{label.replace('/', '_')}_{e['split']}",
                  exist_ok=True, verbose=False)
    save_dir = Path(m.save_dir)
    names = m.names
    no_helmet_names = set(cfg["classes"]["no_helmet"])

    # ---- per-class table ----
    # P and R are measured at the confidence that gives the best F1 score
    rows = []
    for i, c in enumerate(m.box.ap_class_index):
        rows.append({"class": display_name(cfg, names[int(c)]), "raw_name": names[int(c)],
                     "precision": float(m.box.p[i]), "recall": float(m.box.r[i]),
                     "mAP50": float(m.box.ap50[i]), "mAP50-95": float(m.box.ap[i])})
    print(f"\n{'class':<14}{'precision':>10}{'recall':>9}{'mAP50':>8}{'mAP50-95':>10}")
    for r in rows:
        flag = "   <== no_helmet recall: share of helmetless riders found" if r["raw_name"] in no_helmet_names else ""
        print(f"{r['class']:<14}{r['precision']:>10.3f}{r['recall']:>9.3f}{r['mAP50']:>8.3f}{r['mAP50-95']:>10.3f}{flag}")
    summary = {"run": label, "weights": str(weights), "split": e["split"], "imgsz": imgsz,
               "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
               "precision": float(m.box.mp), "recall": float(m.box.mr),
               "inference_ms": float(m.speed["inference"]),   # per image, on this device
               "per_class": rows}
    nh = [r for r in rows if r["raw_name"] in no_helmet_names]
    if nh:
        summary["no_helmet_precision"], summary["no_helmet_recall"] = nh[0]["precision"], nh[0]["recall"]
    print(f"{'ALL':<14}{summary['precision']:>10.3f}{summary['recall']:>9.3f}"
          f"{summary['mAP50']:>8.3f}{summary['mAP50-95']:>10.3f}")

    # ---- confusion matrix at the confidence used in the demo ----
    # The val() above needs conf=0.001 to compute mAP, but then its confusion matrix
    # counts thousands of near-zero-confidence boxes as false alarms. So we compute the
    # matrix again at cm_conf (0.25 = the tracking threshold) and save it next to the others.
    cm_conf = e.get("cm_conf", 0.25)
    tag = f"conf{round(cm_conf * 100):02d}"               # e.g. 'conf25'
    cm = model.val(data=str(data), split=e["split"], imgsz=imgsz, conf=cm_conf, iou=e["iou"], device=device,
                   plots=True, project=str(save_dir), name=tag, exist_ok=True, verbose=False)
    for f in ["confusion_matrix.png", "confusion_matrix_normalized.png"]:
        shutil.move(str(Path(cm.save_dir) / f), str(save_dir / f.replace(".png", f"_{tag}.png")))
    shutil.rmtree(cm.save_dir, ignore_errors=True)        # the other plots of that run are not needed
    summary["confusion_matrix"] = {
        "conf": cm_conf, "rows": "predicted", "columns": "true",
        "classes": [display_name(cfg, names[i]) for i in sorted(names)] + ["background"],
        "matrix": cm.confusion_matrix.matrix.astype(int).tolist(),
    }
    print(f"Confusion matrix at conf {cm_conf}: confusion_matrix_{tag}.png")
    (save_dir / "metrics.json").write_text(json.dumps(summary, indent=2))

    # ---- sample predictions ----
    split_dir = _split_images_dir(data, e["split"])
    if split_dir and e["num_samples"] > 0:
        imgs = sorted(p for p in split_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        step = max(1, len(imgs) // e["num_samples"])
        for p in imgs[::step][: e["num_samples"]]:   # evenly spread, same images every time
            res = model.predict(str(p), imgsz=imgsz, conf=e["sample_conf"], device=device, verbose=False)[0]
            write_image(save_dir / "samples" / p.name, res.plot())
    print(f"Saved confusion matrix, curves, samples and metrics.json to {save_dir}")
    summary["save_dir"] = str(save_dir)   # where the plots are (used by the notebook)
    return summary


def _split_images_dir(data, split):
    d = yaml.safe_load(Path(data).read_text(encoding="utf-8"))
    p = d.get(split)
    if not p:
        return None
    p = Path(p)
    if not p.is_absolute():
        p = Path(d.get("path", Path(data).parent)) / p
    return p if p.is_dir() else None


def main():
    ap = argparse.ArgumentParser(description="Evaluate one model, or compare several runs.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--weights", default=None, help="best.pt or a run folder (default: config train run)")
    ap.add_argument("--compare", nargs="+", default=None, metavar="RUN",
                    help="several run folders or .pt files -> one comparison table")
    ap.add_argument("--data", default=None, help="data.yaml (default: from config)")
    ap.add_argument("--split", default=None, choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=None, help="default: the run's training imgsz")
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--iou", type=float, default=None)
    ap.add_argument("--num-samples", dest="num_samples", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--output-dir", dest="output_dir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    e = override(cfg["evaluate"], args, ["weights", "split", "imgsz", "conf", "iou", "num_samples", "output_dir"])
    data = Path(args.data) if args.data else data_yaml_path(cfg)
    out_root = resolve_path(cfg, e["output_dir"])
    device = pick_device(args.device if args.device is not None else cfg["train"]["device"])

    if args.compare:
        targets = [weights_from(p) for p in args.compare]
    else:
        targets = [weights_from(e["weights"]) if e["weights"] else default_weights(cfg)]
    for w in targets:
        if not w.exists():
            sys.exit(f"Weights not found: {w}")

    results = [evaluate_one(cfg, w, e, data, device, out_root) for w in targets]

    if len(results) > 1:
        cols = ["run", "imgsz", "mAP50", "mAP50-95", "precision", "recall", "no_helmet_precision", "no_helmet_recall",
                "inference_ms"]
        print(f"\n===== Comparison on the {e['split']} split =====")
        print(f"{'run':<22}{'imgsz':>6}{'mAP50':>8}{'mAP50-95':>10}{'P':>7}{'R':>7}{'noH P':>8}{'noH R':>8}{'ms/img':>8}")
        for r in results:
            print(f"{r['run']:<22}{r['imgsz']:>6}{r['mAP50']:>8.3f}{r['mAP50-95']:>10.3f}{r['precision']:>7.3f}"
                  f"{r['recall']:>7.3f}{r.get('no_helmet_precision', 0):>8.3f}{r.get('no_helmet_recall', 0):>8.3f}"
                  f"{r['inference_ms']:>8.1f}")
        out_root.mkdir(parents=True, exist_ok=True)
        csv_path = out_root / f"compare_{e['split']}.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(results)
        print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()
