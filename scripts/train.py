"""Step 2 - Train YOLO11 on the helmet dataset.

Settings come from the train: section of config.yaml; any argument you
pass here overrides it. Runs are saved to <project>/<name>/ with:
  weights/best.pt  (best val mAP)   weights/last.pt  (for resuming)
  results.csv/png  (loss and mAP per epoch)   args.yaml (all settings used)

Usage:
  python scripts/train.py                                  # config defaults
  python scripts/train.py --model yolo11s.pt --imgsz 960   # another experiment
  python scripts/train.py --augment light                  # milder YOLO augmentation
  python scripts/train.py --resume                         # continue an interrupted run
  python scripts/train.py --epochs 1 --fraction 0.05       # quick smoke test on CPU
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import data_yaml_path, load_config, override, pick_device, resolve_path, run_name  # noqa: E402

# ---------------------------------------------------------------------------
# YOLO's own augmentation, applied on the fly during training.
# Our images are ALREADY augmented by Roboflow (flip, rotation, brightness,
# exposure, blur, noise), so stacking strong augmentation on top may hurt.
# Start with 'default'; if results look worse, compare with 'light'/'none'.
# ---------------------------------------------------------------------------
AUGMENT_PRESETS = {
    # empty = keep every Ultralytics default
    # (hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5,
    #  fliplr=0.5, mosaic=1.0, mixup=0.0, close_mosaic=10)
    "default": {},
    "light": {
        "hsv_h": 0.01, "hsv_s": 0.4, "hsv_v": 0.2,   # Roboflow already changed brightness
        "degrees": 0.0,                               # Roboflow already rotated +-10 deg
        "translate": 0.05, "scale": 0.3,
        "fliplr": 0.5,
        "mosaic": 0.5,                                # mosaic on half of the batches
        "mixup": 0.0,
    },
    "none": {
        "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "degrees": 0.0,
        "translate": 0.0, "scale": 0.0, "fliplr": 0.0, "mosaic": 0.0, "mixup": 0.0,
    },
}


def main():
    ap = argparse.ArgumentParser(description="Train YOLO11 (settings from config.yaml, overridable here).")
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="data.yaml (default: from config paths)")
    ap.add_argument("--model", default=None, help="yolo11n.pt or yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=None, help="640 or 960")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--device", default=None, help="0 (GPU) or cpu; default auto")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--project", default=None, help="folder that holds all runs")
    ap.add_argument("--name", default=None, help="run name (default <model>_<imgsz>)")
    ap.add_argument("--augment", dest="augment_preset", choices=list(AUGMENT_PRESETS), default=None)
    ap.add_argument("--fraction", type=float, default=None, help="use only this fraction of train images (quick tests)")
    ap.add_argument("--resume", action="store_true", help="resume <project>/<name>/weights/last.pt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    t = override(cfg["train"], args, ["model", "imgsz", "epochs", "batch", "patience", "device",
                                      "workers", "project", "name", "augment_preset"])
    project = resolve_path(cfg, t["project"])
    name = run_name(t)
    device = pick_device(t["device"])

    from ultralytics import YOLO   # imported here so --help is instant

    if args.resume:
        last = project / name / "weights" / "last.pt"
        if not last.exists():
            sys.exit(f"Cannot resume: {last} does not exist")
        # A FINISHED run has its optimizer state removed (epoch = -1). Ultralytics would
        # then silently start a brand-new training on its demo dataset, so stop here.
        import torch
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        if ckpt.get("epoch", -1) == -1 or ckpt.get("optimizer") is None:
            sys.exit(f"Nothing to resume: run '{name}' already finished. "
                     f"Start a new run (different --name) to train more.")
        print(f"Resuming {last} from epoch {ckpt['epoch'] + 1}")
        # all settings (epochs, data, augmentation ...) are read back from the checkpoint
        YOLO(str(last)).train(resume=True, device=device)
        return

    data = Path(args.data) if args.data else data_yaml_path(cfg)
    if not data.exists():
        sys.exit(f"{data} not found - run scripts/check_dataset.py first")

    aug = dict(AUGMENT_PRESETS[t["augment_preset"]])
    aug.update(t.get("augment_overrides") or {})

    print(f"Training {t['model']} | imgsz {t['imgsz']} | epochs {t['epochs']} | batch {t['batch']} | "
          f"device {device} | augmentation '{t['augment_preset']}' {aug or '(Ultralytics defaults)'}")
    print(f"Data: {data}\nRun folder: {project / name}")

    model = YOLO(t["model"])   # downloads the COCO-pretrained weights the first time
    extra = {"fraction": args.fraction} if args.fraction else {}
    model.train(
        data=str(data),
        imgsz=t["imgsz"],
        epochs=t["epochs"],
        batch=t["batch"],
        patience=t["patience"],
        device=device,
        workers=t["workers"],
        seed=t["seed"],
        project=str(project),
        name=name,
        exist_ok=False,    # never overwrite an old run: Ultralytics adds 2, 3, ... to the name
        plots=True,
        **aug,
        **extra,
    )
    save_dir = Path(model.trainer.save_dir)
    print(f"\nDone. Best weights: {save_dir / 'weights' / 'best.pt'}")
    print(f"Next: python scripts/evaluate.py --weights \"{save_dir / 'weights' / 'best.pt'}\"")


if __name__ == "__main__":
    main()
