"""Loading config.yaml and small helpers shared by all scripts.

Rule used everywhere: value from the command line (if given) > value in
config.yaml. Relative paths are resolved against the folder that contains
config.yaml, so the project works no matter where you run it from.
"""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


def load_config(path=None):
    """Read the YAML config and remember where it lives (for relative paths)."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_dir"] = str(path.resolve().parent)
    return cfg


def resolve_path(cfg, p):
    """Turn a (possibly relative) path from the config into an absolute Path."""
    if p is None:
        return None
    p = Path(p).expanduser()
    if not p.is_absolute():
        p = Path(cfg["_config_dir"]) / p
    return p.resolve()


def override(section, args, keys):
    """Copy CLI values into a config section, but only those the user typed.

    argparse arguments default to None, so None means "not given on the
    command line -> keep the config value".
    """
    for key in keys:
        value = getattr(args, key, None)
        if value is not None:
            section[key] = value
    return section


def data_yaml_path(cfg):
    """The data.yaml used for training/evaluation."""
    if cfg["paths"].get("data_yaml"):
        return resolve_path(cfg, cfg["paths"]["data_yaml"])
    return resolve_path(cfg, cfg["paths"]["dataset_dir"]) / "data.yaml"


def run_name(train_cfg):
    """Default run name, e.g. 'yolo11n_640'."""
    if train_cfg.get("name"):
        return train_cfg["name"]
    return f"{Path(train_cfg['model']).stem}_{train_cfg['imgsz']}"


def default_weights(cfg):
    """best.pt of the training run described in the train: section."""
    project = resolve_path(cfg, cfg["train"]["project"])
    return project / run_name(cfg["train"]) / "weights" / "best.pt"


def train_imgsz(weights):
    """imgsz a model was trained with (read from <run>/args.yaml), or None.

    A model works best at the image size it was trained with, so evaluation
    and tracking use this when no imgsz is given.
    """
    args_file = Path(weights).parent.parent / "args.yaml"
    if args_file.exists():
        return yaml.safe_load(args_file.read_text()).get("imgsz")
    # weights copied out of their run folder (e.g. models/best.pt): Ultralytics
    # also stores the training arguments inside the checkpoint itself
    return checkpoint_train_args(weights).get("imgsz")


def checkpoint_train_args(weights):
    """Training arguments saved inside an Ultralytics .pt file ({} if unreadable)."""
    try:
        import torch

        ckpt = torch.load(str(weights), map_location="cpu", weights_only=False)
        return dict(ckpt.get("train_args") or {})
    except Exception:
        return {}


def pick_device(device):
    """null/None in the config -> first GPU if available, otherwise CPU."""
    if device is not None:
        return device
    import torch

    return 0 if torch.cuda.is_available() else "cpu"


def display_name(cfg, name):
    """Friendly name for printing (e.g. 'motocycle' -> 'motorcycle')."""
    return cfg["classes"].get("display_names", {}).get(name, name)
