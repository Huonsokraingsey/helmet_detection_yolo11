"""Step 1 - Check the dataset before training.

What it does:
  1. prints the classes, images per split, boxes per class, empty label files
     and broken labels
  2. checks for DATA LEAKAGE between train / val / test:
       a) by name: Roboflow names augmented copies "<original>.rf.<hash>.jpg"
          and video frames "<video>_mp4-0009_jpg...", so every image can be
          traced to its source photo/video (src/groups.py).
          A source that appears in two splits = leakage.
       b) by content (optional): a tiny image fingerprint (difference hash)
          finds near-identical photos with different names, e.g. burst photos
          IMG_1773 / IMG_1775 of the same scene.
  3. tests the rider-to-motorcycle assignment rule on the ground-truth labels
     (helps you choose head_reach / min_height_ratio in config.yaml)
  4. saves a few images with their labels drawn, to check by eye
  5. rewrites data.yaml with ABSOLUTE paths (original kept as data.roboflow.yaml)

Usage:
  python scripts/check_dataset.py
  python scripts/check_dataset.py --dataset-dir /content/dataset   # in Colab
"""
import argparse
import csv
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # find the src/ package
from src.config import display_name, load_config, resolve_path  # noqa: E402
from src.groups import dhash_bits, source_group  # noqa: E402
from src.draw import CLASS_COLORS, draw_box, read_image, write_image  # noqa: E402
from src.violation_logic import HELMET, NO_HELMET, PASSENGER, Rider, assign_riders, count_riders  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ["train", "val", "test"]
# folder names Roboflow / Ultralytics commonly use for each split
FOLDER_NAMES = {"train": ["train"], "val": ["valid", "val"], "test": ["test"]}


class Report:
    """Prints a line AND keeps it, so the whole report is also saved to a file."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)

    def save(self, path):
        Path(path).write_text("\n".join(self.lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Finding the folders
# ---------------------------------------------------------------------------
def find_images_dir(dataset_dir, value, split):
    """Locate a split's images folder.

    Roboflow writes paths like '../train/images', which are not really
    relative to data.yaml, so we try a few sensible candidates.
    """
    candidates = []
    if value:
        p = Path(value)
        candidates += [p, dataset_dir / p, dataset_dir / str(value).replace("../", "")]
    for name in FOLDER_NAMES[split]:
        candidates += [dataset_dir / name / "images", dataset_dir / "images" / name]
    for c in candidates:
        if c.is_dir():
            return c.resolve()
    return None


def labels_dir_for(images_dir):
    """YOLO convention: the same path with the last 'images' replaced by 'labels'."""
    parts = list(images_dir.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts)


def read_labels(path):
    """Return a list of (class_id, xc, yc, w, h) plus a list of bad lines."""
    boxes, bad = [], []
    if not path.exists():
        return boxes, bad
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            cls, *coords = int(parts[0]), *map(float, parts[1:5])
            if len(parts) != 5 or not all(0 <= v <= 1.0001 for v in coords):
                raise ValueError
            boxes.append((cls, *coords))
        except ValueError:
            bad.append(f"{path.name}:{line_no}: '{line.strip()}'")
    return boxes, bad


# ---------------------------------------------------------------------------
# Near-duplicate detection with a difference hash (dHash)
# ---------------------------------------------------------------------------
def find_near_duplicates(images, max_distance, log):
    """Compare every val/test image with every image of the other splits."""
    log("Computing image fingerprints (this takes a few seconds)...")
    hashes = {s: [] for s in SPLITS}
    for s in SPLITS:
        for p in images[s]:
            hashes[s].append(dhash_bits(p))
    pairs = []
    for a, b in [("val", "train"), ("test", "train"), ("test", "val")]:
        if not hashes[a] or not hashes[b]:
            continue
        other = np.array([h[0] for h in hashes[b]])        # (N, 64) bools
        for i, (h, h_flip) in enumerate(hashes[a]):
            dist = np.minimum((other != h).sum(1), (other != h_flip).sum(1))
            for j in np.where(dist <= max_distance)[0]:
                pairs.append((a, images[a][i].name, b, images[b][j].name, int(dist[j])))
    return pairs


# ---------------------------------------------------------------------------
# Rider assignment sanity check on the ground truth
# ---------------------------------------------------------------------------
def assignment_check(cfg, names, all_labels, log):
    """Run the SAME assignment code used on videos, but on the true labels.

    Normalised (0-1) coordinates are fine here: 'centre inside expanded box'
    does not change when x and y are scaled.
    """
    roles = cfg["classes"]
    moto_ids = {i for i, n in names.items() if n in roles["motorcycle"]}
    status_of = {}
    for i, n in names.items():
        if n in roles["no_helmet"]:
            status_of[i] = NO_HELMET
        elif n in roles["helmet"]:
            status_of[i] = HELMET
        elif n in roles["rider"]:
            status_of[i] = PASSENGER
    if not moto_ids:
        log("No motorcycle class in this dataset -> use track mode 'coco_moto'.")
        return
    t = cfg["track"]

    def run(margin, ratio):
        """Assign riders in every image; return totals for the report."""
        total = assigned = no_helmet_bikes = 0
        per_bike = Counter()
        for boxes in all_labels:
            motos, riders = _to_objects(boxes, moto_ids, status_of, names)
            total += len(riders)
            for rs in assign_riders(motos, riders, margin, t["side_margin"], ratio, t["must_touch"]).values():
                assigned += len(rs)
                per_bike[min(count_riders(rs), 4)] += 1   # max(passengers + 1, helmet boxes)
                no_helmet_bikes += any(r.status == NO_HELMET for r in rs)
        return total, assigned, per_bike, no_helmet_bikes

    log("\n=== Rider-to-motorcycle assignment on ground-truth labels (val + test) ===")
    log("Higher 'assigned' is better, but very crowded bikes (4+) often mean riders of")
    log("bikes further back were wrongly attached -> min_height_ratio trades one for the other.")
    log(f"(side_margin={t['side_margin']}, must_touch={t['must_touch']})")
    log(f"{'head_reach':>10} {'min_height':>11} | {'boxes assigned':<22}| bikes with 4+ riders")
    settings = sorted({(m, t["min_height_ratio"]) for m in [0.0, 0.3, 0.6, 1.0]} |
                      {(t["head_reach"], r) for r in [0.0, 0.3, 0.4, 0.5, 0.6]})
    for margin, ratio in settings:
        total, assigned, per_bike, _ = run(margin, ratio)
        is_cfg = abs(margin - t["head_reach"]) < 1e-9 and abs(ratio - t["min_height_ratio"]) < 1e-9
        result = f"{assigned}/{total} ({100 * assigned / max(total, 1):.1f}%)"
        log(f"{margin:>10.1f} {ratio:>11.1f} | {result:<22}| {per_bike[4]}{'   <- config' if is_cfg else ''}")

    total, assigned, per_bike, no_helmet_bikes = run(t["head_reach"], t["min_height_ratio"])
    log("With the config values - riders per labelled motorcycle: " + ", ".join(
        f"{'4+' if k == 4 else k}: {per_bike[k]}" for k in sorted(per_bike)))
    log(f"Motorcycles with > {t['max_riders']} riders: "
        f"{sum(v for k, v in per_bike.items() if k > t['max_riders'])}, "
        f"with a no_helmet rider: {no_helmet_bikes}")
    log("(0 riders = mostly parked bikes - Phnom Penh pavements are full of them)")


def _to_objects(boxes, moto_ids, status_of, names):
    motos, riders = {}, []
    for k, (c, x, y, w, h) in enumerate(boxes):
        xyxy = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        if c in moto_ids:
            motos[k] = xyxy
        elif c in status_of:
            riders.append(Rider(xyxy, status_of[c], 1.0, names[c]))
    return motos, riders


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Check a YOLO dataset and fix data.yaml paths.")
    ap.add_argument("--config", default=None, help="config file (default: config.yaml)")
    ap.add_argument("--dataset-dir", default=None, help="folder with data.yaml (overrides config)")
    ap.add_argument("--output-dir", default=None, help="where to save the report (default: <output_dir>/dataset_check)")
    ap.add_argument("--samples-per-split", type=int, default=None)
    ap.add_argument("--no-near-dup", action="store_true", help="skip the image-fingerprint leakage check")
    ap.add_argument("--no-rewrite", action="store_true", help="do not rewrite data.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc = cfg["dataset_check"]
    dataset_dir = resolve_path(cfg, args.dataset_dir or cfg["paths"]["dataset_dir"])
    out_dir = Path(args.output_dir) if args.output_dir else resolve_path(cfg, cfg["paths"]["output_dir"]) / "dataset_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_samples = args.samples_per_split if args.samples_per_split is not None else dc["samples_per_split"]
    log = Report()

    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        sys.exit(f"data.yaml not found in {dataset_dir}")
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = data["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}

    log(f"Dataset: {dataset_dir}")
    log("\n=== Classes (from data.yaml) ===")
    for i, n in names.items():
        shown = display_name(cfg, n)
        log(f"  {i}: {n}" + (f"   (shown as '{shown}')" if shown != n else ""))
    for role in ["motorcycle", "rider", "helmet", "no_helmet"]:
        missing = [n for n in cfg["classes"][role] if n not in names.values()]
        if missing:
            log(f"  WARNING: config classes.{role} lists {missing}, which is not in data.yaml")

    # ---------------- counts per split ----------------
    images, split_dirs, gt_val_test = {}, {}, []
    problems = []
    log("\n=== Images and boxes per split ===")
    header = f"{'split':<6}{'images':>8}{'groups':>8}{'empty':>7}{'no_label':>9}  " + "  ".join(
        f"{display_name(cfg, names[i])[:12]:>12}" for i in names)
    log(header)
    for split in SPLITS:
        img_dir = find_images_dir(dataset_dir, data.get(split), split)
        if img_dir is None:
            log(f"{split:<6} (not found)")
            images[split] = []
            continue
        lbl_dir = labels_dir_for(img_dir)
        split_dirs[split] = img_dir
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        images[split] = imgs
        per_class, empty, no_label = Counter(), 0, 0
        for p in imgs:
            lbl = lbl_dir / (p.stem + ".txt")
            if not lbl.exists():
                no_label += 1
                continue
            boxes, bad = read_labels(lbl)
            problems += bad
            problems += [f"{lbl.name}: class id {b[0]} not in data.yaml" for b in boxes if b[0] not in names]
            empty += not boxes
            per_class.update(b[0] for b in boxes)
            if split in ("val", "test"):
                gt_val_test.append(boxes)
        groups = len({source_group(p.stem) for p in imgs})
        log(f"{split:<6}{len(imgs):>8}{groups:>8}{empty:>7}{no_label:>9}  " + "  ".join(
            f"{per_class[i]:>12}" for i in names))
    log("(groups = source photos/videos; empty = background images with no objects)")
    if problems:
        log(f"\nWARNING: {len(problems)} broken label lines, first 10:")
        for p in problems[:10]:
            log("  " + p)

    # ---------------- leakage ----------------
    log("\n=== Data leakage check ===")
    count_per_group = defaultdict(Counter)        # source -> {split: n_images}
    for split in SPLITS:
        for p in images[split]:
            count_per_group[source_group(p.stem)][split] += 1
    leaked = {g: c for g, c in count_per_group.items() if len(c) > 1}
    log(f"a) By source (original photo, or source video for frames named *_mp4-0001_jpg): "
        f"{len(leaked)} sources appear in more than one split")
    for g, c in sorted(leaked.items(), key=lambda kv: -sum(kv[1].values()))[:20]:
        log(f"   {g}: " + ", ".join(f"{s}={c[s]}" for s in SPLITS if c[s]))

    near = []
    if dc.get("near_duplicate_check", True) and not args.no_near_dup:
        near = find_near_duplicates(images, dc["hash_max_distance"], log)
        # pairs from the same source are already reported in a)
        near = [p for p in near if source_group(Path(p[1]).stem) != source_group(Path(p[3]).stem)]
        examples = {}                               # one example per pair of sources
        for sa, a, sb, b, d in near:
            examples.setdefault((source_group(Path(a).stem), source_group(Path(b).stem)), (sa, a, sb, b, d))
        log(f"b) By image content (fingerprint distance <= {dc['hash_max_distance']}): "
            f"{len(examples)} pairs of DIFFERENT sources look near-identical across splits")
        for sa, a, sb, b, d in list(examples.values())[:15]:
            log(f"   {sa}/{a[:45]}  ~  {sb}/{b[:45]}  (distance {d})")
        log("   (full list: near_duplicates.csv)")
        with open(out_dir / "near_duplicates.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split_a", "image_a", "split_b", "image_b", "distance"])
            w.writerows(near)
    if leaked or near:
        log("=> LEAKAGE FOUND. Look at the listed images; if they really are the same "
            "scene, run scripts/resplit_dataset.py so val/test stay honest.")
    else:
        log("=> No leakage found. Validation and test scores can be trusted.")

    # ---------------- assignment sanity ----------------
    assignment_check(cfg, names, gt_val_test, log)

    # ---------------- sample images ----------------
    rng = random.Random(dc.get("seed", 0))
    sample_dir = out_dir / "samples"
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    for split, imgs in images.items():
        for p in rng.sample(imgs, min(n_samples, len(imgs))):
            img = read_image(p)
            h, w = img.shape[:2]
            boxes, _ = read_labels(labels_dir_for(split_dirs[split]) / (p.stem + ".txt"))
            for c, x, y, bw, bh in boxes:
                color = CLASS_COLORS[c % len(CLASS_COLORS)]
                draw_box(img, ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h),
                         color, display_name(cfg, names.get(c, str(c))))
            write_image(sample_dir / f"{split}_{p.stem[:40]}.jpg", img)
    log(f"\nSaved labelled sample images to {sample_dir}")

    # ---------------- rewrite data.yaml ----------------
    if not args.no_rewrite:
        backup = dataset_dir / "data.roboflow.yaml"
        if not backup.exists():
            shutil.copy(data_yaml, backup)
        new = {"path": dataset_dir.as_posix()}
        for split in SPLITS:
            if split in split_dirs:
                new[split] = split_dirs[split].as_posix()
        new["nc"] = len(names)
        new["names"] = [names[i] for i in sorted(names)]
        data_yaml.write_text(yaml.safe_dump(new, sort_keys=False, allow_unicode=True), encoding="utf-8")
        log(f"Rewrote {data_yaml} with absolute paths (original saved as {backup.name})")

    log.save(out_dir / "report.txt")
    print(f"Report saved to {out_dir / 'report.txt'}")


if __name__ == "__main__":
    main()
