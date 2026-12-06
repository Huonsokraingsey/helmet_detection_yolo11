"""Re-split the dataset BY SOURCE so that val/test stay honest.

Why: frames of the same video (IMG_1854_mp4-0003, -0009, ...) and Roboflow's
augmented copies of the same photo show the same scene. If some are in train
and some in val/test, the model is tested on things it has already seen and
the scores look better than they really are (data leakage).

How:
  1. every image gets a group = its source video, or its original photo
     (src/groups.py); groups whose images look near-identical (image
     fingerprints) are merged too, e.g. two videos filmed at the same spot
  2. whole groups are assigned to train / val / test, aiming for the
     requested share of ORIGINAL photos in each split (biggest groups first,
     each to the split that is furthest below its target and still has room)
  3. val/test keep ONE image per original photo (no augmented duplicates);
     if an un-augmented original exists (from the old val/test) it is preferred
  4. everything is COPIED to a new folder - the original dataset is untouched

Usage:
  python scripts/resplit_dataset.py
  python scripts/resplit_dataset.py --val 0.1 --test 0.1 --output-dir D:/data/helmet_grouped
Then point paths.dataset_dir in config.yaml to the new folder.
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, resolve_path  # noqa: E402
from src.groups import UnionFind, dhash_bits, original_name, source_group  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OLD_FOLDERS = {"train": "train", "val": "valid", "test": "test"}   # Roboflow folder names
NEW_FOLDERS = {"train": "train", "val": "valid", "test": "test"}


def collect_images(dataset_dir):
    """All images of the dataset as dicts with their label file and old split."""
    items = []
    for split, folder in OLD_FOLDERS.items():
        img_dir = dataset_dir / folder / "images"
        if not img_dir.is_dir():
            continue
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                items.append({"image": p, "label": dataset_dir / folder / "labels" / (p.stem + ".txt"),
                              "old_split": split, "original": original_name(p.stem),
                              "source": source_group(p.stem)})
    return items


def merge_near_duplicates(items, max_distance, uf):
    """Union the sources of any two images whose fingerprints are close."""
    print(f"Fingerprinting {len(items)} images...")
    normal, mirrored = zip(*(dhash_bits(it["image"]) for it in items))
    normal, mirrored = np.array(normal), np.array(mirrored)
    merges = 0
    for i in range(len(items)):
        dist = np.minimum((normal != normal[i]).sum(1), (normal != mirrored[i]).sum(1))
        for j in np.where(dist <= max_distance)[0]:
            a, b = items[i]["source"], items[int(j)]["source"]
            if uf.find(a) != uf.find(b):
                uf.union(a, b)
                merges += 1
                print(f"  merged '{a}' with '{b}' (look alike, distance {int(dist[j])})")
    return merges


def assign_groups(groups, ratios, seed):
    """Greedy split: biggest groups first, each to the split with the largest
    remaining RELATIVE deficit that the group still fits into (else train)."""
    total = sum(len(g["originals"]) for g in groups.values())
    target = {s: r * total for s, r in ratios.items()}
    current = Counter()
    order = list(groups)
    random.Random(seed).shuffle(order)                       # random tie-breaking...
    order.sort(key=lambda k: -len(groups[k]["originals"]))   # ...but biggest first
    assignment = {}
    for key in order:
        size = len(groups[key]["originals"])
        candidates = [s for s in ratios if s == "train" or current[s] + size <= target[s]]
        best = max(candidates, key=lambda s: (target[s] - current[s]) / target[s])
        assignment[key] = best
        current[best] += size
    return assignment, current, target


def main():
    ap = argparse.ArgumentParser(description="Re-split a Roboflow YOLO dataset by source video/photo.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset-dir", default=None, help="original dataset (default: config paths.dataset_dir)")
    ap.add_argument("--output-dir", default=None, help="new dataset folder (default: <dataset_dir>_grouped)")
    ap.add_argument("--val", type=float, default=0.1, help="share of original photos for val")
    ap.add_argument("--test", type=float, default=0.1, help="share of original photos for test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hash-max-distance", type=int, default=None, help="near-duplicate threshold (default: config)")
    ap.add_argument("--overwrite", action="store_true", help="replace the output folder if it exists")
    args = ap.parse_args()

    cfg = load_config(args.config)
    src = resolve_path(cfg, args.dataset_dir or cfg["paths"]["dataset_dir"])
    dst = Path(args.output_dir) if args.output_dir else src.with_name(src.name + "_grouped")
    max_dist = args.hash_max_distance if args.hash_max_distance is not None else cfg["dataset_check"]["hash_max_distance"]
    if dst.exists():
        if not args.overwrite:
            sys.exit(f"{dst} already exists - use --overwrite to replace it")
        shutil.rmtree(dst)

    data = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    items = collect_images(src)

    # ---- 1. groups ----
    uf = UnionFind()
    for it in items:
        uf.find(it["source"])
    merge_near_duplicates(items, max_dist, uf)
    groups = defaultdict(lambda: {"items": [], "originals": set(), "sources": set()})
    for it in items:
        g = groups[uf.find(it["source"])]
        g["items"].append(it)
        g["originals"].add(it["original"])
        g["sources"].add(it["source"])
    print(f"{len(items)} images -> {sum(len(g['originals']) for g in groups.values())} original photos "
          f"-> {len(groups)} independent groups")

    # ---- 2. assign groups to splits ----
    ratios = {"train": 1 - args.val - args.test, "val": args.val, "test": args.test}
    assignment, current, target = assign_groups(groups, ratios, args.seed)

    # ---- 3. copy files ----
    rows, n_images, n_aug_in_eval = [], Counter(), 0
    for key, g in groups.items():
        split = assignment[key]
        chosen = g["items"]
        if split != "train":
            # one image per original photo; prefer an un-augmented one from old val/test
            by_original = defaultdict(list)
            for it in g["items"]:
                by_original[it["original"]].append(it)
            chosen = []
            for copies in by_original.values():
                copies.sort(key=lambda it: (it["old_split"] == "train", it["image"].name))
                chosen.append(copies[0])
                n_aug_in_eval += copies[0]["old_split"] == "train"
        for it in chosen:
            folder = dst / NEW_FOLDERS[split]
            (folder / "images").mkdir(parents=True, exist_ok=True)
            (folder / "labels").mkdir(parents=True, exist_ok=True)
            shutil.copy2(it["image"], folder / "images" / it["image"].name)
            if it["label"].exists():
                shutil.copy2(it["label"], folder / "labels" / it["label"].name)
            else:
                (folder / "labels" / it["label"].name).write_text("")
            n_images[split] += 1
            rows.append([it["image"].name, it["source"], key, it["old_split"], split])

    with open(dst / "split_assignment.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "source", "group", "old_split", "new_split"])
        w.writerows(sorted(rows, key=lambda r: (r[4], r[0])))

    new_yaml = {"path": dst.as_posix()}
    for split, folder in NEW_FOLDERS.items():
        new_yaml[split] = (dst / folder / "images").as_posix()
    new_yaml["nc"] = len(data["names"])
    new_yaml["names"] = data["names"]
    (dst / "data.yaml").write_text(yaml.safe_dump(new_yaml, sort_keys=False), encoding="utf-8")

    # ---- report ----
    print(f"\n{'split':<6}{'originals':>10}{'target':>8}{'images':>8}{'groups':>8}  videos")
    for split in ["train", "val", "test"]:
        keys = [k for k, s in assignment.items() if s == split]
        videos = sorted(s for k in keys for s in groups[k]["sources"] if s.lower().endswith(("_mp4", "_mov")))
        print(f"{split:<6}{current[split]:>10}{target[split]:>8.0f}{n_images[split]:>8}{len(keys):>8}  {', '.join(videos) or '-'}")
    print(f"\nval/test images that are a Roboflow-augmented copy (no clean original existed): {n_aug_in_eval}")
    print(f"New dataset written to: {dst}")
    print(f"Next: set paths.dataset_dir in config.yaml to this folder, then run scripts/check_dataset.py")


if __name__ == "__main__":
    main()
