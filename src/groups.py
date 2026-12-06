"""Grouping images that come from the same source (for leakage checks).

Two kinds of "copies" exist in this dataset:
  1. Roboflow augmentation:  IMG_1773_HEIC.rf.<hash>.jpg  (3 copies per photo)
  2. Frames cut from one video: IMG_1854_mp4-0009_jpg.rf.<hash>.jpg
     -> every frame of IMG_1854.mp4 shows the same street and the same
        riders a moment apart, so they must all stay in ONE split.
The group of an image is therefore its source video if it has one,
otherwise its original photo name.
"""
import re

import numpy as np
from PIL import Image

_ROBOFLOW_SUFFIX = re.compile(r"\.rf\.[0-9a-fA-F]+$")
# "IMG_1854_mp4-0009_jpg" -> "IMG_1854_mp4" (Roboflow's naming for video frames)
_VIDEO_FRAME = re.compile(r"^(?P<video>.+_(?:mp4|mov|avi|mkv|m4v))-\d+_(?:jpg|jpeg|png)$", re.IGNORECASE)


def original_name(stem):
    """'IMG_1773_HEIC.rf.7490a3' -> 'IMG_1773_HEIC' (undo Roboflow augmentation names)."""
    return _ROBOFLOW_SUFFIX.sub("", stem)


def source_group(stem):
    """Group key: the source video for video frames, else the original photo."""
    name = original_name(stem)
    m = _VIDEO_FRAME.match(name)
    return m.group("video") if m else name


def dhash_bits(path, size=8):
    """64-bit image fingerprint (difference hash).

    Shrink to 9x8 grey pixels and record whether each pixel is brighter than
    its right neighbour. Near-identical images give near-identical bits.
    Also returns the fingerprint of the mirrored image, because Roboflow's
    augmentation may have flipped a copy horizontally.
    """
    img = Image.open(path)
    img.draft("L", (64, 64))                 # fast JPEG decoding at low resolution
    px = np.asarray(img.convert("L").resize((size + 1, size)), dtype=np.int16)
    normal = (px[:, 1:] > px[:, :-1]).flatten()
    m = px[:, ::-1]
    mirrored = (m[:, 1:] > m[:, :-1]).flatten()
    return normal, mirrored


class UnionFind:
    """Tiny helper to merge groups: union(a, b) puts a and b in one set."""

    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)
