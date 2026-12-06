"""Drawing helpers (OpenCV). Colours are BGR because OpenCV uses BGR."""
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    """cv2.imread that also works with non-English characters in Windows paths."""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def write_image(path, img):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", img)
    if ok:
        buf.tofile(str(path))

GREEN = (60, 200, 60)
RED = (40, 40, 230)
YELLOW = (0, 210, 255)
BLUE = (230, 140, 30)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

# colour per class index for dataset previews (cycled if more classes)
CLASS_COLORS = [BLUE, YELLOW, GREEN, RED, (200, 0, 200), (0, 128, 255)]


def draw_box(img, box, color, label=None, thickness=2):
    """Rectangle + filled label tag in the top-left corner."""
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if label:
        scale = max(0.4, min(img.shape[:2]) / 1500)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        y_text = max(y1, th + 4)
        cv2.rectangle(img, (x1, y_text - th - 4), (x1 + tw + 4, y_text), color, -1)
        cv2.putText(img, label, (x1 + 2, y_text - 3), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, BLACK, 1, cv2.LINE_AA)


def draw_banner(img, lines):
    """Semi-transparent info panel in the top-left corner."""
    scale = max(0.5, img.shape[1] / 1800)
    line_h = int(28 * scale / 0.6)
    width = int(max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] for t in lines)) + 20
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (width, line_h * len(lines) + 10), BLACK, -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (10, line_h * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, WHITE, 2, cv2.LINE_AA)
