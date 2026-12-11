"""Pure decision logic for the violation system (no YOLO, no OpenCV).

Keeping this separate from the video code means it can be tested with
hand-made ("synthetic") boxes - see tests/test_violation_logic.py.

All boxes are (x1, y1, x2, y2) in pixels, with y growing DOWNWARD
(standard image coordinates), so "above the motorcycle" means smaller y.

Labels in our dataset (see README.md, section 3):
  * the DRIVER is labelled with_helmet / without_helmet
  * people sitting BEHIND the driver are labelled passenger (helmet not labelled);
    some passengers ALSO have a with_helmet / without_helmet box
  * helmet boxes cover the rider's body, not only the head
"""
import math
from dataclasses import dataclass, field

# What kind of person box a detection is
HELMET = "helmet"         # with_helmet box (driver, sometimes a passenger)
NO_HELMET = "no_helmet"   # without_helmet box
PASSENGER = "passenger"   # passenger box: someone behind the driver, helmet unknown
PERSON = "person"         # COCO 'person' (coco_only test mode): anyone, driver included

HELMET_STATUS_BOXES = (HELMET, NO_HELMET, PERSON)   # one box = one whole person


@dataclass
class Rider:
    box: tuple          # (x1, y1, x2, y2)
    status: str         # HELMET, NO_HELMET, PASSENGER or PERSON
    conf: float = 1.0
    cls_name: str = ""


# ---------------------------------------------------------------------------
# Box helpers
# ---------------------------------------------------------------------------
def box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def expand_box(box, head_reach, side_margin):
    """Grow a motorcycle box upward (riders sit ABOVE the bike) and a little
    to each side.

    head_reach=0.6 -> the region reaches 0.6 x the bike's height above it.
    """
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return (x1 - side_margin * w, y1 - head_reach * h, x2 + side_margin * w, y2)


def point_in_box(x, y, box):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def boxes_touch(a, b):
    """True if two boxes overlap at least a little."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def box_iou(a, b):
    """Intersection over union of two boxes (0 = no overlap, 1 = identical)."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Step 0: remove duplicate boxes of the same person
# ---------------------------------------------------------------------------
def merge_duplicate_riders(riders, duplicate_iou=0.7):
    """One person sometimes gets BOTH a with_helmet and a without_helmet box
    (the model is unsure). Two such boxes that overlap with IoU >= duplicate_iou
    are treated as one person: only the more confident box is kept.

    Only helmet / no_helmet boxes are merged. Passenger boxes are never merged,
    because a passenger may legitimately have its own helmet box too
    (count_riders already avoids counting that person twice).
    """
    helmet_like = [r for r in riders if r.status in (HELMET, NO_HELMET)]
    others = [r for r in riders if r.status not in (HELMET, NO_HELMET)]
    kept = []
    # most confident first: a box is dropped if it duplicates a box already kept
    for r in sorted(helmet_like, key=lambda r: r.conf, reverse=True):
        if all(box_iou(r.box, k.box) < duplicate_iou for k in kept):
            kept.append(r)
    return kept + others


# ---------------------------------------------------------------------------
# Step 1: assign riders to motorcycles
# ---------------------------------------------------------------------------
def assign_riders(motorcycles, riders, head_reach, side_margin, min_height_ratio=0.0, must_touch=False):
    """Decide which motorcycle each person box sits on.

    motorcycles: {track_id: box}
    riders:      list of Rider
    returns:     {track_id: [Rider, ...]}  (every track_id present, maybe empty)

    Rule: a rider belongs to a motorcycle if
      1. the CENTRE of the rider box lies inside the motorcycle box expanded
         upward by head_reach x its height and sideways by side_margin x its width,
      2. the rider box is at least min_height_ratio x the bike's height.
         This rejects small riders of bikes FURTHER AWAY (whose own bike is
         hidden) that only appear to be on top of a big, close bike.
         Use 0 to switch the check off (e.g. for a dataset with head boxes).
      3. (if must_touch) the rider box overlaps the motorcycle box itself.
         A seated rider's BODY box always reaches down into the bike;
         a pedestrian standing behind the bike does not.
         Switch off for head-only boxes, which float above the bike.
    If several bikes qualify (dense traffic), pick the one whose centre is
    horizontally closest (relative to bike width) - riders sit straight
    above their bike. Riders that fit no bike are ignored (pedestrians).
    """
    assigned = {tid: [] for tid in motorcycles}
    for rider in riders:
        cx, cy = box_center(rider.box)
        rider_h = rider.box[3] - rider.box[1]
        best_id, best_dist = None, math.inf
        for tid, mbox in motorcycles.items():
            if not point_in_box(cx, cy, expand_box(mbox, head_reach, side_margin)):
                continue
            if rider_h < min_height_ratio * (mbox[3] - mbox[1]):
                continue   # too small to be sitting on THIS bike -> belongs to a bike further back
            if must_touch and not boxes_touch(rider.box, mbox):
                continue   # floating above the bike -> e.g. a pedestrian behind it
            m_cx, _ = box_center(mbox)
            width = max(mbox[2] - mbox[0], 1e-6)
            dist = abs(cx - m_cx) / width
            if dist < best_dist:
                best_id, best_dist = tid, dist
        if best_id is not None:
            assigned[best_id].append(rider)
    return assigned


# ---------------------------------------------------------------------------
# Step 2: count riders on ONE motorcycle in ONE frame
# ---------------------------------------------------------------------------
def count_riders(riders):
    """Riders on one bike in one frame (rule from README.md, section 7).

    Two estimates, and we take the LARGER one, because each can miss
    someone hidden behind another person:
      a) passengers + 1  - every passenger box plus the driver
                           (passenger boxes never include the driver)
      b) helmet boxes    - with_helmet + without_helmet boxes, one per person
    Taking the maximum instead of the sum means a passenger who has BOTH a
    passenger box and a helmet box is still counted only once.
    A bike with no person boxes at all (e.g. parked) has 0 riders.
    """
    if not riders:
        return 0
    passengers = sum(r.status == PASSENGER for r in riders)
    helmet_boxes = sum(r.status in HELMET_STATUS_BOXES for r in riders)
    return max(passengers + 1, helmet_boxes)


def frame_violation(riders, max_riders=2):
    """Violation check for ONE frame / still image (no tracking, no memory).

    Used by the demo app for single images, where the temporal rules
    (min_frames, nohelmet_hits) cannot apply. Returns a reason string such as
    "no_helmet", "too_many_riders", "no_helmet+too_many_riders", or "" if fine.
    """
    reasons = []
    if any(r.status == NO_HELMET for r in riders):
        reasons.append("no_helmet")
    if count_riders(riders) > max_riders:
        reasons.append("too_many_riders")
    return "+".join(reasons)


# ---------------------------------------------------------------------------
# Step 3: robust rider count over many frames
# ---------------------------------------------------------------------------
def robust_rider_count(counts, percentile=75):
    """Estimate the true number of riders from per-frame counts.

    Riders are often HIDDEN behind each other in single frames, which only
    makes a frame's count too LOW. A plain average or median would therefore
    under-count, so we take a high percentile (default 75th): "the count we
    see in at least 25% of frames". It still ignores rare one-frame spikes
    from a false detection.

    Uses the simple nearest-rank percentile so the answer is a whole number.
    """
    if not counts:
        return 0
    ordered = sorted(counts)
    rank = math.ceil(percentile / 100 * len(ordered))   # 1-based rank
    rank = min(max(rank, 1), len(ordered))
    return ordered[rank - 1]


# ---------------------------------------------------------------------------
# Step 4: per-motorcycle memory and violation decision
# ---------------------------------------------------------------------------
@dataclass
class TrackState:
    first_frame: int
    last_frame: int = 0
    rider_counts: list = field(default_factory=list)
    no_helmet_frames: int = 0
    flagged: bool = False
    reason: str = ""
    flag_frame: int = -1


@dataclass
class Violation:
    track_id: int
    reason: str
    frame: int
    riders_at_flag: int


class ViolationMonitor:
    """Keeps a small memory per motorcycle track ID and flags each ID ONCE.

    A motorcycle is judged only after it has been seen in >= min_frames
    frames (so a brief glimpse or a one-frame mistake never causes a flag).
    Then it is flagged if
      * no_helmet:       a no-helmet rider was seen on it in >= nohelmet_hits frames, or
      * too_many_riders: the robust rider estimate is > max_riders.
    All thresholds come from config.yaml.
    """

    def __init__(self, nohelmet_hits=5, max_riders=2, min_frames=15, rider_percentile=75):
        self.nohelmet_hits = nohelmet_hits
        self.max_riders = max_riders
        self.min_frames = min_frames
        self.percentile = rider_percentile
        self.tracks = {}   # track_id -> TrackState

    def estimate_riders(self, track_id):
        return robust_rider_count(self.tracks[track_id].rider_counts, self.percentile)

    def update(self, track_id, frame_idx, riders):
        """Feed the riders assigned to this bike in one frame.

        Returns a Violation the first time the bike breaks a rule,
        otherwise None (also None for every later frame of a flagged bike).
        """
        state = self.tracks.get(track_id)
        if state is None:
            state = self.tracks[track_id] = TrackState(first_frame=frame_idx)
        state.last_frame = frame_idx
        state.rider_counts.append(count_riders(riders))
        if any(r.status == NO_HELMET for r in riders):
            state.no_helmet_frames += 1

        if state.flagged:
            return None   # each motorcycle is reported only once
        if len(state.rider_counts) < self.min_frames:
            return None   # not seen long enough to judge yet

        reasons = []
        if state.no_helmet_frames >= self.nohelmet_hits:
            reasons.append("no_helmet")
        estimate = self.estimate_riders(track_id)
        if estimate > self.max_riders:
            reasons.append("too_many_riders")

        if not reasons:
            return None
        state.flagged = True
        state.reason = "+".join(reasons)
        state.flag_frame = frame_idx
        return Violation(track_id, state.reason, frame_idx, estimate)
