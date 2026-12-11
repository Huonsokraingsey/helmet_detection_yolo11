"""Tests for src/violation_logic.py using hand-made (synthetic) boxes.

Run with:  python -m pytest -q
Image coordinates: y grows downward, so a rider's head has a SMALLER y
than the motorcycle under them.
"""
from src.violation_logic import (
    HELMET, NO_HELMET, PASSENGER, PERSON, Rider, ViolationMonitor,
    assign_riders, box_iou, count_riders, frame_violation, merge_duplicate_riders,
    robust_rider_count,
)

# A motorcycle occupying x 100-200, y 300-400 (100 px wide, 100 px tall)
MOTO = (100, 300, 200, 400)
BODY = (120, 220, 180, 390)     # a seated rider's body box on that bike


def rider(box=BODY, status=HELMET):
    names = {HELMET: "with_helmet", NO_HELMET: "without_helmet", PASSENGER: "passenger", PERSON: "person"}
    return Rider(box, status, 0.9, names[status])


def assign(riders, **kw):
    """assign_riders with the default config values unless overridden."""
    args = dict(head_reach=0.6, side_margin=0.15, min_height_ratio=0.0, must_touch=False)
    args.update(kw)
    return assign_riders({1: MOTO}, riders, **args)


# ----------------------------- assignment ---------------------------------
def test_body_box_overlapping_bike_is_assigned():
    body = rider(BODY)                          # centre (150, 305) inside the bike box
    assert assign([body])[1] == [body]


def test_head_box_above_bike_is_assigned_within_head_reach():
    head = rider((140, 230, 160, 260))          # centre y=245, i.e. 55 px above bike top
    assert assign([head])[1] == [head]          # region reaches y = 300 - 60 = 240


def test_head_box_too_far_above_is_not_assigned():
    head = rider((140, 180, 160, 200))          # centre y=190, 110 px above bike top
    assert assign([head])[1] == []
    assert assign([head], head_reach=1.2)[1] == [head]   # head_reach is configurable


def test_pedestrian_far_away_is_ignored():
    walker = rider((500, 200, 540, 400))
    assert assign([walker]) == {1: []}


def test_rider_between_two_bikes_goes_to_closest():
    moto_b = (190, 300, 290, 400)               # second bike overlapping the first
    r = rider((180, 250, 220, 350))             # centre x=200 lies in BOTH expanded boxes,
                                                # but is closer to B's centre (240) than A's (150)
    out = assign_riders({1: MOTO, 2: moto_b}, [r], head_reach=0.6, side_margin=0.15)
    assert out[1] == [] and out[2] == [r]


def test_small_rider_of_a_bike_further_back_is_rejected():
    far = rider((140, 250, 155, 275))           # 25 px tall (< 0.3 x 100 px), centre on top of the close bike
    near = rider(BODY)
    assert assign([far, near], min_height_ratio=0.3)[1] == [near]
    assert len(assign([far, near], min_height_ratio=0.0)[1]) == 2   # 0 switches it off


def test_pedestrian_standing_behind_bike_is_rejected_when_must_touch():
    walker = rider((110, 245, 150, 295))        # ends at y=295, above the bike top (300)
    assert assign([walker], must_touch=True)[1] == []
    assert assign([walker], must_touch=False)[1] == [walker]


# ----------------------------- rider count (one frame) --------------------
def test_count_driver_only():
    assert count_riders([rider(status=HELMET)]) == 1


def test_count_driver_plus_passenger():
    assert count_riders([rider(status=HELMET), rider(status=PASSENGER)]) == 2


def test_passenger_with_both_boxes_is_counted_once():
    # driver (helmet) + a passenger who has a passenger box AND a no_helmet box
    riders = [rider(status=HELMET), rider(status=PASSENGER), rider(status=NO_HELMET)]
    assert count_riders(riders) == 2            # max(1 + 1, 2), not 3


def test_hidden_driver_is_still_counted_from_passengers():
    # driver not detected, two passengers visible -> passengers + 1 = 3
    assert count_riders([rider(status=PASSENGER), rider(status=PASSENGER)]) == 3


def test_helmet_boxes_win_when_passenger_boxes_are_missed():
    riders = [rider(status=HELMET), rider(status=NO_HELMET), rider(status=HELMET)]
    assert count_riders(riders) == 3            # max(0 + 1, 3)


def test_no_person_boxes_means_zero_riders():
    assert count_riders([]) == 0                # parked bike


def test_coco_person_boxes_count_one_each():
    assert count_riders([rider(status=PERSON), rider(status=PERSON)]) == 2


# ----------------------------- rider count (many frames) ------------------
def test_robust_count_ignores_frames_where_a_rider_is_hidden():
    counts = [3, 2, 3, 2, 3, 3, 2, 3, 2, 3]     # truly 3, one hidden in 4 of 10 frames
    assert robust_rider_count(counts, percentile=75) == 3


def test_robust_count_ignores_single_false_spike():
    counts = [2, 2, 2, 2, 2, 2, 2, 2, 2, 5]     # one-frame false detection
    assert robust_rider_count(counts, percentile=75) == 2


def test_robust_count_empty():
    assert robust_rider_count([]) == 0


# ----------------------------- violation decisions ------------------------
def test_no_helmet_needs_hits_and_min_frames_and_flags_once():
    mon = ViolationMonitor(nohelmet_hits=3, max_riders=2, min_frames=5)
    bad = [rider(status=NO_HELMET)]
    results = [mon.update(7, f, bad) for f in range(8)]
    assert results[:4] == [None] * 4                    # 3 hits reached, but seen < 5 frames
    assert results[4].reason == "no_helmet" and results[4].frame == 4
    assert all(r is None for r in results[5:])          # never reported twice


def test_occasional_no_helmet_below_hits_is_not_flagged():
    mon = ViolationMonitor(nohelmet_hits=3, min_frames=1)
    ok, bad = [rider(status=HELMET)], [rider(status=NO_HELMET)]
    frames = [ok, bad, ok, ok, bad, ok, ok]             # only 2 no-helmet frames
    assert all(mon.update(1, f, rs) is None for f, rs in enumerate(frames))


def test_too_many_riders_waits_for_min_frames():
    mon = ViolationMonitor(nohelmet_hits=99, max_riders=2, min_frames=4)
    three = [rider(status=HELMET), rider(status=PASSENGER), rider(status=PASSENGER)]   # 1+2
    results = [mon.update(1, f, three) for f in range(5)]
    assert results[:3] == [None, None, None]            # too early to judge
    assert results[3].reason == "too_many_riders" and results[3].riders_at_flag == 3


def test_driver_and_one_passenger_is_legal():
    mon = ViolationMonitor(max_riders=2, min_frames=2)
    two = [rider(status=HELMET), rider(status=PASSENGER)]
    assert all(mon.update(1, f, two) is None for f in range(20))


def test_both_reasons_reported_together():
    mon = ViolationMonitor(nohelmet_hits=2, max_riders=2, min_frames=2)
    riders = [rider(status=NO_HELMET), rider(status=PASSENGER), rider(status=PASSENGER)]
    mon.update(1, 0, riders)
    assert mon.update(1, 1, riders).reason == "no_helmet+too_many_riders"


def test_tracks_are_independent():
    mon = ViolationMonitor(nohelmet_hits=2, min_frames=1)
    bad, ok = [rider(status=NO_HELMET)], [rider(status=HELMET)]
    mon.update(1, 0, bad); mon.update(2, 0, ok)
    assert mon.update(1, 1, bad).track_id == 1
    assert mon.update(2, 1, ok) is None


# ------------------------- duplicate merge --------------------------------
def test_box_iou_identical_and_disjoint():
    assert box_iou(BODY, BODY) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_overlapping_helmet_and_no_helmet_keep_most_confident():
    a = Rider(BODY, HELMET, 0.4, "with_helmet")
    b = Rider((121, 221, 181, 391), NO_HELMET, 0.8, "without_helmet")   # same person
    assert merge_duplicate_riders([a, b], 0.7) == [b]


def test_separate_riders_are_not_merged():
    driver = Rider(BODY, HELMET, 0.9, "with_helmet")
    other = Rider((180, 220, 240, 390), NO_HELMET, 0.9, "without_helmet")  # next to the driver
    assert len(merge_duplicate_riders([driver, other], 0.7)) == 2


def test_passenger_box_is_never_merged():
    helmet = Rider(BODY, HELMET, 0.9, "with_helmet")
    passenger = Rider(BODY, PASSENGER, 0.5, "passenger")              # same box, other class
    out = merge_duplicate_riders([helmet, passenger], 0.7)
    assert helmet in out and passenger in out


# ------------------------- frame-based rules (images) ---------------------
def test_frame_violation_no_helmet():
    assert frame_violation([rider(status=NO_HELMET)], max_riders=2) == "no_helmet"


def test_frame_violation_too_many_riders():
    riders = [rider(status=HELMET), rider(status=PASSENGER), rider(status=PASSENGER)]   # 2 + 1 = 3
    assert frame_violation(riders, max_riders=2) == "too_many_riders"


def test_frame_violation_ok():
    assert frame_violation([rider(status=HELMET), rider(status=PASSENGER)], max_riders=2) == ""
