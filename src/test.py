"""
Synthetic tests for RuleEngine. No video, no model.

Run from the project root:
    python src/test.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from detector import Detection
from rules import RuleEngine, RuleConfig


def det(tid, kind, box, conf=0.9):
    x1, y1, x2, y2 = box
    return Detection(
        track_id=tid,
        kind=kind,
        label=kind,
        conf=conf,
        box=box,
        center=((x1 + x2) / 2, (y1 + y2) / 2),
        foot=((x1 + x2) / 2, y2),
    )


def cfg(**kwargs):
    defaults = dict(
        loiter_seconds=5,
        loiter_radius=80,
        loiter_radius_frac=0.0,      # pixel-exact unless a test opts in
        parked_seconds=3,
        parked_move_px=15,
        parked_move_frac=0.0,
        parked_leave_frac=0.0,
        parked_gap_seconds=2.0,
        parked_leave_seconds=2.0,
        interact_seconds=3,
        interact_margin=40,
        interact_margin_frac=0.0,
        interact_gap_seconds=1.5,
        owner_grace_seconds=6.0,
        max_obs_gap=2.0,
        min_track_conf=0.45,
        cooldown=10,
        spatial_dedup_px=80,
        min_track_age=1.0,
        vehicle_ground_frac=0.30,
    )
    defaults.update(kwargs)
    return RuleConfig(**defaults)


def run(engine, timeline):
    """timeline: list of (t, detections) -> list of Event."""
    out = []
    for t, dets in timeline:
        out.extend(engine.update(t, dets))
    return out


def kinds(events):
    return [e.kind for e in events]


def assert_true(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_loitering_simple():
    e = RuleEngine(cfg(owner_grace_seconds=0))
    person = lambda: det(1, "person", (100, 100, 140, 180))
    events = run(e, [(t, [person()]) for t in [i * 0.5 for i in range(14)]])
    assert_true("loitering" in kinds(events), "still person should loiter")


def test_loitering_hole_in_window():
    e = RuleEngine(cfg())
    box = (100, 100, 140, 180)
    timeline = []
    for t in [i * 0.5 for i in range(12)]:
        if 2.0 < t < 4.5:
            timeline.append((t, []))          # gap > max_obs_gap
        else:
            timeline.append((t, [det(1, "person", box)]))
    events = run(e, timeline)
    assert_true("loitering" not in kinds(events), "gap in the window must block loitering")


def test_loitering_one_outlier_still_counts():
    e = RuleEngine(cfg(loiter_radius=50, loiter_radius_frac=0.0))
    timeline = []
    for i, t in enumerate([i * 0.5 for i in range(14)]):
        if i == 8:
            box = (100, 100, 140, 180)
            box = (400, 100, 440, 180)       # one jump
        else:
            box = (100, 100, 140, 180)
        timeline.append((t, [det(1, "person", box)]))
    events = run(e, timeline)
    assert_true("loitering" in kinds(events), "90th percentile should ignore one jump")


def test_parked_survives_missed_frames():
    e = RuleEngine(cfg(owner_grace_seconds=0, interact_seconds=2, min_track_age=0.5))
    vbox = (200, 200, 360, 280)
    pbox = (210, 230, 250, 275)              # feet in the vehicle ground band
    timeline = []
    for t in [i * 0.5 for i in range(16)]:
        dets = []
        if not (3.5 <= t <= 4.5):            # vehicle missing ~1s after it is parked
            dets.append(det(10, "vehicle", vbox))
        if t >= 3.0:
            dets.append(det(2, "person", pbox))
        timeline.append((t, dets))
    events = run(e, timeline)
    assert_true("vehicle_interaction" in kinds(events),
                "missed vehicle frames must not reset parked / proximity")


def test_parked_one_jump_does_not_unpark():
    e = RuleEngine(cfg(parked_leave_seconds=2.0, parked_move_px=15, parked_leave_frac=0.0))
    vbox = (200, 200, 360, 280)
    jumped = (500, 200, 660, 280)
    timeline = []
    for t in [i * 0.5 for i in range(12)]:
        box = jumped if abs(t - 4.0) < 0.01 else vbox
        timeline.append((t, [det(10, "vehicle", box)]))
    run(e, timeline)
    assert_true(10 in e.parked, "a single jumped box must not unpark")


def test_pass_behind_vehicle_is_not_interaction():
    e = RuleEngine(cfg(owner_grace_seconds=0, interact_seconds=2, min_track_age=0.5))
    vbox = (200, 200, 400, 360)              # tall vehicle box
    # Person overlapping the upper part of the car (behind in a high camera),
    # feet well above the ground band.
    pbox = (250, 200, 290, 250)
    timeline = []
    for t in [i * 0.5 for i in range(16)]:
        timeline.append((t, [det(10, "vehicle", vbox), det(2, "person", pbox)]))
    events = run(e, timeline)
    assert_true("vehicle_interaction" not in kinds(events),
                "2D overlap without feet on the ground band must not alert")


def test_driver_grace():
    e = RuleEngine(cfg(owner_grace_seconds=6.0, interact_seconds=2, min_track_age=0.5))
    vbox = (200, 200, 360, 280)
    pbox = (210, 230, 250, 275)
    timeline = []
    for t in [i * 0.5 for i in range(10)]:
        dets = [det(10, "vehicle", vbox)]
        if t >= 3.5:                         # person appears once the car is parked
            dets.append(det(2, "person", pbox))
        timeline.append((t, dets))
    events = run(e, timeline)
    assert_true("vehicle_interaction" not in kinds(events),
                "a person spawning next to a parked car gets a grace period")


def test_id_switch_spatial_dedup():
    e = RuleEngine(cfg(
        owner_grace_seconds=0, loiter_seconds=3, cooldown=10,
        spatial_dedup_px=80, min_track_age=0.5, max_obs_gap=2.0,
    ))
    box = (100, 100, 140, 180)
    timeline = []
    for t in [i * 0.5 for i in range(10)]:
        timeline.append((t, [det(1, "person", box)]))
    events = run(e, timeline)
    assert_true("loitering" in kinds(events), "first id should loiter")
    # Same place, new id: cooldown is per id, spatial dedup should block the second.
    events2 = run(e, [(5.0 + i * 0.5, [det(99, "person", box)]) for i in range(10)])
    assert_true("loitering" not in kinds(events2),
                "id switch at the same place must not double-alert")


def test_low_confidence_ignored():
    e = RuleEngine(cfg(owner_grace_seconds=0, min_track_conf=0.6))
    box = (100, 100, 140, 180)
    events = run(e, [(t, [det(1, "person", box, conf=0.2)]) for t in [i * 0.5 for i in range(14)]])
    assert_true("loitering" not in kinds(events), "low-confidence track must not loiter")


def main():
    tests = [
        test_loitering_simple,
        test_loitering_hole_in_window,
        test_loitering_one_outlier_still_counts,
        test_parked_survives_missed_frames,
        test_parked_one_jump_does_not_unpark,
        test_pass_behind_vehicle_is_not_interaction,
        test_driver_grace,
        test_id_switch_spatial_dedup,
        test_low_confidence_ignored,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"OK  {fn.__name__}")
        except AssertionError as err:
            failed += 1
            print(f"FAIL  {fn.__name__}: {err}")
        except Exception as err:
            failed += 1
            print(f"ERROR {fn.__name__}: {type(err).__name__}: {err}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
