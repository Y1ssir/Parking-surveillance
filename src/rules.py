"""
rules.py - position history + the rules (intrusion, loitering, parked, interaction).

Input : t (video time in seconds) and a list of Detection objects for that frame.
Output: a list of Event objects (alerts are handled elsewhere, later).
All time is VIDEO time (frame_index / fps), never wall-clock time.
"""
from collections import defaultdict, deque, namedtuple
from dataclasses import dataclass, field
import math
import cv2
import numpy as np


Pt = namedtuple("Pt", "t cx cy fx fy w h conf box")


@dataclass
class Event:
    kind: str          # "intrusion" | "loitering" | "vehicle_interaction"
    track_id: int
    t: float
    detail: str = ""
    other_id: int = None   # vehicle id for interaction alerts


@dataclass
class RuleConfig:
    zones: list = field(default_factory=list)  # list of polygons [(x, y), ...]
    min_track_age: float = 1.0       # s: ignore objects seen for less than this
    loiter_seconds: float = 20.0     # s a person stays in a small area
    loiter_radius: float = 80.0      # px fallback if loiter_radius_frac == 0
    parked_seconds: float = 30.0     # s a vehicle must stay still to become "parked"
    parked_move_px: float = 15.0     # px fallback if parked_move_frac == 0
    interact_seconds: float = 5.0    # s a person stays next to a parked vehicle
    interact_margin: float = 40.0    # px fallback if interact_margin_frac == 0
    cooldown: float = 60.0           # s between repeated alerts, same key
    history_seconds: float = 120.0   # how long positions are kept in memory

    # Relative thresholds (object box size). Set a frac to 0 to use the px fallback.
    loiter_radius_frac: float = 0.8      # of the person's median height
    parked_move_frac: float = 0.12       # of the vehicle's median box size
    parked_leave_frac: float = 0.40      # of box size: must move this far to leave
    interact_margin_frac: float = 0.25   # of the vehicle width
    vehicle_ground_frac: float = 0.30    # bottom band of the vehicle box (ground)

    # Hysteresis / missing detections (video seconds)
    parked_gap_seconds: float = 2.0      # keep "parked" through missed frames
    parked_leave_seconds: float = 2.0    # must stay away this long to unpark
    interact_gap_seconds: float = 1.5    # keep proximity timer through short gaps
    owner_grace_seconds: float = 6.0     # ignore people who appear next to a car
    max_obs_gap: float = 2.0             # max hole inside a time window
    dist_percentile: float = 90.0        # robust stand-in for max()
    min_track_conf: float = 0.45         # mean confidence required on a window
    spatial_dedup_px: float = 80.0       # suppress same-kind alerts near a recent one


def _percentile(values, p):
    """Linear percentile; p in [0, 100]."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (p / 100.0) * (len(s) - 1)
    i = int(math.floor(k))
    j = min(i + 1, len(s) - 1)
    f = k - i
    return s[i] * (1.0 - f) + s[j] * f


def _median(values):
    return _percentile(values, 50.0)


def _box_size(box):
    return max(box[2] - box[0], box[3] - box[1])


class RuleEngine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.zones = [np.array(z, dtype=np.int32) for z in cfg.zones]
        self.history = defaultdict(deque)   # id -> deque[Pt]
        self.first_seen = {}                # id -> t of first appearance
        self.last_seen = {}                 # id -> t of last appearance
        self.parked = {}                    # id -> box (kept for drawing in main.py)
        self._parked_state = {}             # id -> {box, ref, size, last_seen, moving_since}
        self.near_since = {}                # (person_id, vehicle_id) -> t start
        self.near_last = {}                 # (person_id, vehicle_id) -> t last near
        self.last_fired = {}                # (kind, id, other_id) -> t
        self.last_fired_pos = deque()       # (kind, x, y, t)
        self.owner_grace = set()            # person ids that spawned next to a vehicle

    # ------------------------------------------------------------ main entry
    def update(self, t, detections):
        c = self.cfg
        self._record(t, detections)
        self._update_parked(t, detections)

        people = [d for d in detections if d.kind == "person"
                  and t - self.first_seen[d.track_id] >= c.min_track_age
                  and d.conf >= c.min_track_conf]

        events = []
        for p in people:
            events += self._intrusion(t, p)
            events += self._loitering(t, p)
        events += self._interaction(t, people)
        return [e for e in events if self._allowed(e)]

    # --------------------------------------------------------------- history
    def _record(self, t, detections):
        for d in detections:
            tid = d.track_id
            x1, y1, x2, y2 = d.box
            is_new = tid not in self.first_seen
            self.history[tid].append(Pt(
                t, d.center[0], d.center[1], d.foot[0], d.foot[1],
                x2 - x1, y2 - y1, d.conf, d.box,
            ))
            if is_new:
                self.first_seen[tid] = t
                if d.kind == "person" and any(
                    self._near_vehicle(d, vbox) for vbox in self.parked.values()
                ):
                    self.owner_grace.add(tid)
            self.last_seen[tid] = t
        limit = self.cfg.history_seconds
        for tid in list(self.history):
            h = self.history[tid]
            while h and t - h[0].t > limit:
                h.popleft()
            if t - self.last_seen[tid] > limit:
                self.history.pop(tid, None)
                self.first_seen.pop(tid, None)
                self.last_seen.pop(tid, None)
                self.owner_grace.discard(tid)
                self._unpark(tid)

    def _entries(self, tid, t, seconds):
        return [p for p in self.history[tid] if t - p.t <= seconds]

    def _coverage_ok(self, entries, t, seconds):
        """True if the window is actually observed (no large holes)."""
        if len(entries) < 2:
            return False
        max_gap = self.cfg.max_obs_gap
        times = [p.t for p in entries]
        if times[0] > t - seconds + max_gap:
            return False
        if t - times[-1] > max_gap:
            return False
        for a, b in zip(times, times[1:]):
            if b - a > max_gap:
                return False
        return True

    def _mean_conf(self, entries):
        if not entries:
            return 0.0
        return sum(p.conf for p in entries) / len(entries)

    def _threshold(self, frac, px, size):
        return frac * size if frac > 0 else px

    # ----------------------------------------------------------------- parked
    def _unpark(self, vid):
        self.parked.pop(vid, None)
        self._parked_state.pop(vid, None)

    def _is_still_candidate(self, tid, t, d):
        """Used only to *enter* parked state (robust, needs a full window)."""
        c = self.cfg
        if t - self.first_seen[tid] < c.parked_seconds:
            return False
        entries = self._entries(tid, t, c.parked_seconds)
        if not self._coverage_ok(entries, t, c.parked_seconds):
            return False
        if self._mean_conf(entries) < c.min_track_conf:
            return False
        xs, ys = [p.cx for p in entries], [p.cy for p in entries]
        mx, my = _median(xs), _median(ys)
        dists = [math.hypot(x - mx, y - my) for x, y in zip(xs, ys)]
        size = _median([max(p.w, p.h) for p in entries]) or _box_size(d.box)
        limit = self._threshold(c.parked_move_frac, c.parked_move_px, size)
        return _percentile(dists, c.dist_percentile) < limit

    def _update_parked(self, t, detections):
        c = self.cfg
        vehicles = [d for d in detections if d.kind == "vehicle"]
        seen = set()

        for d in vehicles:
            vid = d.track_id
            seen.add(vid)
            st = self._parked_state.setdefault(vid, {
                "box": d.box,
                "ref": None,
                "size": _box_size(d.box),
                "last_seen": t,
                "moving_since": None,
            })
            st["box"] = d.box
            st["last_seen"] = t
            st["size"] = _box_size(d.box)

            if vid not in self.parked:
                if self._is_still_candidate(vid, t, d):
                    entries = self._entries(vid, t, c.parked_seconds)
                    st["ref"] = (_median([p.cx for p in entries]),
                                 _median([p.cy for p in entries]))
                    st["moving_since"] = None
                    self.parked[vid] = d.box
                continue

            # Already parked: keep it unless it clearly leaves the reference.
            self.parked[vid] = d.box
            ref = st["ref"] or d.center
            dist = math.hypot(d.center[0] - ref[0], d.center[1] - ref[1])
            leave = self._threshold(c.parked_leave_frac, c.parked_move_px * 3, st["size"])
            if dist > leave:
                if st["moving_since"] is None:
                    st["moving_since"] = t
                elif t - st["moving_since"] >= c.parked_leave_seconds:
                    self._unpark(vid)
            else:
                st["moving_since"] = None

        for vid in list(self.parked):
            if vid in seen:
                continue
            st = self._parked_state.get(vid)
            if st is None or t - st["last_seen"] > c.parked_gap_seconds:
                self._unpark(vid)

    # ----------------------------------------------------------------- rules
    def _intrusion(self, t, p):
        for i, z in enumerate(self.zones):
            if cv2.pointPolygonTest(z, (float(p.foot[0]), float(p.foot[1])), False) >= 0:
                return [Event("intrusion", p.track_id, t, f"person in zone {i}")]
        return []

    def _loitering(self, t, p):
        c = self.cfg
        if t - self.first_seen[p.track_id] < c.loiter_seconds:
            return []
        entries = self._entries(p.track_id, t, c.loiter_seconds)
        if not self._coverage_ok(entries, t, c.loiter_seconds):
            return []
        if self._mean_conf(entries) < c.min_track_conf:
            return []
        xs, ys = [e.fx for e in entries], [e.fy for e in entries]
        mx, my = _median(xs), _median(ys)
        dists = [math.hypot(x - mx, y - my) for x, y in zip(xs, ys)]
        height = _median([e.h for e in entries]) or max(p.box[3] - p.box[1], 1.0)
        radius = self._threshold(c.loiter_radius_frac, c.loiter_radius, height)
        if _percentile(dists, c.dist_percentile) < radius:
            return [Event("loitering", p.track_id, t, f"> {c.loiter_seconds:.0f}s in small area")]
        return []

    def _near_vehicle(self, person, vbox):
        """Person feet vs the ground band of the vehicle box (not full 2D overlap)."""
        c = self.cfg
        x1, y1, x2, y2 = vbox
        w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        margin = self._threshold(c.interact_margin_frac, c.interact_margin, w)
        fx, fy = person.foot
        band_top = y2 - c.vehicle_ground_frac * h
        return (x1 - margin <= fx <= x2 + margin and
                band_top - margin <= fy <= y2 + margin)

    def _interaction(self, t, people):
        c, events = self.cfg, []
        for p in people:
            if p.track_id in self.owner_grace:
                if t - self.first_seen[p.track_id] < c.owner_grace_seconds:
                    continue
            for vid, vbox in self.parked.items():
                if not self._near_vehicle(p, vbox):
                    continue
                key = (p.track_id, vid)
                self.near_last[key] = t
                start = self.near_since.setdefault(key, t)
                if t - start >= c.interact_seconds:
                    events.append(Event(
                        "vehicle_interaction", p.track_id, t,
                        f"near parked vehicle {vid}", other_id=vid,
                    ))

        keep_since, keep_last = {}, {}
        for key, start in self.near_since.items():
            last = self.near_last.get(key, start)
            if t - last <= c.interact_gap_seconds:
                keep_since[key] = start
                keep_last[key] = last
        self.near_since, self.near_last = keep_since, keep_last
        return events

    # -------------------------------------------------------------- cooldown
    def _track_xy(self, tid):
        h = self.history.get(tid)
        if not h:
            return None
        p = h[-1]
        return (p.fx, p.fy)

    def _allowed(self, e):
        c = self.cfg
        key = (e.kind, e.track_id, e.other_id)
        if e.t - self.last_fired.get(key, -1e9) < c.cooldown:
            return False

        pos = self._track_xy(e.track_id)
        if pos is not None:
            while self.last_fired_pos and e.t - self.last_fired_pos[0][3] > c.cooldown:
                self.last_fired_pos.popleft()
            for kind, x, y, ft in self.last_fired_pos:
                if kind != e.kind:
                    continue
                if math.hypot(pos[0] - x, pos[1] - y) <= c.spatial_dedup_px:
                    return False

        self.last_fired[key] = e.t
        if pos is not None:
            self.last_fired_pos.append((e.kind, pos[0], pos[1], e.t))
        return True
