"""
rules.py - position history + the rules (intrusion, loitering, parked, interaction).

Input : t (video time in seconds) and a list of Detection objects for that frame.
Output: a list of Event objects (alerts are handled elsewhere, later).
All time is VIDEO time (frame_index / fps), never wall-clock time.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
import cv2
import numpy as np


@dataclass
class Event:
    kind: str          # "intrusion" | "loitering" | "vehicle_interaction"
    track_id: int
    t: float
    detail: str = ""


@dataclass
class RuleConfig:
    zones: list = field(default_factory=list)  # list of polygons [(x, y), ...]
    min_track_age: float = 1.0       # s: ignore objects seen for less than this
    loiter_seconds: float = 20.0     # s a person stays in a small area
    loiter_radius: float = 80.0      # px: "small area"
    parked_seconds: float = 30.0     # s a vehicle must stay still to be "parked"
    parked_move_px: float = 15.0     # px: max movement allowed for "still"
    interact_seconds: float = 5.0    # s a person stays next to a parked vehicle
    interact_margin: float = 40.0    # px: "next to" = box expanded by this margin
    cooldown: float = 60.0           # s between repeated alerts, same (kind, id)
    history_seconds: float = 120.0   # how long positions are kept in memory


def boxes_near(a, b, margin):
    """True if box a overlaps box b expanded by `margin` pixels."""
    return not (a[2] < b[0] - margin or a[0] > b[2] + margin or
                a[3] < b[1] - margin or a[1] > b[3] + margin)


class RuleEngine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.zones = [np.array(z, dtype=np.int32) for z in cfg.zones]
        self.history = defaultdict(deque)   # id -> deque[(t, cx, cy)]
        self.first_seen = {}                # id -> t of first appearance
        self.last_seen = {}                 # id -> t of last appearance
        self.parked = {}                    # id -> box (vehicles currently parked)
        self.near_since = {}                # (person_id, vehicle_id) -> t
        self.last_fired = {}                # (kind, id) -> t

    # ------------------------------------------------------------ main entry
    def update(self, t, detections):
        c = self.cfg
        self._record(t, detections)
        self.parked = self._find_parked(t, detections)

        # only trust people tracked for a minimum time (filters flicker)
        people = [d for d in detections if d.kind == "person"
                  and t - self.first_seen[d.track_id] >= c.min_track_age]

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
            self.history[tid].append((t, d.center[0], d.center[1]))
            self.first_seen.setdefault(tid, t)
            self.last_seen[tid] = t
        limit = self.cfg.history_seconds
        for tid in list(self.history):
            h = self.history[tid]
            while h and t - h[0][0] > limit:
                h.popleft()
            if t - self.last_seen[tid] > limit:      # object gone for good
                del self.history[tid], self.first_seen[tid], self.last_seen[tid]

    def _window(self, tid, t, seconds):
        """Positions (x, y) of a track during the last `seconds` seconds."""
        return [(x, y) for (pt, x, y) in self.history[tid] if t - pt <= seconds]

    # ----------------------------------------------------------------- rules
    def _find_parked(self, t, detections):
        c, parked = self.cfg, {}
        for d in detections:
            if d.kind != "vehicle":
                continue
            if t - self.first_seen[d.track_id] < c.parked_seconds:
                continue
            pts = self._window(d.track_id, t, c.parked_seconds)
            if len(pts) < 2:
                continue
            xs, ys = zip(*pts)
            if max(max(xs) - min(xs), max(ys) - min(ys)) < c.parked_move_px:
                parked[d.track_id] = d.box
        return parked

    def _intrusion(self, t, p):
        for i, z in enumerate(self.zones):
            if cv2.pointPolygonTest(z, (float(p.foot[0]), float(p.foot[1])), False) >= 0:
                return [Event("intrusion", p.track_id, t, f"person in zone {i}")]
        return []

    def _loitering(self, t, p):
        c = self.cfg
        if t - self.first_seen[p.track_id] < c.loiter_seconds:
            return []
        pts = self._window(p.track_id, t, c.loiter_seconds)
        if len(pts) < 2:
            return []
        mx = sum(x for x, _ in pts) / len(pts)
        my = sum(y for _, y in pts) / len(pts)
        if max(math.hypot(x - mx, y - my) for x, y in pts) < c.loiter_radius:
            return [Event("loitering", p.track_id, t, f"> {c.loiter_seconds:.0f}s in small area")]
        return []

    def _interaction(self, t, people):
        c, events, active = self.cfg, [], set()
        for p in people:
            for vid, vbox in self.parked.items():
                if boxes_near(p.box, vbox, c.interact_margin):
                    key = (p.track_id, vid)
                    active.add(key)
                    start = self.near_since.setdefault(key, t)
                    if t - start >= c.interact_seconds:
                        events.append(Event("vehicle_interaction", p.track_id, t,
                                            f"near parked vehicle {vid}"))
        # forget pairs that are no longer close (timer restarts next time)
        self.near_since = {k: v for k, v in self.near_since.items() if k in active}
        return events

    # -------------------------------------------------------------- cooldown
    def _allowed(self, e):
        key = (e.kind, e.track_id)
        if e.t - self.last_fired.get(key, -1e9) >= self.cfg.cooldown:
            self.last_fired[key] = e.t
            return True
        return False