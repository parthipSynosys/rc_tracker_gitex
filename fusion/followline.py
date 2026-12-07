"""FOLLOW LINE mode: the car drives the line on its own (demo while no customer is playing).

Checkpoints sit at FOLLOW_CHECKPOINTS % of the route length. The car must reach them in order; each one it reaches
is returned once by update() (monitor.py shows a popup + toast). Reaching the first one again starts a new round.
Pure Python (testable), fed once per camera frame with the marker position - never guessed when the marker is lost.
"""
import math
from collections import deque
from datetime import datetime

import config as C
from finish import _seg_dist


class Checkpoint:
    def __init__(self, index, pct, label, message, px):
        self.index, self.pct, self.label, self.message = index, pct, label, message
        self.px = px                  # camera px on the route
        self.reached_at = None        # datetime when reached this round (None = not yet)


def point_at(track, pct):
    """Camera px at pct % of the route length (closed track: the loop includes the closing segment)."""
    pts = list(track.points)
    if track.closed and len(pts) >= 3:
        pts.append(pts[0])
    if len(pts) < 2:
        return pts[0] if pts else None
    seg = [math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])]
    goal = max(0.0, min(100.0, pct)) / 100.0 * sum(seg)
    for (a, b), d in zip(zip(pts[:-1], pts[1:]), seg):
        if goal <= d:
            u = 0.0 if d == 0 else goal / d
            return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u
        goal -= d
    return pts[-1]


class FollowLine:
    def __init__(self, track=None, checkpoints=None):
        self.last_seen = None         # datetime the marker was last seen (vehicle card: Last Update)
        self.idle_since = None        # datetime the car stopped while seen (Status: Idling from ...)
        self.set_track(track, checkpoints)

    def observe(self, seen, moving, when=None):
        """Per camera frame, for the vehicle card: marker seen? car moving?"""
        when = when or datetime.now()
        if not seen:
            return
        self.last_seen = when
        if moving:
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = when

    def set_track(self, track, checkpoints=None):
        spec = C.FOLLOW_CHECKPOINTS if checkpoints is None else checkpoints
        self.points = []
        if track is not None and track.points:
            self.points = [Checkpoint(i, pct, label, msg, point_at(track, pct))
                           for i, (pct, label, msg) in enumerate(spec)]
        self.reset()

    def reset(self):
        """Fresh start (switch turned on): nothing reached, first checkpoint next."""
        for p in self.points:
            p.reached_at = None
        self.next = 0                 # index of the checkpoint to reach next
        self.rounds = 0               # completed rounds (all checkpoints reached)
        self.log = deque(maxlen=20)   # (datetime, Checkpoint) of every reach, oldest first (activity list)
        self._prev = None             # previous seen position (passing a checkpoint between two frames)

    @property
    def done(self):
        return sum(p.reached_at is not None for p in self.points)

    def update(self, pos_px, cm_per_px, when=None):
        """One camera frame. Returns the Checkpoint reached in this frame, else None."""
        if pos_px is None or not cm_per_px or not self.points:
            self._prev = None         # marker lost: no pass across the gap when it reappears
            return None
        prev, self._prev = self._prev, pos_px
        cp = self.points[self.next]
        if _seg_dist(prev or pos_px, pos_px, cp.px) * cm_per_px > C.FOLLOW_REACH_CM:
            return None
        if cp.index == 0:             # new round: the earlier ticks are cleared
            for p in self.points:
                p.reached_at = None
        cp.reached_at = when or datetime.now()
        self.log.append((cp.reached_at, cp))
        self.next = (self.next + 1) % len(self.points)
        if self.next == 0:
            self.rounds += 1
        return cp

    def zone(self, pos_px, cm_per_px):
        """The checkpoint the car is near (within FOLLOW_ZONE_CM), else None."""
        if pos_px is None or not cm_per_px:
            return None
        near = [(math.dist(pos_px, p.px) * cm_per_px, p) for p in self.points]
        near = [(d, p) for d, p in near if d <= C.FOLLOW_ZONE_CM]
        return min(near, key=lambda dp: dp[0])[1] if near else None
