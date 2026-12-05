"""When does a game reach FINISH? Pure Python (testable), fed once per camera frame by monitor.py.

FINISH counts only with the marker seen (camera position; never guessed from the sensor), and only after the
car has first left the START zone and then either driven GAME_MIN_DISTANCE_CM since START or (closed track)
covered GAME_MIN_PROGRESS_PCT of the track. So a lap with START = FINISH doesn't end at once.
"""
import math

import config as C

LEFT_START, FINISHED = "left_start", "finish"


class FinishWatcher:
    def __init__(self, start=None, finish=None, radius_cm=None, closed=False):
        self.arm(start, finish, radius_cm, closed)

    def arm(self, start, finish, radius_cm=None, closed=False):
        """New game. start / finish: camera px (None = no such point), radius_cm: zone radius, closed: loop track."""
        self.start, self.finish = start, finish
        self.radius = C.GAME_FINISH_RADIUS_CM if radius_cm is None else radius_cm
        self.closed = closed
        self.left_start = start is None   # no START point: nothing to leave
        self.distance = 0.0               # cm driven since START (camera)
        self.covered = 0.0                # % of a closed track covered since START (signed, either direction)
        self._last_dist = None            # previous kin.distance
        self._last_prog = None            # previous progress %

    def _far_enough(self):
        return (self.distance >= C.GAME_MIN_DISTANCE_CM
                or (self.closed and abs(self.covered) >= C.GAME_MIN_PROGRESS_PCT))

    def update(self, pos_px, cm_per_px, distance_cm=None, progress_pct=None):
        """One camera frame. pos_px: marker position (None = marker lost), cm_per_px: camera scale,
        distance_cm: kin.distance (driven so far, any origin), progress_pct: track progress 0..100 (None = none).
        Returns LEFT_START the first time the car leaves the START zone, FINISHED when it reaches FINISH, else None."""
        if distance_cm is not None:   # driven distance; a stats reset (r) restarts kin.distance: never negative
            if self._last_dist is not None and distance_cm >= self._last_dist:
                self.distance += distance_cm - self._last_dist
            self._last_dist = distance_cm
        if pos_px is None or not cm_per_px:
            return None               # marker lost: wait until it is seen again
        if progress_pct is not None:  # progress along the loop, wrapped (99 -> 1 = +2)
            if self._last_prog is not None:
                d = progress_pct - self._last_prog
                self.covered += (d + 50.0) % 100.0 - 50.0
            self._last_prog = progress_pct
        if not self.left_start:
            if math.dist(pos_px, self.start) * cm_per_px > self.radius:
                self.left_start = True
                return LEFT_START
            return None
        if (self.finish is not None and self._far_enough()
                and math.dist(pos_px, self.finish) * cm_per_px <= self.radius):
            return FINISHED
        return None
