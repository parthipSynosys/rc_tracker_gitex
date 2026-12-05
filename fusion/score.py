"""Driving game score out of 100. Pure Python (testable): computed from one game's event counts and overtime.

Four categories, each starting full (config SCORE_POINTS): braking, acceleration, cornering lose
SCORE_DEDUCT points per event (by level), time loses TIME_PENALTY_POINTS for every completed
TIME_PENALTY_EVERY_S of overtime. A category never goes below 0; total = sum of the categories.
Without the sensor the three event categories (and the total) are unknown: kept = None ("--").
"""
import math
from collections import namedtuple

import config as C

# key: braking / acceleration / cornering / time | kept: points left (None = unknown, no sensor)
# lost: points lost (after the floor at 0) | detail: what cost points, e.g. "2 normal, 1 medium"
Category = namedtuple("Category", "key name kept available lost detail")
Score = namedtuple("Score", "total available categories")

CATEGORIES = (("braking", "Braking", "BRAKE"), ("acceleration", "Acceleration", "ACCEL"),
              ("cornering", "Cornering", "CORNER"), ("time", "Time", None))
_LEVELS = ("NORMAL", "MEDIUM", "HARD")


def time_points(overtime_s):
    """Time points kept for this much overtime (s): full within GAME_TIME_S, then - 1 per completed 4 s."""
    full = C.SCORE_POINTS["time"]
    steps = int(math.floor(max(0.0, overtime_s) / C.TIME_PENALTY_EVERY_S + 1e-9))
    return max(0, full - steps * C.TIME_PENALTY_POINTS)


def compute(counts, overtime_s=0.0, sensor=True):
    """counts: {(kind, level): n} with kind ACCEL / BRAKE / CORNER (EventDetector.counts).
    overtime_s: seconds past GAME_TIME_S. sensor False: event categories unknown. Returns a Score."""
    cats = []
    for key, name, kind in CATEGORIES:
        full = C.SCORE_POINTS[key]
        if kind is None:   # time
            kept = time_points(overtime_s)
            over = int(math.floor(max(0.0, overtime_s) + 1e-9))
            detail = (f"{over} s over: {C.TIME_PENALTY_POINTS:g} per {C.TIME_PENALTY_EVERY_S:g} s"
                      if overtime_s > 0 else "in time")
        elif not sensor:
            kept, detail = None, "needs the sensor"
        else:
            deduct = C.SCORE_DEDUCT[key]
            ns = [(lv, counts.get((kind, lv), 0)) for lv in _LEVELS if lv in deduct]
            kept = max(0, full - sum(n * deduct[lv] for lv, n in ns))
            detail = ", ".join(f"{n} {lv.lower()}" for lv, n in ns if n) or "no events"
        cats.append(Category(key, name, kept, full, None if kept is None else full - kept, detail))
    known = all(c.kept is not None for c in cats)
    return Score(sum(c.kept for c in cats) if known else None, sum(c.available for c in cats), cats)


def for_game(game, det, now):
    """Score of the current / last game (game: GameTimer, det: EventDetector); None before the first game."""
    if game is None or game.number == 0 or det is None:
        return None
    return compute(det.counts, game.overtime(now), game.sensor)


def detail_text(c):
    """'-13 (2 normal, 1 medium)' / 'no events' / '-1 (4 s over: 1 per 4 s)' for the SCORE card and export."""
    if c.kept is None:
        return c.detail
    return f"-{c.lost} ({c.detail})" if c.lost else c.detail
