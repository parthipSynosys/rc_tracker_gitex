"""JSON bodies for the kiosk backend (pure, testable). Everything is read from the existing objects - GameTimer,
EventDetector, score.for_game() - with their own names and formatting; nothing is recomputed differently.

Times: the game keeps time.perf_counter() seconds; they are turned into ISO-8601 local time with the UTC offset.
Every body passes json.dumps(allow_nan=False) (a non-finite number becomes null).
"""
import math
import time
from datetime import datetime

import score as S
from events import CORNER_LEVELS, LEVELS, TYPES
from game import ARMED, FINISHED, OVERTIME, READY, RUNNING

# GameTimer state -> status "state"; ARMED (waiting for the car to leave START) is a running attempt for the kiosk
_STATE = {READY: "IDLE", ARMED: "RUNNING", RUNNING: "RUNNING", OVERTIME: "OVERTIME", FINISHED: "FINISHED"}


def _num(v, nd=None):
    """Finite float (rounded to nd places), else None."""
    if v is None:
        return None
    v = float(v)
    if not math.isfinite(v):
        return None
    return round(v, nd) if nd is not None else v


def iso(perf_t, now_perf, wall_now=None):
    """perf_counter() seconds -> '2026-12-07T14:03:21.412+04:00' (None stays None)."""
    if perf_t is None:
        return None
    wall_now = time.time() if wall_now is None else wall_now
    return iso_wall(wall_now - (now_perf - perf_t))


def iso_wall(wall):
    return datetime.fromtimestamp(wall).astimezone().isoformat(timespec="milliseconds")


def score_dict(sc):
    if sc is None:
        return None
    return {"total": sc.total, "available": sc.available,
            "categories": [{"key": c.key, "name": c.name, "kept": c.kept, "available": c.available, "lost": c.lost,
                            "detail": c.detail} for c in sc.categories]}


def counts_dict(det):
    """{"BRAKE": {"NORMAL": 0, "MEDIUM": 0, "HARD": 1}, "ACCEL": {...}, "CORNER": {"MEDIUM": 0, "HARD": 2}}"""
    order = ("BRAKE", "ACCEL", "CORNER")
    return {k: {lv: int(det.counts.get((k, lv), 0)) for lv in (CORNER_LEVELS if k == "CORNER" else LEVELS)}
            for k in order if k in TYPES}


def event_dict(e):
    """One finished events.Event, like its events-CSV row (csv_row) but typed."""
    return {"time": e.start, "type": e.kind, "level": e.level, "peak_cms2": _num(e.peak, 1),
            "duration_s": _num(e.duration, 2), "direction": e.direction,
            "turn_deg": None if e.angle is None else int(round(e.angle))}


def result_payload(device_id, session_id, game, det, distance_cm, now, wall_now=None):
    """POST /api/device/results body for the game that just ended (call at the end of Monitor._end_game).
    game: GameTimer, det: EventDetector, distance_cm: cm driven in this game, now: time.perf_counter()."""
    wall_now = time.time() if wall_now is None else wall_now
    sc = S.for_game(game, det, now)
    return {
        "device_id": device_id,
        "session_id": session_id,
        "game_number": game.number,
        "started_at": iso(game.t_start, now, wall_now),
        "ended_at": iso(game.t_end if game.t_end is not None else now, now, wall_now),
        "end_reason": game.end_reason,
        "elapsed_s": _num(game.elapsed(now), 2),
        "overtime_s": _num(game.overtime(now), 2),
        "clock": game.clock(now),
        "sensor_connected": bool(game.sensor),
        "score": score_dict(sc),
        "counts": counts_dict(det),
        "events": [event_dict(e) for _, e in det.run_events],
        "distance_cm": _num(distance_cm, 1),
    }


def status_payload(device_id, session_id, game, det, now, countdown_left=None, sensor_connected=False,
                   camera_ok=True, wall_now=None):
    """POST /api/device/status body. countdown_left: whole seconds left of the kiosk countdown (None = none)."""
    g_state = game.state(now)
    state = "COUNTDOWN" if countdown_left is not None else _STATE.get(g_state, "IDLE")
    live = None
    if countdown_left is None and g_state in (RUNNING, OVERTIME, FINISHED):
        sc = S.for_game(game, det, now)
        live = None if sc is None else sc.total
    return {
        "device_id": device_id,
        "session_id": session_id,
        "state": state,
        "countdown_left": None if countdown_left is None else int(countdown_left),
        "clock": game.clock(now),
        "elapsed_s": _num(game.elapsed(now), 1),
        "live_score": live,
        "events": {k: int(det.count(k)) for k in ("BRAKE", "ACCEL", "CORNER")},
        "sensor_connected": bool(sensor_connected),
        "camera_ok": bool(camera_ok),
        "sent_at": iso_wall(time.time() if wall_now is None else wall_now),
    }
