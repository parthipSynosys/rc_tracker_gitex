"""Driving game timer. Pure Python: every method takes `now` (time.perf_counter() seconds), so it is testable.

READY (no game yet) -> START -> RUNNING (countdown GAME_TIME_S -> 0:00) -> OVERTIME (keeps counting)
-> END -> FINISHED (time frozen) -> START -> the next game (number + 1).
"""
import math

import config as C

READY, RUNNING, OVERTIME, FINISHED = "READY", "RUNNING", "OVERTIME", "FINISHED"


class GameTimer:
    def __init__(self, duration=None):
        self.duration = C.GAME_TIME_S if duration is None else duration
        self.number = 0           # game number, + 1 at every START
        self.t_start = None
        self.t_end = None
        self.sensor = False       # set by monitor.py: the sensor was connected at some point during this game

    def start(self, now):
        self.number += 1
        self.t_start, self.t_end, self.sensor = now, None, False

    def end(self, now):
        if self.active(now):
            self.t_end = now

    def active(self, now):
        """A game is running (RUNNING or OVERTIME)."""
        return self.t_start is not None and self.t_end is None

    def elapsed(self, now):
        if self.t_start is None:
            return 0.0
        return max(0.0, (self.t_end if self.t_end is not None else now) - self.t_start)

    def state(self, now):
        if self.t_start is None:
            return READY
        if self.t_end is not None:
            return FINISHED
        return OVERTIME if self.elapsed(now) >= self.duration else RUNNING

    def remaining(self, now):
        """Seconds left (negative in overtime); frozen after END."""
        return self.duration - self.elapsed(now)

    def overtime(self, now):
        return max(0.0, self.elapsed(now) - self.duration)

    def clock(self, now):
        """Timer text: '0:30' counting down (whole seconds rounded up), '-0:04' in overtime (completed seconds)."""
        r = self.remaining(now)
        if r > 0:
            s = math.ceil(r - 1e-9)
            return f"{s // 60}:{s % 60:02d}"
        o = int(math.floor(-r + 1e-9))
        return f"-{o // 60}:{o % 60:02d}" if o >= 1 else "0:00"
