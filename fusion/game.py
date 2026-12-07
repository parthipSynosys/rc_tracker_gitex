"""Driving game timer. Pure Python: every method takes `now` (time.perf_counter() seconds), so it is testable.

READY (no game yet) -> START -> RUNNING (countdown GAME_TIME_S -> 0:00) -> OVERTIME (keeps counting)
-> END (button, the car reached FINISH, or GAME_MAX_OVERTIME_S of overtime) -> FINISHED (time frozen) -> START -> the next game (number + 1).
GAME_AUTO_START: START arms the game (ARMED) and the timer starts when the car leaves the START zone.
"""
import math

import config as C

READY, ARMED, RUNNING, OVERTIME, FINISHED = "READY", "ARMED", "RUNNING", "OVERTIME", "FINISHED"
BY_FINISH, BY_BUTTON, BY_TIME = "finish", "button", "time"   # how a game ended (BY_TIME: overtime limit)


class GameTimer:
    def __init__(self, duration=None):
        self.duration = C.GAME_TIME_S if duration is None else duration
        self.number = 0           # game number, + 1 at every START (or arm)
        self.t_start = None
        self.t_end = None
        self.armed = False        # waiting for the car to leave START (GAME_AUTO_START)
        self.end_reason = None    # BY_FINISH / BY_BUTTON / BY_TIME once ended
        self.sensor = False       # set by monitor.py: the sensor was connected at some point during this game

    def arm(self):
        """START GAME with GAME_AUTO_START: new game number, timer not running yet."""
        self._prev = (self.t_start, self.t_end, self.end_reason, self.sensor)   # restored by cancel()
        self.number += 1
        self.armed, self.t_start, self.t_end, self.end_reason, self.sensor = True, None, None, None, False

    def start(self, now):
        """Timer starts now (a new game, or the armed one)."""
        if not self.armed:
            self.number += 1
            self.sensor = False
        self.armed, self.t_start, self.t_end, self.end_reason = False, now, None, None

    def cancel(self):
        """END while only armed: back to before this START."""
        if self.armed:
            self.armed = False
            self.number -= 1
            self.t_start, self.t_end, self.end_reason, self.sensor = self._prev

    def end(self, now, reason=BY_BUTTON):
        if self.active(now):
            self.t_end, self.end_reason = now, reason

    def active(self, now):
        """A game is running (RUNNING or OVERTIME)."""
        return self.t_start is not None and self.t_end is None

    def elapsed(self, now):
        if self.t_start is None:
            return 0.0
        return max(0.0, (self.t_end if self.t_end is not None else now) - self.t_start)

    def state(self, now):
        if self.armed:
            return ARMED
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

    def time_up(self, now, max_overtime):
        """Running and the overtime has reached `max_overtime` seconds (None = no limit)."""
        return max_overtime is not None and self.active(now) and self.overtime(now) >= max_overtime

    def clock(self, now):
        """Timer text: '0:30' counting down (whole seconds rounded up), '-0:04' in overtime (completed seconds)."""
        r = self.remaining(now)
        if r > 0:
            s = math.ceil(r - 1e-9)
            return f"{s // 60}:{s % 60:02d}"
        o = int(math.floor(-r + 1e-9))
        return f"-{o // 60}:{o % 60:02d}" if o >= 1 else "0:00"
