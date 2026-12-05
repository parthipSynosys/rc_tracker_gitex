"""Acceleration / braking / cornering events from the motion sensor. Pure Python (no OpenCV).

Fed one reading at a time by monitor.py with ImuState values: the smoothed forward acceleration
(cm/s^2, + = speeding up), the smoothed sideways acceleration (cm/s^2), the smoothed turn rate
(deg/s, + = left), their timestamp and whether the car is REVERSING. Sensor only: no camera speed,
so events work the same with the marker seen or lost.

Physics: acceleration = speed going up (+), braking = speed going down (-). A drop from +15 to +10
is still accelerating and ~0 is cruising - neither is braking.

- Acceleration event: starts when accel > ACCEL_NORMAL_MIN; braking event: accel < -BRAKE_NORMAL_MIN.
  It ends when the value comes back inside EVENT_HYST x its start threshold, and is kept only if it
  lasted >= EVENT_MIN_DURATION_S. Level from the event's peak, separate settings per type:
  NORMAL < *_MEDIUM_MIN <= MEDIUM < *_HARD_MIN <= HARD.
- Cornering event: turning (|turn rate| > TURN_THRESHOLD_DPS) AND the acceleration during the turn,
  max(|forward|, |sideways|), >= CORNER_MEDIUM_MIN. It ends when either drops away: the turn rate
  inside TURN_HYST_FRACTION x the turn threshold, or the acceleration inside EVENT_HYST x
  CORNER_MEDIUM_MIN. Kept only if it lasted >= EVENT_MIN_DURATION_S. MEDIUM, or HARD from
  CORNER_HARD_MIN; no NORMAL level (turning gently is not an event). The turn angle is the turn rate
  added up over the event only (short, so the gyro drift does not matter).
  Cornering runs on its own: an acceleration / braking event during a corner still counts as well.
- No events while REVERSING (the forward axis reads backwards then); one in progress is dropped.
- Standing still (camera STOPPED with the marker seen, else no motor vibration - see is_stationary()):
  no event starts, and one in progress ends there (kept or not by the usual rules). After REZERO_STILL_S
  of standing still `rezero_due` is True: monitor.py then lets imu_reader re-measure the resting offsets.
  Standing still with the accel / turn rate above the event start thresholds for OFFSET_WARN_S =
  `offset_warning` (SENSOR OFFSET - re-zeroing): no events until the values settle while standing still.
- Plausibility: acceleration / braking events longer than EVENT_MAX_DURATION_S and corners longer than
  CORNER_MAX_DURATION_S or turning more than CORNER_MAX_DEG are discarded (a sensor offset, not driving);
  a new one of that kind only starts once the value has dropped back first.
- Readings whose raw forward or sideways accel is bigger than EVENT_GLITCH_CM_S2 are ignored, and so
  is the smoothed tail of that spike for EVENT_GLITCH_HOLD_S.
"""
import csv
import os
import time
from collections import deque, namedtuple

import config as C
from kinematics import STOPPED

ACCEL, BRAKE, CORNER = "ACCEL", "BRAKE", "CORNER"
TYPES = (ACCEL, BRAKE, CORNER)
NAMES = {ACCEL: "Acceleration", BRAKE: "Braking", CORNER: "Cornering"}
NORMAL, MEDIUM, HARD = "NORMAL", "MEDIUM", "HARD"
LEVELS = (NORMAL, MEDIUM, HARD)
CORNER_LEVELS = (MEDIUM, HARD)
LEFT, RIGHT = "LEFT", "RIGHT"

# start: wall-clock "HH:MM:SS.s" | kind: ACCEL / BRAKE / CORNER | peak: cm/s^2, always positive | duration: s
# direction: LEFT / RIGHT, angle: degrees turned (positive) - both None for ACCEL / BRAKE
# t_start / t_peak / t_end: sample clock (s)
Event = namedtuple("Event", "start kind level peak duration direction angle t_start t_peak t_end")
Ongoing = namedtuple("Ongoing", "kind level peak elapsed")
CornerOngoing = namedtuple("CornerOngoing", "direction level peak angle elapsed")

Thresholds = namedtuple("Thresholds", "accel_min accel_medium accel_hard brake_min brake_medium brake_hard "
                                      "hyst min_duration glitch glitch_hold "
                                      "corner_medium corner_hard turn turn_hyst "
                                      "max_duration corner_max_duration corner_max_deg rezero_still offset_warn",
                        defaults=(C.CORNER_MEDIUM_MIN, C.CORNER_HARD_MIN, C.TURN_THRESHOLD_DPS,
                                  C.TURN_HYST_FRACTION, C.EVENT_MAX_DURATION_S, C.CORNER_MAX_DURATION_S,
                                  C.CORNER_MAX_DEG, C.REZERO_STILL_S, C.OFFSET_WARN_S))

CSV_HEADER = ["time", "type", "level", "peak_cms2", "duration_s", "direction", "turn_deg"]


def thresholds_from_config():
    return Thresholds(C.ACCEL_NORMAL_MIN, C.ACCEL_MEDIUM_MIN, C.ACCEL_HARD_MIN,
                      C.BRAKE_NORMAL_MIN, C.BRAKE_MEDIUM_MIN, C.BRAKE_HARD_MIN,
                      C.EVENT_HYST, C.EVENT_MIN_DURATION_S, C.EVENT_GLITCH_CM_S2, C.EVENT_GLITCH_HOLD_S,
                      C.CORNER_MEDIUM_MIN, C.CORNER_HARD_MIN, C.TURN_THRESHOLD_DPS, C.TURN_HYST_FRACTION,
                      C.EVENT_MAX_DURATION_S, C.CORNER_MAX_DURATION_S, C.CORNER_MAX_DEG,
                      C.REZERO_STILL_S, C.OFFSET_WARN_S)


def is_stationary(kin, imu):
    """Car standing still: the camera says STOPPED while it sees the marker; off camera, the sensor feels
    no motor vibration (ImuState.still - vibration only, so a gyro bias or tilt can't fake motion)."""
    if kin is not None and kin.pos_px is not None:
        return kin.state == STOPPED
    return imu is not None and imu.still


def level_of(kind, peak, th=None):
    """NORMAL / MEDIUM / HARD for a peak (cm/s^2, positive) of an event (CORNER: MEDIUM / HARD only)."""
    th = th or thresholds_from_config()
    if kind == CORNER:
        return HARD if peak >= th.corner_hard else MEDIUM
    medium, hard = (th.accel_medium, th.accel_hard) if kind == ACCEL else (th.brake_medium, th.brake_hard)
    return HARD if peak >= hard else (MEDIUM if peak >= medium else NORMAL)


def wall_str(wall):
    """Epoch seconds -> 'HH:MM:SS.s' (local time)."""
    lt = time.localtime(wall)
    return f"{lt.tm_hour:02d}:{lt.tm_min:02d}:{lt.tm_sec:02d}.{int(wall % 1 * 10)}"


def event_label(e):
    """'Acceleration' / 'Braking' / 'Cornering LEFT 85 deg'."""
    if e.kind == CORNER:
        return f"{NAMES[CORNER]} {e.direction} {e.angle:.0f} deg"
    return NAMES[e.kind]


class EventDetector:
    def __init__(self, log_path=None, thresholds=None):
        """log_path: the one CSV that every finished event is appended to (None = no file)."""
        self.th = thresholds or thresholds_from_config()
        self.log_path = log_path
        self._file = self._csv = None
        self.reset()

    def reset(self):
        """Clear events and counts (RESET button / key r). The CSV keeps going."""
        self.events = deque(maxlen=200)   # finished events of all types, newest first
        self.counts = {(k, lv): 0 for k in TYPES for lv in LEVELS}
        self.corner_counts = {(lv, d): 0 for lv in CORNER_LEVELS for d in (LEFT, RIGHT)}
        self.last_corner = None           # newest finished cornering Event
        self.accel = 0.0                  # latest accepted smoothed forward accel, cm/s^2
        self.t = None                     # time of the latest accepted reading
        self.glitches = 0                 # readings ignored as spikes
        self.discarded = 0                # events thrown away as implausible (too long / too much turn)
        self.offset_warning = False       # standing still but the sensor reads motion: offset, re-zeroing
        self._cur = None                  # acceleration / braking event in progress (dict)
        self._corner = None               # cornering event in progress (dict)
        self._accel_block = None          # ACCEL / BRAKE: discarded as too long, no new one until it drops
        self._corner_block = False        # same for cornering
        self._glitch_until = None
        self._still_since = None          # start of the current standing-still stretch
        self._offset_since = None         # standing still with offset-like values since

    # ------------------------------------------------------------ live info
    @property
    def ongoing(self):
        """Ongoing(kind, level so far, peak so far, elapsed s) of the acceleration / braking event in
        progress once it has lasted EVENT_MIN_DURATION_S, else None."""
        c = self._cur
        if c is None or self.t is None or self.t - c["t0"] < self.th.min_duration:
            return None
        return Ongoing(c["kind"], level_of(c["kind"], c["peak"], self.th), c["peak"], self.t - c["t0"])

    @property
    def corner(self):
        """CornerOngoing(direction, level, peak, angle deg, elapsed s) of the cornering event in progress
        once it has lasted EVENT_MIN_DURATION_S, else None."""
        c = self._corner
        if c is None or self.t is None or self.t - c["t0"] < self.th.min_duration:
            return None
        return CornerOngoing(LEFT if c["angle"] >= 0 else RIGHT, level_of(CORNER, c["peak"], self.th),
                             c["peak"], abs(c["angle"]), self.t - c["t0"])

    @property
    def rezero_due(self):
        """True once the car has been standing still for REZERO_STILL_S (re-zero the sensor offsets now)."""
        return (self._still_since is not None and self.t is not None
                and self.t - self._still_since >= self.th.rezero_still)

    def count(self, kind, level=None):
        """Events of one type (and level); level None = all levels."""
        if level is None:
            return sum(self.counts[(kind, lv)] for lv in LEVELS)
        return self.counts[(kind, level)]

    def corner_count(self, level=None, direction=None):
        """Cornering events of one level and / or direction (None = all)."""
        return sum(n for (lv, d), n in self.corner_counts.items()
                   if level in (None, lv) and direction in (None, d))

    # ------------------------------------------------------------ feeding
    def update(self, t, accel, raw=None, wall=None, reversing=False, yaw_rate=0.0, side=0.0, side_raw=None,
               stationary=False):
        """One reading. t: seconds (any monotonic clock), accel: smoothed forward cm/s^2,
        raw / side_raw: unsmoothed forward / sideways cm/s^2 for the glitch filter (default = smoothed),
        wall: epoch time of the reading (default now), reversing: car going backwards,
        yaw_rate: smoothed turn rate deg/s (+ = left), side: smoothed sideways cm/s^2,
        stationary: the car is standing still (is_stationary()).
        Returns the list of Events that just finished (usually empty; an acceleration / braking event
        and a cornering event can finish on the same reading)."""
        raw = accel if raw is None else raw
        side_raw = side if side_raw is None else side_raw
        if abs(raw) > self.th.glitch or abs(side_raw) > self.th.glitch:
            self.glitches += 1
            self._glitch_until = t + self.th.glitch_hold
            return []
        if self._glitch_until is not None and t < self._glitch_until:
            return []
        dt = 0.0 if self.t is None else max(0.0, min(t - self.t, 0.5))
        self.t, self.accel = t, accel
        self._update_still(t, stationary, accel, yaw_rate)
        if stationary or self.offset_warning:   # standing still / sensor offset: end what runs, start nothing
            return self._end_all(t)
        if reversing:        # backwards: the forward axis can't tell braking from accelerating
            self._cur = self._corner = None
            return []
        wall = time.time() if wall is None else wall
        return [e for e in (self._update_accel(t, accel, wall),
                            self._update_corner(t, dt, accel, side, yaw_rate, wall)) if e]

    def _update_still(self, t, stationary, accel, yaw_rate):
        """Standing-still bookkeeping: how long, and whether the sensor shows an offset meanwhile."""
        if not stationary:
            self._still_since = self._offset_since = None   # (a warning stays until it settles at rest)
            return
        if self._still_since is None:
            self._still_since = t
        th = self.th
        if self.offset_warning:   # settled = back well inside the start thresholds
            if (-th.brake_min * th.hyst < accel < th.accel_min * th.hyst
                    and abs(yaw_rate) < th.turn * th.turn_hyst):
                self.offset_warning, self._offset_since = False, None
            return
        if accel > th.accel_min or -accel > th.brake_min or abs(yaw_rate) > th.turn:
            if self._offset_since is None:
                self._offset_since = t
            if t - self._offset_since > th.offset_warn:
                self.offset_warning = True
        else:
            self._offset_since = None

    def _end_all(self, t):
        """End the events in progress here (kept or discarded by the usual rules)."""
        done = []
        for c in (self._cur, self._corner):
            if c is not None and self._keep(c, t):
                done.append(self._finish(c, t))
        self._cur = self._corner = None
        self._accel_block, self._corner_block = None, False
        return done

    def _keep(self, c, t):
        """Long enough to be an event, and not so long / so much turn that it can only be a sensor offset."""
        d = t - c["t0"]
        if d < self.th.min_duration:
            return False
        if not self._plausible(c, t):
            self.discarded += 1
            return False
        return True

    def _plausible(self, c, t):
        if c["kind"] == CORNER:
            return t - c["t0"] <= self.th.corner_max_duration and abs(c["angle"]) <= self.th.corner_max_deg
        return t - c["t0"] <= self.th.max_duration

    def _inside(self, kind, accel):
        """Still inside an ACCEL / BRAKE event (hysteresis)."""
        sign = 1 if kind == ACCEL else -1
        return sign * accel > (self.th.accel_min if kind == ACCEL else self.th.brake_min) * self.th.hyst

    def _update_accel(self, t, accel, wall):
        done = None
        if self._accel_block is not None and not self._inside(self._accel_block, accel):
            self._accel_block = None      # the implausible stretch is over
        c = self._cur
        if c is not None:
            sign = 1 if c["kind"] == ACCEL else -1
            if not self._plausible(c, t):     # far too long: an offset, not driving
                self._cur, self._accel_block = None, c["kind"]
                self.discarded += 1
            elif self._inside(c["kind"], accel):  # still inside the event
                if sign * accel > c["peak"]:
                    c["peak"], c["t_peak"] = sign * accel, t
            else:                         # event over
                self._cur = None
                if self._keep(c, t):
                    done = self._finish(c, t)
        if self._cur is None and self._accel_block is None:  # (an acceleration can turn straight into braking)
            if accel > self.th.accel_min:
                self._cur = dict(kind=ACCEL, t0=t, wall=wall, peak=accel, t_peak=t)
            elif accel < -self.th.brake_min:
                self._cur = dict(kind=BRAKE, t0=t, wall=wall, peak=-accel, t_peak=t)
        return done

    def _update_corner(self, t, dt, accel, side, yaw_rate, wall):
        a = max(abs(accel), abs(side))   # acceleration during the turn
        done = None
        hard_enough = a > self.th.corner_medium * self.th.hyst
        if self._corner_block and not (abs(yaw_rate) > self.th.turn * self.th.turn_hyst and hard_enough):
            self._corner_block = False    # the implausible stretch is over
        c = self._corner
        if c is not None:
            turning = abs(yaw_rate) > self.th.turn * self.th.turn_hyst and yaw_rate * c["sign"] > 0
            if turning and hard_enough:   # still cornering
                c["angle"] += yaw_rate * dt
                if a > c["peak"]:
                    c["peak"], c["t_peak"] = a, t
                if not self._plausible(c, t):  # too long / too much turn: an offset, not driving
                    self._corner, self._corner_block = None, True
                    self.discarded += 1
            else:
                self._corner = None
                if self._keep(c, t):
                    done = self._finish(c, t)
        if (self._corner is None and not self._corner_block
                and abs(yaw_rate) > self.th.turn and a >= self.th.corner_medium):
            self._corner = dict(kind=CORNER, t0=t, wall=wall, peak=a, t_peak=t, angle=yaw_rate * dt,
                                sign=1 if yaw_rate > 0 else -1)
        return done

    def cancel(self):
        """Drop the events in progress without recording them (e.g. the sensor disconnected)."""
        self._cur = self._corner = None

    def _finish(self, c, t):
        kind = c["kind"]
        direction = angle = None
        if kind == CORNER:
            direction, angle = (LEFT if c["sign"] > 0 else RIGHT), abs(c["angle"])
        e = Event(wall_str(c["wall"]), kind, level_of(kind, c["peak"], self.th), c["peak"],
                  t - c["t0"], direction, angle, c["t0"], c["t_peak"], t)
        self.events.appendleft(e)
        self.counts[(kind, e.level)] += 1
        if kind == CORNER:
            self.corner_counts[(e.level, direction)] += 1
            self.last_corner = e
        self._log(e)
        return e

    # ------------------------------------------------------------ CSV
    def _log(self, e):
        if self.log_path is None:
            return
        if self._csv is None:
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            self._file = open(self.log_path, "w", newline="", encoding="utf-8")
            self._csv = csv.writer(self._file)
            self._csv.writerow(CSV_HEADER)
            print(f"Event log: {self.log_path}")
        self._csv.writerow([e.start, NAMES[e.kind], e.level, f"{e.peak:.1f}", f"{e.duration:.2f}",
                            e.direction or "", "" if e.angle is None else f"{e.angle:.0f}"])
        self._file.flush()  # events are rare: write each one straight away

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = self._csv = None
