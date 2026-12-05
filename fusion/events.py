"""Acceleration / braking / cornering events from the motion sensor. Pure Python (no OpenCV).

Fed one reading at a time by monitor.py with ImuState values: the smoothed forward acceleration
(cm/s^2, + = speeding up), the smoothed sideways acceleration (cm/s^2), the smoothed turn rate
(deg/s, + = left), their timestamp and whether the car is REVERSING. The event values come from the
sensor only; the camera only says whether the car stands still / clearly moves / turns (gates below).

Physics: acceleration = speed going up (+), braking = speed going down (-). A drop from +15 to +10
is still accelerating and ~0 is cruising - neither is braking.

- Acceleration event: starts when accel > ACCEL_NORMAL_MIN; braking event: accel < -BRAKE_NORMAL_MIN.
  A braking peak is capped at BRAKE_PEAK_MAX (stored, shown and logged at most that; reaching it = HARD).
  Acceleration and cornering peaks are not capped.
  It ends when the value comes back inside EVENT_HYST x its start threshold, and is kept only if it
  lasted >= EVENT_MIN_DURATION_S. Level from the event's peak, separate settings per type:
  NORMAL < *_MEDIUM_MIN <= MEDIUM < *_HARD_MIN <= HARD.
- Cornering event: turning (|turn rate| > TURN_THRESHOLD_DPS) AND the acceleration during the turn,
  max(|forward|, |sideways|), >= CORNER_MEDIUM_MIN. It ends when either drops away: the turn rate
  inside TURN_HYST_FRACTION x the turn threshold, or the acceleration inside EVENT_HYST x
  CORNER_MEDIUM_MIN. Kept only if it lasted >= EVENT_MIN_DURATION_S. MEDIUM, or HARD from
  CORNER_HARD_MIN; no NORMAL level (turning gently is not an event). The turn angle is the turn rate
  added up over the event only. Cornering runs on its own: an acceleration / braking event during a
  corner still counts as well.
- No events while REVERSING (the forward axis reads backwards then); one in progress is dropped.
- Standing still (is_stationary(): camera STOPPED and the marker not rotating, else no motor vibration):
  no event starts, and one in progress ends there (kept or not by the usual rules). After REZERO_STILL_S
  of standing still `rezero_due` is True: monitor.py then lets imu_reader re-measure the resting offsets.
- Offset warning: standing still with the accel / turn rate above the event start thresholds for
  OFFSET_WARN_S (SENSOR OFFSET - re-zeroing) pauses events. It clears when the values settle at rest,
  as soon as the car clearly moves (is_moving()), and after OFFSET_WARN_MAX_S at the latest.
- Plausibility: acceleration / braking events longer than EVENT_MAX_DURATION_S are discarded (a sensor
  offset, not driving) and a new one only starts once the value has dropped back first. Corners longer
  than CORNER_MAX_DURATION_S or turning more than CORNER_MAX_DEG are fine while the camera sees the car
  turn the same way (long bends on the oval); without that confirmation the corner ends at the limit
  (discarded unless the camera confirmed it beyond the limit) and a new one may start straight away.
- Sensor clock: a jump back (millis() restart) or a gap > IMU_GAP_S drops the events in progress and
  restarts the timers, so nothing hangs on the old clock.
- Driving game: start_game() clears counts / table and counts from then on (also into a per-game CSV);
  end_game() finishes the events in progress (counted) and stops counting. While not counting
  (counting = False, monitor.py outside a game) events are still detected, shown live and written to the
  run's CSV, but they don't change the counts, the table or the score.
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
PAUSE_OFFSET, PAUSE_DISCONNECTED, PAUSE_REVERSING = ("sensor offset (re-zeroing)", "sensor disconnected",
                                                     "reversing")

# start: wall-clock "HH:MM:SS.s" | kind: ACCEL / BRAKE / CORNER | peak: cm/s^2, always positive | duration: s
# direction: LEFT / RIGHT, angle: degrees turned (positive) - both None for ACCEL / BRAKE
# t_start / t_peak / t_end: sample clock (s)
Event = namedtuple("Event", "start kind level peak duration direction angle t_start t_peak t_end wall",
                   defaults=(None,))   # wall: epoch s at the start (where the map puts its dot)
Ongoing = namedtuple("Ongoing", "kind level peak elapsed start")
CornerOngoing = namedtuple("CornerOngoing", "direction level peak angle elapsed start")
# one EVENT LOG table row; ongoing = still in progress (drawn dimmed at the top)
Row = namedtuple("Row", "start kind label level peak duration ongoing")

Thresholds = namedtuple("Thresholds", "accel_min accel_medium accel_hard brake_min brake_medium brake_hard "
                                      "hyst min_duration glitch glitch_hold "
                                      "corner_medium corner_hard turn turn_hyst "
                                      "max_duration corner_max_duration corner_max_deg rezero_still offset_warn "
                                      "offset_warn_max gap brake_peak_max",
                        defaults=(C.CORNER_MEDIUM_MIN, C.CORNER_HARD_MIN, C.TURN_THRESHOLD_DPS,
                                  C.TURN_HYST_FRACTION, C.EVENT_MAX_DURATION_S, C.CORNER_MAX_DURATION_S,
                                  C.CORNER_MAX_DEG, C.REZERO_STILL_S, C.OFFSET_WARN_S, C.OFFSET_WARN_MAX_S,
                                  C.IMU_GAP_S, C.BRAKE_PEAK_MAX))

CSV_HEADER = ["time", "type", "level", "peak_cms2", "duration_s", "direction", "turn_deg"]
EXPORT_HEADER = ["date"] + CSV_HEADER   # DOWNLOAD CSV: same columns with the date in front


def thresholds_from_config():
    return Thresholds(C.ACCEL_NORMAL_MIN, C.ACCEL_MEDIUM_MIN, C.ACCEL_HARD_MIN,
                      C.BRAKE_NORMAL_MIN, C.BRAKE_MEDIUM_MIN, C.BRAKE_HARD_MIN,
                      C.EVENT_HYST, C.EVENT_MIN_DURATION_S, C.EVENT_GLITCH_CM_S2, C.EVENT_GLITCH_HOLD_S,
                      C.CORNER_MEDIUM_MIN, C.CORNER_HARD_MIN, C.TURN_THRESHOLD_DPS, C.TURN_HYST_FRACTION,
                      C.EVENT_MAX_DURATION_S, C.CORNER_MAX_DURATION_S, C.CORNER_MAX_DEG,
                      C.REZERO_STILL_S, C.OFFSET_WARN_S, C.OFFSET_WARN_MAX_S, C.IMU_GAP_S, C.BRAKE_PEAK_MAX)


def _seen(kin):
    return kin is not None and kin.pos_px is not None


def camera_turn(kin):
    """Turn rate the camera sees (deg/s, + = left, from the marker's facing angle), None off camera / unknown."""
    return getattr(kin, "facing_rate", None) if _seen(kin) else None


def is_stationary(kin, imu):
    """Car standing still. Marker seen: camera STOPPED and the marker not rotating (turning on the spot or
    crawling round a bend is real motion the gyro feels). Off camera: the sensor feels no motor vibration
    (ImuState.still - vibration only, so a gyro bias or tilt can't fake motion)."""
    if _seen(kin):
        rot = camera_turn(kin)
        return kin.state == STOPPED and (rot is None or abs(rot) < C.STILL_MAX_ROT_DPS)
    return imu is not None and imu.still


def is_moving(kin, imu):
    """Car clearly moving: camera speed above the STOPPED band, or motor vibration on the sensor."""
    if _seen(kin) and kin.speed > C.STOP_SPEED + C.STOP_HYST:
        return True
    return imu is not None and not imu.still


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


def csv_row(e):
    """One finished Event as written to the events CSV (and the DOWNLOAD CSV export)."""
    return [e.start, NAMES[e.kind], e.level, f"{e.peak:.1f}", f"{e.duration:.2f}",
            e.direction or "", "" if e.angle is None else f"{e.angle:.0f}"]


def export_dir():
    """Where DOWNLOAD CSV saves: EVENT_EXPORT_DIR, or logs/imu if that folder is missing."""
    d = getattr(C, "EVENT_EXPORT_DIR", None)
    return d if d and os.path.isdir(d) else C.IMU_LOG_DIR


def export_csv(det, directory, now=None, score=None, game=None, ended=None):
    """Write every event since the last reset / game start (oldest first), then a summary (counts per type x
    level and the thresholds used) and, with score (fusion/score.Score), the score breakdown, to
    <directory>/events_export_<YYYYMMDD_HHMMSS>.csv. game: game number for the score section, ended: how the
    game ended ("finish" / "button" / "running"). An existing
    file is never overwritten (_2, _3 ... is added). Returns (number of events, path); raises OSError if it
    can't be written."""
    th = det.th
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    os.makedirs(directory, exist_ok=True)
    n = 1
    while True:
        path = os.path.join(directory, f"events_export_{stamp}" + (f"_{n}" if n > 1 else "") + ".csv")
        try:
            f = open(path, "x", newline="", encoding="utf-8")   # "x": fails if the file exists
            break
        except FileExistsError:
            n += 1
    try:
        with f:
            w = csv.writer(f)
            w.writerow(EXPORT_HEADER)
            for date, e in det.run_events:
                w.writerow([date] + csv_row(e))
            w.writerow([])
            w.writerow(["summary", "type", "level", "count"])
            for kind in TYPES:
                for lv in (CORNER_LEVELS if kind == CORNER else LEVELS):
                    w.writerow(["", NAMES[kind], lv, det.count(kind, lv)])
                w.writerow(["", NAMES[kind], "Total", det.count(kind)])
            w.writerow([])
            w.writerow(["thresholds", "type", "level", "min_cms2"])
            for kind, values in ((ACCEL, (th.accel_min, th.accel_medium, th.accel_hard)),
                                 (BRAKE, (th.brake_min, th.brake_medium, th.brake_hard)),
                                 (CORNER, (th.corner_medium, th.corner_hard))):
                for lv, v in zip(CORNER_LEVELS if kind == CORNER else LEVELS, values):
                    w.writerow(["", NAMES[kind], lv, f"{v:g}"])
            w.writerow(["", NAMES[BRAKE], "peak max", f"{th.brake_peak_max:g}"])
            if score is not None:
                w.writerow([])
                w.writerow(["score" + (f" game {game}" if game else ""), "category", "kept", "available",
                            "lost", "detail"])
                for c in score.categories:
                    w.writerow(["", c.name, "--" if c.kept is None else c.kept, c.available,
                                "" if c.lost is None else c.lost, c.detail])
                w.writerow(["", "Total", "--" if score.total is None else score.total, score.available, "", ""])
                if ended:
                    w.writerow(["", "ended", ended, "", "", ""])
    except BaseException:
        try:
            os.remove(path)   # no half-written file left behind
        except OSError:
            pass
        raise
    return len(det.run_events), path


def log_rows(det, n):
    """The EVENT LOG table: events in progress first (newest corner, then acceleration / braking),
    then finished events newest first; at most n rows."""
    rows = []
    if det is None:
        return rows
    if not getattr(det, "counting", True):   # outside a game: only the game's finished events
        return [Row(e.start, e.kind, event_label(e), e.level, e.peak, e.duration, False) for e in det.events][:n]
    c = det.corner
    if c is not None:
        rows.append(Row(c.start, CORNER, f"{NAMES[CORNER]} {c.direction} {c.angle:.0f} deg", c.level, c.peak,
                        c.elapsed, True))
    o = det.ongoing
    if o is not None:
        rows.append(Row(o.start, o.kind, NAMES[o.kind], o.level, o.peak, o.elapsed, True))
    for e in det.events:
        if len(rows) >= n:
            break
        rows.append(Row(e.start, e.kind, event_label(e), e.level, e.peak, e.duration, False))
    return rows[:n]


class EventDetector:
    def __init__(self, log_path=None, thresholds=None):
        """log_path: the one CSV that every finished event is appended to (None = no file)."""
        self.th = thresholds or thresholds_from_config()
        self.log_path = log_path
        self._file = self._csv = None
        self.disconnected = False         # set by monitor.py while the sensor is gone
        self.counting = True              # finished events go into counts / table (False: outside a game)
        self.game_log_path = None         # per-game CSV (start_game)
        self._gfile = self._gcsv = None
        self.reset()

    def _clear_counts(self):
        self.events = deque(maxlen=200)   # finished events of all types, newest first
        self.run_events = []              # every finished event since the reset, oldest first: (date, Event)
        self.counts = {(k, lv): 0 for k in TYPES for lv in LEVELS}
        self.corner_counts = {(lv, d): 0 for lv in CORNER_LEVELS for d in (LEFT, RIGHT)}
        self.last_corner = None           # newest finished cornering Event

    def start_game(self, log_path=None):
        """New game: clear counts / table (detection keeps going) and count from now on. An event already in
        progress started before the game: it is dropped and starts again from here if it still lasts.
        log_path: CSV for this game's events (None = none)."""
        self._clear_counts()
        self._cur = self._corner = None
        self._close_game_log()
        self.game_log_path, self.counting = log_path, True

    def end_game(self):
        """END GAME: events in progress are finished now (counted by the usual rules), then counting stops.
        Returns the events finished here."""
        done = self._end_all(self.t) if self.t is not None else []
        self.counting = False
        self._close_game_log()
        return done

    def reset(self):
        """Clear events and counts (RESET button / key r). The CSV keeps going."""
        self._clear_counts()
        self.accel = 0.0                  # latest accepted smoothed forward accel, cm/s^2
        self.t = None                     # time of the latest accepted reading
        self.glitches = 0                 # readings ignored as spikes
        self.discarded = 0                # events thrown away as implausible (too long / too much turn)
        self.offset_warning = False       # standing still but the sensor reads motion: offset, re-zeroing
        self.reversing = False            # latest reading was taken while REVERSING
        self._cur = None                  # acceleration / braking event in progress (dict)
        self._corner = None               # cornering event in progress (dict)
        self._accel_block = None          # ACCEL / BRAKE: discarded as too long, no new one until it drops
        self._glitch_until = None
        self._still_since = None          # start of the current standing-still stretch
        self._offset_since = None         # standing still with offset-like values since
        self._warn_since = None           # offset warning shown since

    # ------------------------------------------------------------ live info
    @property
    def ongoing(self):
        """Ongoing(kind, level so far, peak so far, elapsed s, start) of the acceleration / braking event in
        progress once it has lasted EVENT_MIN_DURATION_S, else None."""
        c = self._cur
        if c is None or self.t is None or self.t - c["t0"] < self.th.min_duration:
            return None
        return Ongoing(c["kind"], level_of(c["kind"], c["peak"], self.th), c["peak"], self.t - c["t0"],
                       wall_str(c["wall"]))

    @property
    def corner(self):
        """CornerOngoing(direction, level, peak, angle deg, elapsed s, start) of the cornering event in progress
        once it has lasted EVENT_MIN_DURATION_S, else None."""
        c = self._corner
        if c is None or self.t is None or self.t - c["t0"] < self.th.min_duration:
            return None
        return CornerOngoing(LEFT if c["sign"] > 0 else RIGHT, level_of(CORNER, c["peak"], self.th),
                             c["peak"], abs(c["angle"]), self.t - c["t0"], wall_str(c["wall"]))

    @property
    def rezero_due(self):
        """True once the car has been standing still for REZERO_STILL_S (re-zero the sensor offsets now)."""
        return (self._still_since is not None and self.t is not None
                and self.t - self._still_since >= self.th.rezero_still)

    @property
    def pause_reason(self):
        """Why no events can come right now (None = they can)."""
        if self.disconnected:
            return PAUSE_DISCONNECTED
        if self.offset_warning:
            return PAUSE_OFFSET
        if self.reversing:
            return PAUSE_REVERSING
        return None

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
               stationary=False, moving=False, cam_yaw=None):
        """One reading. t: seconds (sensor clock), accel: smoothed forward cm/s^2,
        raw / side_raw: unsmoothed forward / sideways cm/s^2 for the glitch filter (default = smoothed),
        wall: epoch time of the reading (default now), reversing: car going backwards,
        yaw_rate: smoothed turn rate deg/s (+ = left), side: smoothed sideways cm/s^2,
        stationary: the car is standing still (is_stationary()), moving: it clearly moves (is_moving()),
        cam_yaw: turn rate the camera sees, deg/s + = left (camera_turn(); None = off camera).
        Returns the list of Events that just finished (usually empty; an acceleration / braking event
        and a cornering event can finish on the same reading)."""
        if self.t is not None and (t < self.t or t - self.t > self.th.gap):
            self._clock_restart()        # millis() restarted / long gap: the old timings are meaningless
        raw = accel if raw is None else raw
        side_raw = side if side_raw is None else side_raw
        if abs(raw) > self.th.glitch or abs(side_raw) > self.th.glitch:
            self.glitches += 1
            self._glitch_until = t + self.th.glitch_hold
            return []
        if self._glitch_until is not None and t < self._glitch_until:
            return []
        dt = 0.0 if self.t is None else max(0.0, min(t - self.t, self.th.gap))
        self.t, self.accel, self.reversing = t, accel, reversing
        self._update_still(t, stationary, moving, accel, yaw_rate)
        if stationary or self.offset_warning:   # standing still / sensor offset: end what runs, start nothing
            return self._end_all(t)
        if reversing:        # backwards: the forward axis can't tell braking from accelerating
            self._cur = self._corner = None
            return []
        wall = time.time() if wall is None else wall
        return [e for e in (self._update_accel(t, accel, wall),
                            self._update_corner(t, dt, accel, side, yaw_rate, wall, cam_yaw)) if e]

    def _clock_restart(self):
        self._cur = self._corner = self._accel_block = None
        self._glitch_until = self._still_since = self._offset_since = None
        self.t = None
        if self.offset_warning:
            self._warn_since = None       # restarted below on the new clock

    def _update_still(self, t, stationary, moving, accel, yaw_rate):
        """Standing-still bookkeeping: how long, and whether the sensor shows an offset meanwhile."""
        th = self.th
        if self.offset_warning:
            if self._warn_since is None:
                self._warn_since = t
            settled = (stationary and -th.brake_min * th.hyst < accel < th.accel_min * th.hyst
                       and abs(yaw_rate) < th.turn * th.turn_hyst)
            if settled or moving or t - self._warn_since >= th.offset_warn_max:
                self.offset_warning, self._warn_since, self._offset_since = False, None, None
        if not stationary:
            self._still_since = self._offset_since = None
            return
        if self._still_since is None:
            self._still_since = t
        if self.offset_warning:
            return
        if accel > th.accel_min or -accel > th.brake_min or abs(yaw_rate) > th.turn:
            if self._offset_since is None:
                self._offset_since = t
            if t - self._offset_since > th.offset_warn:
                self.offset_warning, self._warn_since = True, t
        else:
            self._offset_since = None

    def _end_all(self, t):
        """End the events in progress here (kept or discarded by the usual rules)."""
        done = []
        for c in (self._cur, self._corner):
            if c is not None and self._keep(c, t):
                done.append(self._finish(c, t))
        self._cur = self._corner = self._accel_block = None
        return done

    def _keep(self, c, t):
        """Long enough to be an event, and not so long / so much turn that it can only be a sensor offset."""
        if t - c["t0"] < self.th.min_duration:
            return False
        if not (self._plausible(c, t) or c.get("cam_ok")):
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

    def _peak(self, kind, value):
        """Event peak as stored: braking capped at brake_peak_max, acceleration as is."""
        return min(value, self.th.brake_peak_max) if kind == BRAKE else value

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
                v = self._peak(c["kind"], sign * accel)
                if v > c["peak"]:        # (capped braking: t_peak = when the cap was first reached)
                    c["peak"], c["t_peak"] = v, t
            else:                         # event over
                self._cur = None
                if self._keep(c, t):
                    done = self._finish(c, t)
        if self._cur is None and self._accel_block is None:  # (an acceleration can turn straight into braking)
            if accel > self.th.accel_min:
                self._cur = dict(kind=ACCEL, t0=t, wall=wall, peak=accel, t_peak=t)
            elif accel < -self.th.brake_min:
                self._cur = dict(kind=BRAKE, t0=t, wall=wall, peak=self._peak(BRAKE, -accel), t_peak=t)
        return done

    def _update_corner(self, t, dt, accel, side, yaw_rate, wall, cam_yaw):
        a = max(abs(accel), abs(side))   # acceleration during the turn
        done = None
        hard_enough = a > self.th.corner_medium * self.th.hyst
        c = self._corner
        if c is not None:
            turning = abs(yaw_rate) > self.th.turn * self.th.turn_hyst and yaw_rate * c["sign"] > 0
            if turning and hard_enough:   # still cornering
                c["angle"] += yaw_rate * dt
                if a > c["peak"]:
                    c["peak"], c["t_peak"] = a, t
                if not self._plausible(c, t):  # beyond the limits: only real if the camera sees the turn too
                    seen_turning = (cam_yaw is not None and cam_yaw * c["sign"] > 0
                                    and abs(cam_yaw) >= self.th.turn * self.th.turn_hyst)
                    if seen_turning:
                        c["cam_ok"] = True
                    else:                  # off camera / camera disagrees: end it here, a new one may start
                        self._corner = None
                        if self._keep(c, t):
                            done = self._finish(c, t)
            else:
                self._corner = None
                if self._keep(c, t):
                    done = self._finish(c, t)
        if self._corner is None and done is None and abs(yaw_rate) > self.th.turn and a >= self.th.corner_medium:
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
                  t - c["t0"], direction, angle, c["t0"], c["t_peak"], t, c["wall"])
        if self.counting:   # outside a game: detected and logged, but not counted
            self.events.appendleft(e)
            self.run_events.append((time.strftime("%Y-%m-%d", time.localtime(c["wall"])), e))
            self.counts[(kind, e.level)] += 1
            if kind == CORNER:
                self.corner_counts[(e.level, direction)] += 1
                self.last_corner = e
            self._log_game(e)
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
        self._csv.writerow(csv_row(e))
        self._file.flush()  # events are rare: write each one straight away

    def _log_game(self, e):
        if self.game_log_path is None:
            return
        if self._gcsv is None:
            os.makedirs(os.path.dirname(self.game_log_path) or ".", exist_ok=True)
            self._gfile = open(self.game_log_path, "w", newline="", encoding="utf-8")
            self._gcsv = csv.writer(self._gfile)
            self._gcsv.writerow(CSV_HEADER)
            print(f"Game event log: {self.game_log_path}")
        self._gcsv.writerow(csv_row(e))
        self._gfile.flush()

    def _close_game_log(self):
        if self._gfile is not None:
            self._gfile.close()
        self._gfile = self._gcsv = None

    def close(self):
        self._close_game_log()
        if self._file is not None:
            self._file.close()
            self._file = self._csv = None
