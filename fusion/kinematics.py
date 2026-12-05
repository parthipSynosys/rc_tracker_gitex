"""Speed / acceleration / motion-state estimation. Pure Python: no OpenCV, no camera."""
import math
from collections import deque

import config as C

ACCELERATING = "ACCELERATING"
CRUISING = "CRUISING"
BRAKING = "BRAKING"
STOPPED = "STOPPED"
NO_SIGNAL = "NO SIGNAL"
NO_SENSOR = "NO SENSOR"   # MOTION_SOURCE = "sensor" but no readings are arriving
REVERSING = "REVERSING"   # moving opposite to the way the car faces (marker orientation)

LEFT = "LEFT"
RIGHT = "RIGHT"
STRAIGHT = "STRAIGHT"

CAMERA = "CAMERA"   # where the accelerating / braking / turning state comes from
IMU = "IMU"


def next_motion(prev, a, accel_thr, brake_thr):
    """ACCELERATING / BRAKING / CRUISING from acceleration a, with hysteresis
    (a state is kept until a falls inside HYST_FRACTION of its threshold)."""
    if prev == BRAKING and a < -brake_thr * C.HYST_FRACTION:
        return BRAKING
    if prev == ACCELERATING and a > accel_thr * C.HYST_FRACTION:
        return ACCELERATING
    if a < -brake_thr:
        return BRAKING
    if a > accel_thr:
        return ACCELERATING
    return CRUISING


def next_turn(prev, yaw_dps, thr):
    """LEFT / RIGHT / STRAIGHT from the turn rate (deg/s, left +), with hysteresis."""
    if prev == LEFT and yaw_dps > thr * C.TURN_HYST_FRACTION:
        return LEFT
    if prev == RIGHT and yaw_dps < -thr * C.TURN_HYST_FRACTION:
        return RIGHT
    if yaw_dps > thr:
        return LEFT
    if yaw_dps < -thr:
        return RIGHT
    return STRAIGHT


def marker_facing(corners, center=None):
    """Direction the car faces (radians, image coordinates, y down) from the marker corners:
    centre -> midpoint of the first edge (corners[0] -> corners[1]), turned by MARKER_FRONT_DEG
    (clockwise in the camera image). None if MARKER_FRONT_DEG is None (reverse detection off)."""
    if C.MARKER_FRONT_DEG is None or corners is None:
        return None
    pts = [(float(p[0]), float(p[1])) for p in corners]
    cx, cy = center if center is not None else (sum(p[0] for p in pts) / 4, sum(p[1] for p in pts) / 4)
    mx, my = (pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2
    return math.atan2(my - cy, mx - cx) + math.radians(C.MARKER_FRONT_DEG)


def lsq_slope(ts, vs):
    """Least-squares slope of vs against ts (0.0 if undefined)."""
    n = len(ts)
    if n < 2:
        return 0.0
    tm = sum(ts) / n
    vm = sum(vs) / n
    den = sum((t - tm) ** 2 for t in ts)
    if den < 1e-12:
        return 0.0
    return sum((t - tm) * (v - vm) for t, v in zip(ts, vs)) / den


def trim_window(buf, t, window_s, min_samples, max_age_s=1.0):
    """Drop samples older than window_s, but keep at least min_samples so a low
    frame rate (e.g. 5 fps) still gives a value. Never keep anything older than max_age_s."""
    while buf and t - buf[0][0] > max_age_s:
        buf.popleft()
    while len(buf) > min_samples and t - buf[0][0] > window_s:
        buf.popleft()


class Kinematics:
    def __init__(self):
        self.scale = None  # cm per pixel, EMA-smoothed; survives reset()
        self.imu = None    # set by monitor.py to an ImuState while the sensor is connected
        self.reset()

    def reset(self):
        """Clear all stats and buffers (the pixel scale is kept)."""
        self._pos = deque()    # (t, x_cm, y_cm)
        self._spd = deque()    # (t, speed)
        self.history = deque()  # (t, speed, accel, state) for the graphs
        self.speed = 0.0
        self.accel = 0.0
        self.vx = self.vy = 0.0
        self.heading = None    # radians, image coordinates (y down)
        self.state = NO_SIGNAL
        self.pos_px = None     # current position, None while lost
        self.last_px = None    # last position the marker was seen at
        self.t0 = None
        self.t_last = None
        self.lost_since = None
        self.distance = 0.0
        self.max_speed = 0.0
        self.max_accel = 0.0
        self.max_brake = 0.0
        self.brake_events = 0
        self.brake_time = 0.0
        self.turn = STRAIGHT     # LEFT / RIGHT / STRAIGHT
        self.yaw_rate = 0.0      # deg/s, + = turning left
        self.source = IMU if C.MOTION_SOURCE == "sensor" else CAMERA  # CAMERA or IMU: what the state / accel / turn come from (MOTION_SOURCE)
        self.sensor_ok = False   # True while the sensor is sending (only matters when source is IMU)
        self._hd = deque()       # (t, unwrapped heading) for the camera turn rate
        self._hd_raw = None
        self.facing_rate = None  # deg/s, + = left: how fast the marker itself rotates (None = unknown / lost)
        self._fc = deque()       # (t, unwrapped facing angle) for facing_rate
        self._fc_raw = None
        self.reversing = False   # last known direction; kept while the marker is lost
        self._rev_since = None   # when the other direction was first seen (REVERSE_HOLD_S)

    # ------------------------------------------------------------ properties
    @property
    def elapsed(self):
        if self.t0 is None or self.t_last is None:
            return 0.0
        return self.t_last - self.t0

    @property
    def lost_for(self):
        """Seconds since the marker was last seen (0 if currently visible)."""
        if self.lost_since is None or self.t_last is None:
            return 0.0
        return self.t_last - self.lost_since

    @property
    def pos_cm(self):
        if self.pos_px is None or self.scale is None:
            return None
        return (self.pos_px[0] * self.scale, self.pos_px[1] * self.scale)

    # ------------------------------------------------------------ updates
    def update(self, t, x_px, y_px, side_px, facing=None):
        """Feed one marker detection. t in seconds (monotonic).
        facing: direction the car faces (marker_facing(), radians) or None = no reverse detection."""
        if side_px and side_px > 1:
            raw = C.MARKER_SIZE_CM / side_px
            a = C.SCALE_EMA_ALPHA
            self.scale = raw if self.scale is None else a * raw + (1 - a) * self.scale
        if self.scale is None:
            return
        if self.t0 is None:
            self.t0 = t
        dt = min(t - self.t_last, 0.5) if self.t_last is not None else 0.0
        self.t_last = t
        self.lost_since = None
        self.pos_px = self.last_px = (x_px, y_px)

        self._pos.append((t, x_px * self.scale, y_px * self.scale))
        trim_window(self._pos, t, C.SPEED_WINDOW_S, C.MIN_SPEED_SAMPLES)

        speed_valid = len(self._pos) >= C.MIN_SPEED_SAMPLES
        if speed_valid:
            ts = [p[0] for p in self._pos]
            self.vx = lsq_slope(ts, [p[1] for p in self._pos])
            self.vy = lsq_slope(ts, [p[2] for p in self._pos])
            self.speed = math.hypot(self.vx, self.vy)
            self._spd.append((t, self.speed))
        else:
            self.speed = 0.0
        trim_window(self._spd, t, C.ACCEL_WINDOW_S, 4)

        self.accel = 0.0
        accel_valid = False
        if len(self._spd) >= 4 and self._spd[-1][0] - self._spd[0][0] >= 0.5 * C.ACCEL_WINDOW_S:
            self.accel = lsq_slope([s[0] for s in self._spd], [s[1] for s in self._spd])
            accel_valid = True

        if speed_valid and self.speed > C.STOP_SPEED:
            self.heading = math.atan2(self.vy, self.vx)
        self._camera_turn(t, speed_valid)
        self._facing_turn(t, facing)
        self._update_direction(t, speed_valid, facing)

        sensor_motion = None
        if self._use_sensor():  # sensor only: accelerating / braking / turning never come from the camera
            imu = self.imu if self.sensor_ok else None
            self.accel = imu.accel if imu else 0.0
            accel_valid = imu is not None
            self.turn, self.yaw_rate = (imu.turn, imu.yaw_rate) if imu else (STRAIGHT, 0.0)
            sensor_motion = imu.motion if imu else NO_SENSOR

        self._set_state(self._next_state(sensor_motion), dt, accel_valid)
        if self.state != STOPPED:
            self.distance += self.speed * dt
        self.max_speed = max(self.max_speed, self.speed)
        self._log(t)

    def update_lost(self, t):
        """Call when the marker was not found in this frame. Camera values (speed, position) are gone;
        with MOTION_SOURCE = "sensor" and the sensor ready, accel / state / turn keep coming from it
        (STOPPED when the sensor says the car is not moving) - also before the marker was ever seen."""
        sensor = self._use_sensor() and self.sensor_ok
        if self.t0 is None and not sensor:
            self.state = NO_SIGNAL
            return
        dt = min(t - self.t_last, 0.5) if self.t_last is not None else 0.0
        self.t_last = t
        if self.lost_since is None:
            self.lost_since = t
        self._pos.clear()  # avoid a fake spike when the marker reappears
        self._spd.clear()
        self.speed = self.accel = self.vx = self.vy = 0.0
        self.pos_px = None
        self._hd.clear()
        self._hd_raw = None
        self._facing_turn(t, None)
        self._rev_since = None  # direction: keep the last known one until the marker is seen again
        if sensor:
            imu = self.imu
            self.accel, self.turn, self.yaw_rate = imu.accel, imu.turn, imu.yaw_rate
            if not imu.moving:
                state = STOPPED
            else:
                state = REVERSING if self.reversing else imu.motion
            self._set_state(state, dt, True)
        else:
            self.state = NO_SIGNAL
            self.turn, self.yaw_rate = STRAIGHT, 0.0
        self._log(t)

    # ------------------------------------------------------------ internals
    def _set_state(self, state, dt, accel_valid):
        """New state + the braking / max accel stats (no accel / brake stats while REVERSING)."""
        prev, self.state = self.state, state
        if state == BRAKING and prev != BRAKING:
            self.brake_events += 1
        if state == BRAKING:
            self.brake_time += dt
        if accel_valid and state != REVERSING:
            self.max_accel = max(self.max_accel, self.accel)
            self.max_brake = max(self.max_brake, -self.accel)

    def _update_direction(self, t, speed_valid, facing):
        """REVERSING when the camera velocity points more than 90 deg away from the way the car faces,
        for REVERSE_HOLD_S (both ways, so it does not flicker). Only judged while clearly moving."""
        if facing is None or not speed_valid or self.speed <= C.STOP_SPEED + C.STOP_HYST:
            self._rev_since = None
            return
        dot = self.vx * math.cos(facing) + self.vy * math.sin(facing)
        backwards = dot < 0  # angle between facing and velocity > 90 deg
        if backwards == self.reversing:
            self._rev_since = None
        elif self._rev_since is None:
            self._rev_since = t
        if self._rev_since is not None and t - self._rev_since >= C.REVERSE_HOLD_S:
            self.reversing, self._rev_since = backwards, None

    def _use_sensor(self):
        """Read MOTION_SOURCE and whether the sensor is sending right now."""
        self.source = IMU if C.MOTION_SOURCE == "sensor" else CAMERA
        self.sensor_ok = self.imu is not None and self.imu.ready
        return self.source == IMU

    def _next_state(self, imu_motion=None):
        """STOPPED always comes from the camera speed; otherwise the sensor's state if given."""
        s, sp = self.state, self.speed
        if s == STOPPED:
            if sp < C.STOP_SPEED + C.STOP_HYST:
                return STOPPED
        elif sp < C.STOP_SPEED:
            return STOPPED
        if imu_motion == NO_SENSOR:
            return NO_SENSOR
        if self.reversing:
            return REVERSING
        if imu_motion is not None:
            return imu_motion
        return next_motion(s, self.accel, C.ACCEL_THRESHOLD, C.BRAKE_THRESHOLD)

    def _camera_turn(self, t, speed_valid):
        """Turn rate from how fast the direction of travel changes (used when there is no sensor).
        Image y points down, so a growing heading angle is a right turn seen from above."""
        if not speed_valid or self.speed <= C.STOP_SPEED + C.STOP_HYST:
            self._hd.clear()
            self._hd_raw = None
            self.turn, self.yaw_rate = STRAIGHT, 0.0
            return
        h = math.atan2(self.vy, self.vx)
        if self._hd_raw is None:
            unwrapped = h
        else:
            d = (h - self._hd_raw + math.pi) % (2 * math.pi) - math.pi
            unwrapped = self._hd[-1][1] + d
        self._hd_raw = h
        self._hd.append((t, unwrapped))
        trim_window(self._hd, t, C.TURN_WINDOW_S, 4)
        if len(self._hd) >= 4 and self._hd[-1][0] - self._hd[0][0] >= 0.5 * C.TURN_WINDOW_S:
            rate = lsq_slope([p[0] for p in self._hd], [p[1] for p in self._hd])
            self.yaw_rate = -math.degrees(rate)
        else:
            self.yaw_rate = 0.0
        self.turn = next_turn(self.turn, self.yaw_rate, C.TURN_THRESHOLD_DPS)

    def _facing_turn(self, t, facing):
        """Turn rate of the marker itself over STILL_ROT_WINDOW_S. Unlike the direction of travel it also
        works at (almost) zero speed, so it tells turning on the spot apart from standing still."""
        if facing is None:
            self._fc.clear()
            self._fc_raw, self.facing_rate = None, None
            return
        if self._fc_raw is None or not self._fc:
            unwrapped = facing
        else:
            d = (facing - self._fc_raw + math.pi) % (2 * math.pi) - math.pi
            unwrapped = self._fc[-1][1] + d
        self._fc_raw = facing
        self._fc.append((t, unwrapped))
        while self._fc and t - self._fc[0][0] > C.STILL_ROT_WINDOW_S:
            self._fc.popleft()
        if len(self._fc) >= 3 and self._fc[-1][0] - self._fc[0][0] >= 0.3 * C.STILL_ROT_WINDOW_S:
            rate = lsq_slope([p[0] for p in self._fc], [p[1] for p in self._fc])
            self.facing_rate = -math.degrees(rate)  # image y points down: a growing angle is a right turn
        else:
            self.facing_rate = None

    def _log(self, t):
        self.history.append((t, self.speed, self.accel, self.state))
        while self.history and t - self.history[0][0] > C.GRAPH_SECONDS:
            self.history.popleft()
