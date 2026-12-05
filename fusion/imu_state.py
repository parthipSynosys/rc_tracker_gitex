"""Turns MPU-6050 readings into motion information. Pure Python: no network, no camera.
Fed one reading at a time by monitor.py.

Reliable:
- forward acceleration (accelerometer, axis IMU_FORWARD_AXIS) -> ACCELERATING / BRAKING / CRUISING
- sideways acceleration (the horizontal axis that is neither forward nor yaw) -> cornering events
- turn rate (gyroscope, axis IMU_YAW_AXIS)                    -> turning LEFT / RIGHT / STRAIGHT
- moving or standing still (vibration + rotation)             -> moving
Estimates (they drift, so they are labelled "est." on the dashboard):
- turning angle: turn rate added up over time
- speed: forward acceleration added up over time (reset to 0 whenever the car stands still)
- distance: speed added up over time
Exact X,Y position and GPS location cannot be measured by this sensor.
"""
import math
from collections import deque

import config as C
from kinematics import CRUISING, STRAIGHT, next_motion, next_turn

_AXES = {"x": (1, 4), "y": (2, 5), "z": (3, 6)}  # index into Sample for (accel, gyro)


def side_axis(forward=None, yaw=None):
    """The remaining horizontal axis: neither IMU_FORWARD_AXIS nor IMU_YAW_AXIS (None if they clash)."""
    forward, yaw = forward or C.IMU_FORWARD_AXIS, yaw or C.IMU_YAW_AXIS
    rest = [a for a in "xyz" if a not in (forward, yaw)]
    return rest[0] if len(rest) == 1 else None


class ImuState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.t = None          # device time of the last reading (s)
        self.accel = 0.0       # smoothed forward acceleration, cm/s^2 (+ = speeding up)
        self.raw = 0.0         # last unsmoothed forward acceleration, cm/s^2 (glitch filter in events.py)
        self.side = 0.0        # smoothed sideways acceleration, cm/s^2 (sign depends on mounting; events use |side|)
        self.side_raw = 0.0    # last unsmoothed sideways acceleration, cm/s^2
        self.yaw_rate = 0.0    # smoothed turn rate, deg/s (+ = turning left)
        self.motion = CRUISING
        self.turn = STRAIGHT
        self.samples = 0
        self.moving = False
        self.still = False     # no motor vibration for IMU_STILL_S (vibration only: offsets / gyro bias can't fake it)
        self._calm_since = None
        self._win = deque()    # (t, forward cm/s^2) for the vibration check
        self._times = deque()  # reading times of the last 2 s, for the readings-per-second rate
        self._still_since = None
        self.reset_estimates()

    def reset_estimates(self):
        """Zero the turning angle, speed and distance estimates (RESET STATS)."""
        self.heading = 0.0     # deg turned since start / reset, + = left, wrapped to -180..180
        self.speed = 0.0       # cm/s, estimate
        self.distance = 0.0    # cm, estimate

    @property
    def ready(self):
        """Enough readings for the smoothed values to be meaningful."""
        return self.samples >= C.IMU_MIN_SAMPLES

    @property
    def rate(self):
        """Readings per second over the last 2 s."""
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / max(self._times[-1] - self._times[0], 1e-3)

    def feed(self, s):
        """Feed one imu_reader.Sample (applies the mounting settings from config.py)."""
        fwd = s[_AXES[C.IMU_FORWARD_AXIS][0]] * C.IMU_FORWARD_SIGN
        yaw = s[_AXES[C.IMU_YAW_AXIS][1]] * C.IMU_YAW_SIGN
        sa = side_axis()
        side = s[_AXES[sa][0]] if sa else 0.0
        self.update(s.t_dev, fwd, yaw, side)

    def update(self, t, forward_ms2, yaw_dps, side_ms2=0.0):
        """t in seconds (device clock), forward / sideways acceleration in m/s^2, turn rate in deg/s (left +)."""
        a = forward_ms2 * 100.0  # m/s^2 -> cm/s^2, same unit as the camera values
        self.raw = a
        self.side_raw = side_ms2 * 100.0
        if self.t is not None and t < self.t:  # device clock restarted (ESP32 reboot): drop the old-clock windows
            self._times.clear()
            self._win.clear()
            self._still_since = self._calm_since = None
        self._times.append(t)
        while t - self._times[0] > 2.0:
            self._times.popleft()
        dt = None if self.t is None else t - self.t
        if dt is None or not 0 < dt < 0.5:  # first reading, or the ESP32 restarted / data gap:
            dt = 0.01                       # count it as one normal 100 Hz step (no jump from one bump)
        k = 1 - math.exp(-dt / C.IMU_FILTER_S)
        self.accel += k * (a - self.accel)
        self.side += k * (self.side_raw - self.side)
        self.yaw_rate += k * (yaw_dps - self.yaw_rate)
        self.t = t
        self.samples += 1
        self.motion = next_motion(self.motion, self.accel, C.IMU_ACCEL_THRESHOLD, C.IMU_BRAKE_THRESHOLD)
        self.turn = next_turn(self.turn, self.yaw_rate, C.TURN_THRESHOLD_DPS)
        self._update_moving(t, a)
        self._update_estimates(dt, a, yaw_dps)

    def _update_moving(self, t, a):
        """Moving = motor vibration, a clear push or a rotation; not moving = calm for IMU_STILL_S.
        `still` is the stricter check that gates events / re-zeroing: no vibration for IMU_STILL_S. A constant
        offset (tilt, gyro bias) does not vibrate, so it can't keep the car from counting as still."""
        self._win.append((t, a))
        while self._win and t - self._win[0][0] > C.IMU_MOVING_WINDOW_S:
            self._win.popleft()
        n = len(self._win)
        std = 0.0
        if n >= 5:
            m = sum(v for _, v in self._win) / n
            std = math.sqrt(sum((v - m) ** 2 for _, v in self._win) / n)
        vibrating = std > C.IMU_MOVING_STD
        if vibrating:
            self.still, self._calm_since = False, None
        else:
            if self._calm_since is None:
                self._calm_since = t
            if t - self._calm_since >= C.IMU_STILL_S:
                self.still = True
        active = (vibrating or abs(self.accel) > C.IMU_ACCEL_THRESHOLD
                  or abs(self.yaw_rate) > C.IMU_MOVING_GYRO_DPS)
        if active:
            self.moving, self._still_since = True, None
        else:
            if self._still_since is None:
                self._still_since = t
            if t - self._still_since >= C.IMU_STILL_S:
                self.moving = False

    def _update_estimates(self, dt, a, yaw_dps):
        self.heading = (self.heading + yaw_dps * dt + 180.0) % 360.0 - 180.0
        if self.moving:  # forward only: a car does not reverse here, and this limits the drift
            self.speed = max(0.0, self.speed + a * dt)
        else:            # standing still: the true speed is 0, so throw away the drift
            self.speed = 0.0
        self.distance += self.speed * dt
