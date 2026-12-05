"""Run: python test_kinematics.py  (also works with pytest). No camera needed."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))

import config as C
import math

from kinematics import Kinematics, ACCELERATING, BRAKING, CRUISING, REVERSING, STOPPED, NO_SIGNAL, marker_facing
from track import Track

C.MOTION_SOURCE = "camera"  # these tests check the camera-only calculation
FPS = 30
SIDE = 80.0  # px; with MARKER_SIZE_CM=8 -> 0.1 cm/px


def run(kin, t0, secs, speed_fn, x0=100.0, y=300.0):
    """Drive the marker along x. speed_fn(t_rel) is in cm/s. Returns (t_end, x_end)."""
    t, x = t0, x0
    for _ in range(int(secs * FPS)):
        x += speed_fn(t - t0) / 0.1 / FPS
        kin.update(t, x, y, SIDE)
        t += 1 / FPS
    return t, x


def test_constant_speed():
    k = Kinematics()
    run(k, 0, 3, lambda t: 30.0)
    assert k.state == CRUISING, k.state
    assert abs(k.speed - 30.0) < 1.5, k.speed


def test_braking():
    k = Kinematics()
    t, x = run(k, 0, 2, lambda t: 60.0)
    assert k.state == CRUISING
    run(k, t, 1.5, lambda r: max(0.0, 60 - 40 * r), x0=x)  # -40 cm/s^2
    assert k.brake_events == 1, k.brake_events
    assert k.max_brake > 25, k.max_brake
    assert k.brake_time > 0.5


def test_braking_state_while_slowing():
    k = Kinematics()
    t, x = run(k, 0, 2, lambda t: 60.0)
    run(k, t, 0.8, lambda r: 60 - 40 * r, x0=x)
    assert k.state == BRAKING, k.state
    assert k.accel < -25


def test_accelerating():
    k = Kinematics()
    run(k, 0, 1.5, lambda t: 40 * t)  # +40 cm/s^2
    assert k.state == ACCELERATING, k.state


def test_stopped():
    k = Kinematics()
    run(k, 0, 2, lambda t: 0.0)
    assert k.state == STOPPED
    assert k.speed < 1


def test_no_flicker_in_noise():
    k = Kinematics()
    states = []
    t = 0.0
    x = 100.0
    for i in range(FPS * 4):
        x += 30 / 0.1 / FPS + (2.0 if i % 2 else -2.0)  # +/-0.2 cm jitter
        k.update(t, x, 300.0, SIDE)
        states.append(k.state)
        t += 1 / FPS
    assert set(states[FPS:]) == {CRUISING}, set(states[FPS:])


def test_lost_marker_no_spike():
    k = Kinematics()
    t, x = run(k, 0, 2, lambda t: 30.0)
    for _ in range(15):
        k.update_lost(t)
        t += 1 / FPS
    assert k.state == NO_SIGNAL and k.speed == 0 and not k._pos and not k._spd
    peak = 0.0
    for i in range(30):  # reappears 500 px away
        k.update(t, x + 500, 300.0, SIDE)
        peak = max(peak, k.speed, abs(k.accel))
        t += 1 / FPS
    assert peak < 1.0, peak


def corners(cx, cy, facing, half=40.0):
    """Synthetic marker corners whose first edge (corner 0 -> 1) is on the side the car faces."""
    fx, fy = math.cos(facing), math.sin(facing)   # to the front edge
    rx, ry = -fy, fx                              # along the edge
    c = [(fx - rx, fy - ry), (fx + rx, fy + ry), (-fx + rx, -fy + ry), (-fx - rx, -fy - ry)]
    return [(cx + half * a, cy + half * b) for a, b in c]


def drive(k, t0, secs, facing, vel_angle, speed=30.0, x0=640.0, y0=360.0):
    """Car facing `facing`, moving towards `vel_angle` (radians, image coords). Returns (t, x, y)."""
    t, x, y = t0, x0, y0
    for _ in range(int(secs * FPS)):
        v = speed(t - t0) if callable(speed) else speed
        x += v / 0.1 / FPS * math.cos(vel_angle)
        y += v / 0.1 / FPS * math.sin(vel_angle)
        k.update(t, x, y, SIDE, marker_facing(corners(x, y, facing)))
        t += 1 / FPS
    return t, x, y


def test_marker_facing():
    for deg in (0, 45, 90, 180, -120):
        f = math.radians(deg)
        got = marker_facing(corners(100, 200, f))
        assert abs((got - f + math.pi) % (2 * math.pi) - math.pi) < 1e-9, (deg, got)
    old = C.MARKER_FRONT_DEG
    try:
        C.MARKER_FRONT_DEG = 90.0  # marker stuck turned: front is 90 deg clockwise from its top edge
        assert abs(marker_facing(corners(0, 0, 0.0)) - math.pi / 2) < 1e-9
        C.MARKER_FRONT_DEG = None  # reverse detection off
        assert marker_facing(corners(0, 0, 0.0)) is None
    finally:
        C.MARKER_FRONT_DEG = old


def test_forward_is_not_reversing():
    k = Kinematics()
    up = -math.pi / 2
    drive(k, 0, 2, up, up)                      # facing up, driving up
    assert k.state == CRUISING and not k.reversing, k.state
    k2 = Kinematics()
    drive(k2, 0, 2, up, up + math.radians(80))  # 80 deg off: still forward (sideways drift)
    assert not k2.reversing


def test_reversing_and_back():
    k = Kinematics()
    up = -math.pi / 2
    t, x, y = drive(k, 0, 2, up, up)
    t, x, y = drive(k, t, 0.2, up, -up, x0=x, y0=y)   # backwards for less than REVERSE_HOLD_S ...
    assert not k.reversing                           # ... no flicker
    t, x, y = drive(k, t, 1.0, up, -up, x0=x, y0=y)
    assert k.reversing and k.state == REVERSING, k.state
    n = k.brake_events                               # (stopping before reversing may count as braking)
    t, x, y = drive(k, t, 1.0, up, -up, speed=lambda tr: 30 + 20 * tr, x0=x, y0=y)
    t, x, y = drive(k, t, 1.0, up, -up, speed=lambda tr: 50 - 30 * tr, x0=x, y0=y)
    assert k.state == REVERSING and k.brake_events == n  # nothing counted while REVERSING
    for _ in range(10):                              # marker lost: direction is kept
        k.update_lost(t)
        t += 1 / FPS
    assert k.reversing
    t, x, y = drive(k, t, 1.5, up, up, x0=x + 50, y0=y)
    assert not k.reversing and k.state != REVERSING, k.state


def test_stopped_wins_over_reversing():
    k = Kinematics()
    up = -math.pi / 2
    t, x, y = drive(k, 0, 1.5, up, -up)
    assert k.state == REVERSING
    drive(k, t, 1.5, up, up, speed=0.0, x0=x, y0=y)
    assert k.state == STOPPED and k.reversing  # direction remembered for when it moves again


def test_track_projection_square():
    tr = Track([(0, 0), (100, 0), (100, 100), (0, 100)], closed=True)
    r = tr.project((50, 0), 0.1)
    assert r["dist_cm"] == 0 and abs(r["progress_pct"] - 12.5) < 1e-6
    r = tr.project((100, 100), 0.1)
    assert abs(r["progress_pct"] - 50.0) < 1e-6
    r = tr.project((0, 50), 0.1)  # closing segment
    assert r["dist_cm"] == 0 and abs(r["progress_pct"] - 87.5) < 1e-6
    r = tr.project((50, -50), 0.1)  # 50 px * 0.1 = 5 cm
    assert abs(r["dist_cm"] - 5.0) < 1e-9 and r["on_track"]
    r = tr.project((50, -150), 0.1)  # 15 cm
    assert not r["on_track"]


def test_track_open_progress():
    tr = Track([(0, 0), (100, 0), (100, 100)], closed=False)
    assert tr.project((0, 0), 0.1)["progress_pct"] == 0
    assert abs(tr.project((100, 100), 0.1)["progress_pct"] - 100) < 1e-6


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")
