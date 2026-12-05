"""Run: python tests/test_events.py  (also works with pytest). Tests the acceleration / braking / cornering
event detector with simulated smoothed sensor values; no sensor or camera needed."""
import csv
import os
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))

import config as C
from events import (ACCEL, BRAKE, CORNER, HARD, LEFT, MEDIUM, NORMAL, RIGHT, Event, EventDetector, Thresholds,
                    event_label, export_csv, is_stationary, level_of, log_rows, thresholds_from_config)
from imu_reader import ImuReader, Sample
from imu_state import ImuState
from kinematics import STOPPED, Kinematics

HZ = 100
# the values from the spec, fixed here so the tests do not depend on tuning in config.py
TH = Thresholds(accel_min=20.0, accel_medium=50.0, accel_hard=100.0,
                brake_min=40.0, brake_medium=100.0, brake_hard=150.0, brake_peak_max=200.0,
                hyst=0.5, min_duration=0.3, glitch=300.0, glitch_hold=0.3,
                corner_medium=50.0, corner_hard=100.0, turn=25.0, turn_hyst=0.5,
                max_duration=5.0, corner_max_duration=5.0, corner_max_deg=360.0, rezero_still=1.0, offset_warn=1.0)


def feed(det, t0, secs, accel, reversing=False, yaw=0.0, side=0.0, stationary=False):
    """Feed `secs` seconds of constant (or callable) values. Returns (end time, finished events)."""
    t, done = t0, []
    for _ in range(int(round(secs * HZ))):
        a = accel(t - t0) if callable(accel) else accel
        done += det.update(t, a, wall=1_700_000_000.0 + t, reversing=reversing, yaw_rate=yaw, side=side,
                           stationary=stationary)
        t += 1 / HZ
    return t, done


def push(det, value, secs=0.6, t0=0.0):
    """Cruise, hold `value` cm/s^2 for `secs`, cruise again. Returns the finished events."""
    t, a = feed(det, t0, 0.5, 0.0)
    t, b = feed(det, t, secs, value)
    t, c = feed(det, t, 0.5, 0.0)
    return a + b + c


def corner(det, yaw, side=0.0, accel=0.0, secs=1.0, t0=0.0, reversing=False):
    """Straight, turn at `yaw` deg/s with the given sideways / forward accel for `secs`, straight again."""
    t, a = feed(det, t0, 0.5, 0.0, reversing)
    t, b = feed(det, t, secs, accel, reversing, yaw, side)
    t, c = feed(det, t, 0.5, 0.0, reversing)
    return a + b + c


def corners(events):
    return [e for e in events if e.kind == CORNER]


# ------------------------------------------------------------------ acceleration / braking
def test_short_bump_is_no_event():
    det = EventDetector(thresholds=TH)
    assert push(det, -80, secs=0.2) == []
    assert push(det, 150, secs=0.2, t0=5.0) == []
    assert len(det.events) == 0


def test_levels_from_peak_both_types():
    for value, kind, level in ((40, ACCEL, NORMAL), (80, ACCEL, MEDIUM), (140, ACCEL, HARD),
                               (-70, BRAKE, NORMAL), (-120, BRAKE, MEDIUM), (-150, BRAKE, HARD)):
        det = EventDetector(thresholds=TH)
        ev = push(det, value)
        assert len(ev) == 1, (value, ev)
        e = ev[0]
        assert e.kind == kind and e.level == level, (value, e)
        assert abs(e.peak - abs(value)) < 1e-9 and e.peak > 0, e
        assert abs(e.duration - 0.6) < 0.02, e
        assert e.direction is None and e.angle is None, e
        assert det.count(kind, level) == 1 and det.count(kind) == 1


def test_no_speed_fields():
    assert "speed_before" not in Event._fields and "speed_after" not in Event._fields
    det = EventDetector(thresholds=TH)
    assert not hasattr(det, "history")  # the LAST 10 s graph and its buffer are gone


def test_slowing_acceleration_is_not_braking():
    det = EventDetector(thresholds=TH)
    t, ev = feed(det, 0, 1.0, 15.0)
    t, ev2 = feed(det, t, 1.0, lambda dt: 15.0 - 10.0 * dt)  # +15 -> +5: still speeding up
    t, ev3 = feed(det, t, 1.0, 0.0)                          # cruising
    assert ev + ev2 + ev3 == [] and det.count(BRAKE) == 0 and det.ongoing is None


def test_glitch_spike_is_ignored():
    det = EventDetector(thresholds=TH)
    t, ev = feed(det, 0, 0.5, 0.0)
    for a in (400.0, -400.0):  # spike: raw 400, plus the smoothed tail it leaves behind
        ev += det.update(t, a, raw=a)
        t, ev2 = feed(det, t + 0.01, 0.25, lambda dt: a * 0.5 ** (1 + dt * 30))
        t, ev3 = feed(det, t, 0.5, 0.0)
        ev += ev2 + ev3
    ev += det.update(t, 0.0, yaw_rate=60, side=10.0, side_raw=500.0)  # sideways spike counts too
    assert ev == [] and len(det.events) == 0 and det.glitches == 3


def test_no_events_while_reversing():
    det = EventDetector(thresholds=TH)
    t, ev = feed(det, 0, 1.0, -120.0, reversing=True)
    t, ev2 = feed(det, t, 1.0, 120.0, reversing=True)
    assert ev + ev2 == [] and det.ongoing is None and not det.events
    # an event in progress when reversing starts is dropped, not counted
    t, ev3 = feed(det, t, 0.5, -80.0)
    assert det.ongoing is not None
    t, ev4 = feed(det, t, 0.5, -80.0, reversing=True)
    t, ev5 = feed(det, t, 0.5, 0.0)
    assert ev3 + ev4 + ev5 == [] and det.count(BRAKE) == 0


def test_ongoing_and_hysteresis():
    det = EventDetector(thresholds=TH)
    t, _ = feed(det, 0, 0.5, 120.0)
    o = det.ongoing
    assert (o.kind, o.level, o.peak) == (ACCEL, HARD, 120.0) and abs(o.elapsed - 0.49) < 0.02, o
    t, ev = feed(det, t, 0.3, 15.0)    # 15 > 20 * 0.5: still the same event
    t, ev2 = feed(det, t, 0.2, 5.0)    # ends here
    ev += ev2
    assert len(ev) == 1 and ev[0].kind == ACCEL and ev[0].level == HARD, ev
    assert abs(ev[0].duration - 0.8) < 0.02, ev[0]


def test_one_shared_newest_first_list():
    det = EventDetector(thresholds=TH)
    t, ev = feed(det, 0, 0.5, 100.0)
    t, ev2 = feed(det, t, 0.5, -60.0)
    t, ev3 = feed(det, t, 0.2, 0.0)
    assert [e.kind for e in ev + ev2 + ev3] == [ACCEL, BRAKE]
    assert [e.kind for e in det.events] == [BRAKE, ACCEL]  # newest first, both types


# ------------------------------------------------------------------ cornering
def test_turning_with_low_accel_is_no_cornering():
    det = EventDetector(thresholds=TH)
    ev = corner(det, 80.0, side=30.0, accel=20.0, secs=1.5)
    assert corners(ev) == [] and det.corner is None and det.corner_count() == 0


def test_cornering_medium_and_hard():
    for side, level in ((60.0, MEDIUM), (120.0, HARD), (-60.0, MEDIUM), (-120.0, HARD)):
        det = EventDetector(thresholds=TH)
        ev = corner(det, 60.0, side=side)
        assert len(ev) == 1 and ev[0].kind == CORNER and ev[0].level == level, (side, ev)
        assert abs(ev[0].peak - abs(side)) < 1e-9 and abs(ev[0].duration - 1.0) < 0.02, ev[0]
        assert det.count(CORNER, level) == 1 and det.corner_count(level, LEFT) == 1


def test_forward_accel_during_turn_counts_for_cornering():
    det = EventDetector(thresholds=TH)
    ev = corner(det, -60.0, side=10.0, accel=120.0)  # pushing hard while turning right
    c = corners(ev)
    assert len(c) == 1 and c[0].level == HARD and c[0].direction == RIGHT, ev
    assert det.count(ACCEL, HARD) == 1  # the acceleration event counts as well


def test_hard_accel_on_straight_is_not_cornering():
    det = EventDetector(thresholds=TH)
    ev = corner(det, 0.0, side=0.0, accel=150.0)
    assert [(e.kind, e.level) for e in ev] == [(ACCEL, HARD)], ev
    assert det.corner_count() == 0
    ev = corner(det, 10.0, side=150.0, t0=5.0)  # slow drift of the heading: not a turn
    assert corners(ev) == []


def test_direction_and_turn_angle():
    for yaw, direction in ((90.0, LEFT), (-90.0, RIGHT)):
        det = EventDetector(thresholds=TH)
        ev = corner(det, yaw, side=70.0, secs=1.0)
        assert len(ev) == 1, ev
        e = ev[0]
        assert e.direction == direction and abs(e.angle - 90.0) < 2.0, e
        assert event_label(e) == f"Cornering {direction} 90 deg", event_label(e)
        assert det.last_corner == e and det.corner_count(direction=direction) == 1


def test_cornering_ongoing_and_end():
    det = EventDetector(thresholds=TH)
    t, _ = feed(det, 0, 0.5, 0.0, yaw=-50.0, side=80.0)
    c = det.corner
    assert c is not None and c.direction == RIGHT and c.level == MEDIUM and abs(c.angle - 24.5) < 1, c
    t, ev = feed(det, t, 0.3, 0.0, yaw=-15.0, side=80.0)  # 15 > 25 * 0.5: still turning (hysteresis)
    t, ev2 = feed(det, t, 0.3, 0.0, yaw=-50.0, side=30.0)  # 30 > 50 * 0.5: still hard enough
    assert ev + ev2 == [] and det.corner is not None
    t, ev3 = feed(det, t, 0.2, 0.0, yaw=-50.0, side=20.0)  # accel dropped away: corner over
    assert len(ev3) == 1 and ev3[0].direction == RIGHT and abs(ev3[0].duration - 1.1) < 0.02, ev3
    t, ev4 = feed(det, t, 0.5, 0.0, yaw=50.0, side=80.0)
    t, ev5 = feed(det, t, 0.1, 0.0, yaw=-50.0, side=80.0)  # turn flips to the other side: ends the corner
    assert [e.direction for e in ev4 + ev5] == [LEFT], ev4 + ev5


def test_short_turn_is_no_cornering():
    det = EventDetector(thresholds=TH)
    assert corners(corner(det, 80.0, side=120.0, secs=0.2)) == []


def test_no_cornering_while_reversing():
    det = EventDetector(thresholds=TH)
    assert corner(det, 80.0, side=120.0, reversing=True) == [] and det.corner_count() == 0
    t, _ = feed(det, 5.0, 0.5, 0.0, yaw=80.0, side=120.0)  # in progress when reversing starts: dropped
    assert det.corner is not None
    t, ev = feed(det, t, 0.5, 0.0, reversing=True, yaw=80.0, side=120.0)
    t, ev2 = feed(det, t, 0.5, 0.0)
    assert ev + ev2 == [] and det.corner_count() == 0


def test_cornering_detected_with_marker_lost():
    """Full sensor path: ImuState (forward + sideways + yaw) -> EventDetector, with the camera never seeing
    the marker. Events take no camera input at all; REVERSING is only kept from before the marker was lost."""
    old = (C.IMU_FORWARD_AXIS, C.IMU_YAW_AXIS)
    try:
        C.IMU_FORWARD_AXIS, C.IMU_YAW_AXIS = "x", "z"
        kin, imu, det = Kinematics(), ImuState(), EventDetector(thresholds=TH)
        assert kin.pos_px is None  # marker never seen
        got, t = [], 0.0
        for secs, ay, gz in ((0.5, 0.0, 0.0), (1.2, -0.9, -70.0), (0.6, 0.0, 0.0)):
            for _ in range(int(secs * HZ)):
                imu.update(t, 0.0, gz, ay)  # sideways = Y when forward = X, yaw = Z
                if imu.ready:
                    got += det.update(t, imu.accel, imu.raw, reversing=kin.reversing, yaw_rate=imu.yaw_rate,
                                      side=imu.side, side_raw=imu.side_raw)
                t += 1 / HZ
        c = corners(got)
        assert len(c) == 1 and c[0].direction == RIGHT and c[0].level == MEDIUM, got
        assert 60 < c[0].angle < 90, c[0]
    finally:
        C.IMU_FORWARD_AXIS, C.IMU_YAW_AXIS = old


# ------------------------------------------------------------------ standing still / sensor offset / limits
def _drive(reader, imu, det, t, secs, ax, gz, stationary, ay=0.0, vib=0.0):
    """Raw sensor readings (m/s^2, deg/s; forward = X, yaw = Z, sideways = Y) through the whole chain:
    reader offsets -> ImuState -> EventDetector, re-zeroing like monitor.py. Returns (t, events, warning seen).
    stationary True/False = the camera sees the marker (STOPPED, not rotating / moving); None = off camera."""
    got, warned = [], False
    for i in range(int(round(secs * HZ))):
        v = vib if i % 2 else -vib   # motor vibration (alternating)
        s = reader._apply(Sample(t, ax + v, ay, 9.8, 0.0, 0.0, gz, t))
        imu.feed(s)
        if imu.ready:
            still = stationary if stationary is not None else imu.still
            moving = (stationary is False) or (stationary is None and not imu.still)
            got += det.update(t, imu.accel, imu.raw, 1_700_000_000.0 + t, yaw_rate=imu.yaw_rate, side=imu.side,
                              side_raw=imu.side_raw, stationary=still, moving=moving)
            if still and det.rezero_due:
                reader.rezero(s, confirmed=stationary is True)   # camera-confirmed standstill
            warned |= det.offset_warning
        t += 1 / HZ
    return t, got, warned


def _chain():
    C.IMU_FORWARD_AXIS, C.IMU_YAW_AXIS, C.IMU_FORWARD_SIGN, C.IMU_YAW_SIGN = "x", "z", 1, 1
    return ImuReader(port=0, host=""), ImuState(), EventDetector(thresholds=TH)


def _saved_mounting():
    return C.IMU_FORWARD_AXIS, C.IMU_YAW_AXIS, C.IMU_FORWARD_SIGN, C.IMU_YAW_SIGN


def test_stationary_offset_gives_no_events_and_rezeroes():
    """The reported bug: idle car (camera STOPPED), sensor offset -62 cm/s^2 forward and 32 deg/s gyro bias."""
    old = _saved_mounting()
    try:
        reader, imu, det = _chain()
        t, ev, warned = _drive(reader, imu, det, 0.0, 15.0, -0.62, 32.0, stationary=True)
        assert ev == [] and not det.events and det.ongoing is None and det.corner is None, ev
        assert warned, "SENSOR OFFSET warning never shown"
        assert not det.offset_warning, "warning did not clear after re-zeroing"
        off = reader.offsets
        assert abs(off["ax"] + 0.62) < 0.01 and abs(off["gz"] - 32.0) < 0.5, off   # offsets learned ...
        assert abs(imu.accel) < 1.0 and abs(imu.yaw_rate) < 0.5, (imu.accel, imu.yaw_rate)  # ... readings ~0
        assert "az" not in off  # the vertical axis (gravity) is never re-zeroed

        # a real brake right after re-zeroing (-120 cm/s^2 on top of the same offset) is still detected
        t, ev, _ = _drive(reader, imu, det, t, 0.5, -0.62, 32.0, stationary=False)
        t, ev2, _ = _drive(reader, imu, det, t, 0.8, -0.62 - 1.2, 32.0, stationary=False)
        t, ev3, _ = _drive(reader, imu, det, t, 0.5, -0.62, 32.0, stationary=False)
        got = ev + ev2 + ev3
        assert [(e.kind, e.level) for e in got] == [(BRAKE, MEDIUM)], got
        assert 115 < got[0].peak < 125, got[0]
    finally:
        C.IMU_FORWARD_AXIS, C.IMU_YAW_AXIS, C.IMU_FORWARD_SIGN, C.IMU_YAW_SIGN = old


def test_offset_off_camera_uses_vibration_only():
    """Marker lost: standing still comes from ImuState.still (no vibration) - the gyro bias can't hide it.
    Off camera nothing proves the car is still, so only small offsets are re-zeroed (REZERO_MAX_*): a big
    -62 cm/s^2 / 32 deg/s one stays, gives no events, and the warning comes and goes (OFFSET_WARN_MAX_S)."""
    old = _saved_mounting()
    try:
        reader, imu, det = _chain()
        t, ev, warned = _drive(reader, imu, det, 0.0, 15.0, -0.62, 32.0, stationary=None)
        assert ev == [] and warned and imu.still, (ev, warned)
        assert "gz" not in reader.offsets and "ax" not in reader.offsets, reader.offsets   # too big off camera
        reader, imu, det = _chain()                                                        # a small offset ...
        t, ev, warned = _drive(reader, imu, det, 0.0, 15.0, -0.25, 6.0, stationary=None)
        assert ev == [] and abs(imu.accel) < 1.0 and abs(imu.yaw_rate) < 0.5, (imu.accel, imu.yaw_rate)  # ... goes
        t, ev, _ = _drive(reader, imu, det, t, 1.0, 0.0, 0.0, stationary=None, vib=0.3)    # driving: vibration
        assert not imu.still and det.rezero_due is False
        off = reader.offsets
        t, ev, _ = _drive(reader, imu, det, t, 2.0, -0.4, 0.0, stationary=None, vib=0.3)   # never re-zero moving
        assert reader.offsets == off
    finally:
        C.IMU_FORWARD_AXIS, C.IMU_YAW_AXIS, C.IMU_FORWARD_SIGN, C.IMU_YAW_SIGN = old


def test_events_suppressed_until_offset_settles():
    det = EventDetector(thresholds=TH)
    t, _ = feed(det, 0, 1.5, -62.0, stationary=True)
    assert det.offset_warning
    t, ev = feed(det, t, 1.0, -62.0)            # drives off before it settled: still no events
    assert ev == [] and det.ongoing is None and det.offset_warning
    t, _ = feed(det, t, 0.5, -5.0, stationary=True)  # settled at rest (re-zeroed)
    assert not det.offset_warning
    assert [e.kind for e in push(det, -80, t0=t)] == [BRAKE]


def test_stationary_gate():
    det = EventDetector(thresholds=TH)
    t, ev = feed(det, 0, 2.0, -80.0, yaw=60.0, side=80.0, stationary=True)  # never starts while stopped
    assert ev == [] and det.ongoing is None and det.corner is None
    det = EventDetector(thresholds=TH)
    t, ev = feed(det, 0, 0.6, -120.0)            # braking ...
    t, ev2 = feed(det, t, 0.2, -120.0, stationary=True)  # ... into a stop: ends there and is kept
    assert ev == [] and [(e.kind, e.level) for e in ev2] == [(BRAKE, MEDIUM)], ev2
    assert abs(ev2[0].duration - 0.6) < 0.02 and det.ongoing is None


def test_is_stationary():
    k, imu = Kinematics(), ImuState()
    assert not is_stationary(k, imu)      # marker never seen, sensor not still yet
    imu.still = True
    assert is_stationary(k, imu)
    k.pos_px, k.state = (100, 100), STOPPED
    imu.still = False                     # marker seen: the camera decides
    assert is_stationary(k, imu)
    k.state = "CRUISING"
    imu.still = True
    assert not is_stationary(k, imu)


def test_events_over_max_duration_are_discarded():
    det = EventDetector(thresholds=TH)
    t, ev = feed(det, 0, 6.0, 80.0)              # 6 s of "accelerating": an offset
    assert ev == [] and det.ongoing is None and det.discarded == 1
    t, ev2 = feed(det, t, 2.0, 80.0)             # no new event until the value drops back first
    assert ev2 == [] and det.ongoing is None
    t, ev3 = feed(det, t, 0.5, 0.0)
    assert ev3 == [] and [e.kind for e in push(det, 80, t0=t)] == [ACCEL]
    t, ev4 = feed(det, 20.0, 5.5, -80.0)
    t, ev5 = feed(det, t, 0.5, 0.0)
    assert ev4 + ev5 == [] and det.count(BRAKE) == 0

    # off camera: a corner ends at the limit (discarded), and a new one may start straight away
    det = EventDetector(thresholds=TH)
    ev = corner(det, 30.0, side=80.0, secs=6.0)  # 6 s corner, 180 deg: too long
    assert det.discarded == 1 and all(e.duration <= 5.0 for e in corners(ev)), ev
    assert [round(e.duration) for e in corners(ev)] == [1], ev   # the last second is a new corner
    ev = corner(det, 100.0, side=80.0, secs=4.0, t0=20.0)  # 400 deg in 4 s: too much turn
    assert det.discarded == 2 and all(e.angle <= 360 for e in corners(ev)), ev
    assert len(corners(corner(det, 90.0, side=80.0, t0=40.0))) == 1   # a normal corner still counts


# ------------------------------------------------------------------ reset / CSV
def test_reset_clears_everything():
    det = EventDetector(thresholds=TH)
    push(det, -160)
    corner(det, 60.0, side=80.0, t0=3.0)
    feed(det, 6.0, 0.5, 80.0, yaw=60.0)  # both kinds in progress
    det.update(7.0, 500.0, raw=500.0)
    assert det.events and det.ongoing and det.corner and det.glitches and det.last_corner
    det.reset()
    assert not det.events and det.ongoing is None and det.corner is None and det.glitches == 0
    assert all(v == 0 for v in det.counts.values()) and det.corner_count() == 0 and det.last_corner is None
    assert det.accel == 0.0 and det.t is None
    assert push(det, -160, t0=10.0)[0].level == HARD  # works again after the reset


def test_one_csv_log():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "events_test.csv")
        det = EventDetector(log_path=path, thresholds=TH)
        push(det, -120)
        push(det, 60, t0=3.0)
        corner(det, -90.0, side=110.0, t0=6.0)
        det.close()
        rows = list(csv.reader(open(path, encoding="utf-8")))
    assert rows[0] == ["time", "type", "level", "peak_cms2", "duration_s", "direction", "turn_deg"], rows[0]
    assert not any("speed" in h for h in rows[0])
    assert rows[1][1:] == ["Braking", "MEDIUM", "120.0", "0.60", "", ""], rows[1]
    assert rows[2][1:] == ["Acceleration", "MEDIUM", "60.0", "0.60", "", ""], rows[2]
    assert rows[3][1:] == ["Cornering", "HARD", "110.0", "1.00", "RIGHT", "90"], rows[3]



# ------------------------------------------------------------------ braking thresholds 40 / 100 / 150, peak cap 200
def test_braking_levels_and_peak_cap():
    det = EventDetector(thresholds=TH)
    assert push(det, -30) == [] and det.count(BRAKE) == 0          # under 40: no event
    for value, level, peak in ((-60, NORMAL, 60), (-120, MEDIUM, 120), (-170, HARD, 170), (-200, HARD, 200),
                               (-260, HARD, 200)):
        det = EventDetector(thresholds=TH)
        ev = push(det, value)
        assert [(e.kind, e.level, e.peak) for e in ev] == [(BRAKE, level, peak)], (value, ev)
        assert det.count(BRAKE, level) == 1


def test_braking_ends_inside_20():
    det = EventDetector(thresholds=TH)
    t, ev = feed(det, 0, 0.5, -80.0)
    t, ev2 = feed(det, t, 0.3, -25.0)   # 25 > 40 * 0.5: still braking
    assert ev + ev2 == [] and det.ongoing is not None and det.ongoing.kind == BRAKE
    t, ev3 = feed(det, t, 0.1, -15.0)   # inside 20: ends
    assert len(ev3) == 1 and abs(ev3[0].duration - 0.8) < 0.02 and ev3[0].level == NORMAL, ev3


def test_capped_braking_in_table_and_csv():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "events_test.csv")
        det = EventDetector(log_path=path, thresholds=TH)
        t, _ = feed(det, 0, 0.5, 0.0)
        t, _ = feed(det, t, 0.5, -260.0)
        assert det.ongoing.peak == 200 and log_rows(det, 5)[0].peak == 200   # capped while in progress too
        feed(det, t, 0.5, 0.0)
        row = log_rows(det, 5)[0]
        assert (row.kind, row.level, row.peak) == (BRAKE, HARD, 200), row
        det.close()
        rows = list(csv.reader(open(path, encoding="utf-8")))
        assert rows[1][1:4] == ["Braking", "HARD", "200.0"], rows[1]
        n, xp = export_csv(det, d)
        assert list(csv.reader(open(xp, encoding="utf-8")))[1][2:5] == ["Braking", "HARD", "200.0"]


def test_glitch_filter_unchanged_by_cap():
    det = EventDetector(thresholds=TH)
    t, ev = feed(det, 0, 0.5, 0.0)
    ev += det.update(t, -320.0, raw=-320.0)          # over EVENT_GLITCH: a spike, not a capped brake
    assert ev == [] and det.glitches == 1 and det.ongoing is None and det._cur is None


def test_acceleration_thresholds_unchanged_not_capped():
    for value, level in ((30, NORMAL), (60, MEDIUM), (110, HARD), (180, HARD), (260, HARD)):
        det = EventDetector(thresholds=TH)
        ev = push(det, value)
        assert [(e.kind, e.level, e.peak) for e in ev] == [(ACCEL, level, value)], (value, ev)


def test_config_values_every_event_hard():
    assert (C.BRAKE_NORMAL_MIN, C.BRAKE_MEDIUM_MIN, C.BRAKE_HARD_MIN, C.BRAKE_PEAK_MAX) == (25, 25, 25, 200)
    assert (C.ACCEL_NORMAL_MIN, C.ACCEL_MEDIUM_MIN, C.ACCEL_HARD_MIN) == (20, 20, 20)
    assert (C.CORNER_MEDIUM_MIN, C.CORNER_HARD_MIN) == (20, 20) and C.BRAKE_HARD_MIN <= C.BRAKE_PEAK_MAX
    th = thresholds_from_config()
    assert th.brake_min * th.hyst == 12.5 and th.brake_peak_max == 200
    for kind, lo in ((ACCEL, 20), (BRAKE, 25), (CORNER, 20)):
        assert [level_of(kind, p, th) for p in (lo, lo + 1, 99, 200, 500)] == [HARD] * 5
    det = EventDetector()                  # config thresholds: real events at 35 / 60 / 250 -> all HARD
    out = []
    for i, value in enumerate((35, -60, 250, -250)):
        out += push(det, value, t0=i * 2.0)
    assert [(e.kind, e.level) for e in out] == [(ACCEL, HARD), (BRAKE, HARD), (ACCEL, HARD), (BRAKE, HARD)]
    assert out[3].peak == 200 and det.count(ACCEL, HARD) == 2 and det.count(BRAKE, HARD) == 2
    assert det.count(ACCEL) == 2 and det.count(BRAKE) == 2   # nothing NORMAL / MEDIUM


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")
