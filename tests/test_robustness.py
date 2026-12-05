"""Run: python tests/test_robustness.py  (also works with pytest). Live-value deadband, sensor log flushing,
sensor clock gaps / restarts, and the reasons the event log could stop getting rows (offset warning latch,
turning on the spot, long corners). No sensor, camera or WiFi needed."""
import math
import os
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))

import config as C
import dashboard
from events import (ACCEL, BRAKE, CORNER, PAUSE_DISCONNECTED, PAUSE_OFFSET, PAUSE_REVERSING, RIGHT, EventDetector,
                    Thresholds, camera_turn, is_moving, is_stationary, log_rows)
from imu_reader import ImuReader, Sample
from imu_state import ImuState
from kinematics import ACCELERATING, BRAKING, CRUISING, STOPPED, Kinematics

HZ = 100
FPS = 30
SIDE = 80.0  # px; with MARKER_SIZE_CM = 8 -> 0.1 cm/px
TH = Thresholds(accel_min=20.0, accel_medium=50.0, accel_hard=100.0,
                brake_min=50.0, brake_medium=100.0, brake_hard=150.0, brake_peak_max=150.0,
                hyst=0.5, min_duration=0.3, glitch=300.0, glitch_hold=0.3,
                corner_medium=50.0, corner_hard=100.0, turn=25.0, turn_hyst=0.5,
                max_duration=5.0, corner_max_duration=5.0, corner_max_deg=360.0, rezero_still=1.0,
                offset_warn=1.0, offset_warn_max=5.0, gap=1.0)


def feed(det, t0, secs, accel, yaw=0.0, side=0.0, **kw):
    t, done = t0, []
    for _ in range(int(round(secs * HZ))):
        done += det.update(t, accel, wall=1_700_000_000.0 + t, yaw_rate=yaw, side=side, **kw)
        t += 1 / HZ
    return t, done


# ------------------------------------------------------------------ A. live value deadband
def test_deadband_label():
    for a in (0.0, 3.0, -3.0, 4.9, -4.9):
        side, txt = dashboard.live_accel(a)
        assert side == 0 and txt == "0" and "ACCEL" not in txt and "BRAKE" not in txt, (a, txt)
    assert dashboard.live_accel(6.0) == (1, "ACCEL 6")
    assert dashboard.live_accel(-6.0) == (-1, "BRAKE 6")
    assert dashboard.live_accel(None) == (0, "--")


def test_deadband_state():
    assert dashboard.display_state(ACCELERATING, 3.0) == CRUISING
    assert dashboard.display_state(BRAKING, -4.0) == CRUISING
    assert dashboard.display_state(BRAKING, -6.0) == BRAKING
    assert dashboard.display_state(STOPPED, 0.0) == STOPPED


def test_deadband_drawn_in_both_views():
    imu = ImuState()
    for i in range(50):
        imu.update(i / HZ, 0.03, 0.0)   # 3 cm/s^2 idle noise
    det = EventDetector(thresholds=TH)
    det.update(1.0, imu.accel)
    k = Kinematics()
    k.imu, k.sensor_ok, k.state, k.accel = imu, True, ACCELERATING, imu.accel
    wide = dashboard.render_data(k, None, False, (1920, 1080), det)    # must not raise
    small = dashboard.render_data(k, None, False, (540, 621), det)
    assert wide.shape == (1080, 1920, 3) and small.shape[:2] == (621, 540)
    det.disconnected, k.sensor_ok = True, False                        # RECONNECTING: no live value at all
    assert dashboard.render_data(k, None, False, (1920, 1080), det).shape == (1080, 1920, 3)


# ------------------------------------------------------------------ B. sensor log + connection
class FakeReader:
    """Stands in for ImuReader: hands out synthetic readings, can drop the connection."""
    def __init__(self):
        self.connected, self.device, self.pending, self.rezeroed = True, "fake", [], 0

    def read(self):
        out, self.pending = self.pending, []
        return out

    def rezero(self, s, confirmed=False):
        self.rezeroed += 1


def _sensor_log(d):
    files = [f for f in os.listdir(d) if f.startswith("imu_")]
    assert len(files) == 1, files
    return os.path.join(d, files[0])


def test_sensor_log_flushed_and_survives_reconnect():
    import monitor
    old = C.IMU_LOG_DIR, C.IMU_ENABLED
    with tempfile.TemporaryDirectory() as d:
        C.IMU_LOG_DIR, C.IMU_ENABLED = d, False
        try:
            m = monitor.Monitor()
            m.imu_reader = r = FakeReader()
            t, sizes = 0.0, []
            for second in range(600):          # 10 min fast-forwarded, 100 readings per "frame" second
                r.pending = [Sample(t + i / HZ, 0.01, 0.0, 9.8, 0.0, 0.0, 0.0, t + i / HZ) for i in range(HZ)]
                t += 1.0
                m._update_imu()
                if second % 60 == 59:
                    sizes.append(os.path.getsize(_sensor_log(d)))   # on disk, file still open
            assert all(b > a for a, b in zip(sizes, sizes[1:])) and sizes[0] > 0, sizes
            r.connected = False                 # WiFi drops ...
            m._update_imu()
            assert m.events.disconnected and m.events.pause_reason == PAUSE_DISCONNECTED
            size_down = os.path.getsize(_sensor_log(d))
            r.connected = True                  # ... and comes back
            for _ in range(5):
                r.pending = [Sample(t + i / HZ, 0.01, 0.0, 9.8, 0.0, 0.0, 0.0, t + i / HZ) for i in range(HZ)]
                t += 1.0
                m._update_imu()
            assert not m.events.disconnected and m.events.pause_reason is None
            assert os.path.getsize(_sensor_log(d)) > size_down       # same log keeps growing
            m.close_logs()
            m.close_logs()                       # closing twice is fine (finally after Ctrl+C)
            rows = open(_sensor_log(d), encoding="utf-8").read().count("\n")
            assert rows == 1 + 605 * HZ, rows    # header + every reading, nothing lost on close
        finally:
            C.IMU_LOG_DIR, C.IMU_ENABLED = old


def test_reader_seq_gap_and_restart():
    r = ImuReader(port=0, host="")
    r._seq_lines([f"IMU,{n},{n * 10},0,0,9.8,0,0,0" for n in (1, 2, 3, 7, 8)])
    assert r.lost == 3 and r.restarts == 0
    r._seq_lines(["IMU,1,5,0,0,9.8,0,0,0", "IMU,2,15,0,0,9.8,0,0,0", "AccX:1,AccY:0,AccZ:9.8,GyroX:0,GyroY:0,GyroZ:0"])
    assert r.restarts == 1 and r.lost == 3


def test_imu_state_seq_gap_and_millis_restart():
    imu = ImuState()
    t = 3600.0                                   # ESP32 running for an hour
    for i in range(100):
        imu.update(t, 0.5 + (0.2 if i % 2 else -0.2), 0.0)
        t += 0.01
    assert not imu.still and abs(imu.accel - 50) < 5
    t += 0.3                                     # 30 readings lost (seq gap): no jump from it
    imu.update(t, 0.5, 0.0)
    assert abs(imu.accel - 50) < 6, imu.accel
    t = 0.0                                      # millis() restarted
    for i in range(60):
        imu.update(t, 0.0, 0.0)
        t += 0.01
    assert imu.still, "still detection hung on the old clock"
    assert 0 < imu.rate < 200 and len(imu._win) < 100, (imu.rate, len(imu._win))


def test_detector_millis_restart_and_gap():
    det = EventDetector(thresholds=TH)
    t, _ = feed(det, 3600.0, 0.5, -80.0)
    assert det.ongoing is not None
    det.update(3600.6, 500.0, raw=500.0)        # spike just before the reboot: glitch hold on the old clock
    t, ev = feed(det, 0.0, 0.6, -80.0)          # millis() restarted: old event dropped, nothing hangs
    t, ev2 = feed(det, t, 0.3, 0.0)
    assert [e.kind for e in ev + ev2] == [BRAKE] and abs((ev + ev2)[0].duration - 0.6) < 0.02, ev + ev2
    t, _ = feed(det, t, 0.5, 80.0)              # an event in progress ...
    t, ev3 = feed(det, t + 2.0, 0.1, 80.0)      # ... then 2 s of nothing (WiFi gap): dropped, not stretched
    assert ev3 == [] and all(e.duration < 1 for e in det.events)


# ------------------------------------------------------------------ C1. offset warning latch / turning on the spot
def _spin_on_spot(k, imu, det, reader, secs, rate_dps, t=0.0):
    """Marker stays on one spot and rotates at rate_dps (image angle, + = clockwise = right turn) while the
    gyro feels the turn. Returns (t, warning ever on, rezero steps)."""
    warned = False
    facing = 0.0
    frame_dt, next_frame = 1 / FPS, 0.0
    for _ in range(int(secs * HZ)):
        if t >= next_frame:
            k.update(t, 400.0, 300.0, SIDE, facing=facing)
            next_frame += frame_dt
        facing += math.radians(rate_dps) / HZ
        imu.update(t, 0.0, -rate_dps)             # gyro: right turn = negative yaw
        if imu.ready:
            still = is_stationary(k, imu)
            det.update(t, imu.accel, yaw_rate=imu.yaw_rate, stationary=still, moving=is_moving(k, imu),
                       cam_yaw=camera_turn(k))
            if still and det.rezero_due:
                reader.rezero(Sample(t, 0, 0, 9.8, 0, 0, -rate_dps, t), confirmed=True)
            warned |= det.offset_warning
        t += 1 / HZ
    return t, warned


def test_turning_on_the_spot_is_not_an_offset():
    k, imu, det, reader = Kinematics(), ImuState(), EventDetector(thresholds=TH), ImuReader(port=0, host="")
    t, warned = _spin_on_spot(k, imu, det, reader, 6.0, 90.0)
    assert k.state == STOPPED and k.speed < C.STOP_SPEED, (k.state, k.speed)   # the camera says STOPPED ...
    assert k.facing_rate is not None and abs(k.facing_rate + 90) < 5, k.facing_rate  # ... but sees the spin
    assert not is_stationary(k, imu)
    assert not warned and det.pause_reason is None
    assert "gz" not in reader.offsets, reader.offsets   # the real turn was not absorbed into the offsets
    t, warned = _spin_on_spot(k, imu, det, reader, 3.0, 0.0, t)   # stops turning: standing still again
    assert is_stationary(k, imu) and not warned


def test_offset_warning_clears_when_moving_and_events_resume():
    det = EventDetector(thresholds=TH)
    t, _ = feed(det, 0.0, 1.5, -62.0, yaw=32.0, stationary=True)
    assert det.offset_warning and det.pause_reason == PAUSE_OFFSET
    t, ev = feed(det, t, 0.01, -62.0, yaw=32.0, moving=True)    # car clearly moves: cleared at once
    assert not det.offset_warning and det.pause_reason is None
    t, ev = feed(det, t, 0.5, 0.0, moving=True)
    t, ev2 = feed(det, t, 0.6, -80.0, moving=True)
    t, ev3 = feed(det, t, 0.5, 0.0, moving=True)
    assert [e.kind for e in ev + ev2 + ev3] == [BRAKE], ev + ev2 + ev3


def test_offset_warning_clears_after_max_time():
    det = EventDetector(thresholds=TH)
    t, _ = feed(det, 0.0, 1.5, -62.0, stationary=True)
    assert det.offset_warning
    t, _ = feed(det, t, 4.4, -62.0, stationary=True)
    assert det.offset_warning                       # 1.0 s + 4.4 s: still on
    t, _ = feed(det, t, 0.2, -62.0, stationary=True)
    assert not det.offset_warning                   # OFFSET_WARN_MAX_S reached: never latched for good


def test_reversing_pause_reason():
    det = EventDetector(thresholds=TH)
    feed(det, 0.0, 0.5, -80.0, reversing=True)
    assert det.pause_reason == PAUSE_REVERSING
    feed(det, 1.0, 0.1, 0.0)
    assert det.pause_reason is None


def test_rezero_limits():
    r = ImuReader(port=0, host="")
    raw = lambda t: r._apply(Sample(t, 0.6, 0.1, 9.8, 0.0, 0.0, 30.0, 0))   # offsets applied, like the reader
    for i in range(1000):  # 10 s: a real 30 deg/s turn / 0.6 m/s^2 push, camera not confirming -> not absorbed
        r.rezero(raw(i / HZ))
    off = r.offsets
    assert "gz" not in off and "ax" not in off and abs(off["ay"] - 0.1) < 0.01, off  # the small one is
    for i in range(1500):  # camera proves standstill: the big offset goes too
        r.rezero(raw(10 + i / HZ), confirmed=True)
    assert abs(r.offsets["gz"] - 30) < 0.1 and abs(r.offsets["ax"] - 0.6) < 0.01, r.offsets


# ------------------------------------------------------------------ C2. long corners
def test_long_corner_seen_by_camera_is_kept():
    det = EventDetector(thresholds=TH)
    t, ev = feed(det, 0.0, 0.5, 0.0)
    t, ev2 = feed(det, t, 12.0, 0.0, yaw=-60.0, side=80.0, cam_yaw=-58.0)   # 12 s right bend on the oval
    t, ev3 = feed(det, t, 0.5, 0.0)
    c = [e for e in ev + ev2 + ev3 if e.kind == CORNER]
    assert len(c) == 1 and det.discarded == 0, (c, det.discarded)
    assert c[0].direction == RIGHT and abs(c[0].duration - 12.0) < 0.05 and abs(c[0].angle - 720) < 5, c[0]


def test_long_corner_without_camera_is_limited():
    for cam in (None, 0.0, 60.0):   # off camera / camera sees no turn / camera sees the other way
        det = EventDetector(thresholds=TH)
        t, ev = feed(det, 0.0, 0.5, 0.0)
        t, ev2 = feed(det, t, 12.0, 0.0, yaw=-60.0, side=80.0, cam_yaw=cam)
        t, ev3 = feed(det, t, 0.5, 0.0)
        c = [e for e in ev + ev2 + ev3 if e.kind == CORNER]
        assert det.discarded >= 2 and all(e.duration <= 5.0 and e.angle <= 360 for e in c), (cam, c)
        assert det.ongoing is None or det.ongoing.kind != CORNER


def test_facing_rate_sign():
    k = Kinematics()
    for i in range(30):   # marker angle growing in the image (y down) = clockwise = right turn
        k.update(i / FPS, 400.0, 300.0, SIDE, facing=math.radians(2.0 * i))
    assert abs(k.facing_rate + 60.0) < 2, k.facing_rate
    k.update_lost(1.1)
    assert k.facing_rate is None and camera_turn(k) is None


# ------------------------------------------------------------------ C3. table shows what is going on
def test_table_rows_include_ongoing_event():
    det = EventDetector(thresholds=TH)
    t, _ = feed(det, 0.0, 0.6, 80.0)
    t, _ = feed(det, t, 0.3, 0.0)                # one finished acceleration
    t, _ = feed(det, t, 0.8, -70.0, yaw=60.0, side=80.0)   # braking + cornering in progress
    rows = log_rows(det, 10)
    assert [(r.kind, r.ongoing) for r in rows] == [(CORNER, True), (BRAKE, True), (ACCEL, False)], rows
    assert rows[0].label.startswith("Cornering LEFT") and abs(rows[1].peak - 70) < 1e-9
    assert abs(rows[1].duration - 0.79) < 0.02
    assert len(log_rows(det, 2)) == 2 and log_rows(None, 5) == []
    img = dashboard.render_data(_kin_live(), None, False, (1920, 1080), det)   # draws without error
    assert img.shape == (1080, 1920, 3)


def _kin_live():
    imu = ImuState()
    for i in range(20):
        imu.update(i / HZ, 0.0, 0.0)
    k = Kinematics()
    k.imu, k.sensor_ok = imu, True
    return k


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")
