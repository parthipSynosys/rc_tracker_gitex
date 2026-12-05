"""Run: python tests/test_export.py  (also works with pytest). Live ACCELERATION / BRAKING label (braking shows
only the word) and the DOWNLOAD CSV export of the event log. No sensor, camera or window needed."""
import csv
import os
import sys
import tempfile
import types

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))

import config as C
import dashboard
import monitor
from events import (ACCEL, BRAKE, CORNER, EXPORT_HEADER, EventDetector, Thresholds, export_csv, export_dir,
                    log_rows)
from imu_state import ImuState
from kinematics import IMU, Kinematics

HZ = 100
TH = Thresholds(accel_min=20.0, accel_medium=50.0, accel_hard=100.0,
                brake_min=40.0, brake_medium=100.0, brake_hard=150.0, brake_peak_max=200.0,
                hyst=0.5, min_duration=0.3, glitch=300.0, glitch_hold=0.3,
                corner_medium=50.0, corner_hard=100.0, turn=25.0, turn_hyst=0.5,
                max_duration=5.0, corner_max_duration=5.0, corner_max_deg=360.0, rezero_still=1.0,
                offset_warn=1.0, offset_warn_max=5.0, gap=1.0)
GREEN, RED = C.EVENT_COLORS["ACCEL"], C.EVENT_COLORS["BRAKE"]


def feed(det, t, secs, accel, yaw=0.0, side=0.0):
    for _ in range(int(round(secs * HZ))):
        det.update(t, accel, wall=1_700_000_000.0 + t, yaw_rate=yaw, side=side)
        t += 1 / HZ
    return t


def run_with_events(n):
    """Detector with n finished events: acceleration / braking at every level, a cornering every 5th."""
    det = EventDetector(thresholds=TH)
    values = (30, -120, 120, -70, 70)
    t = 0.0
    for i in range(n):
        t = feed(det, t, 0.3, 0.0)
        if i % 5 == 4:
            t = feed(det, t, 0.6, 0.0, yaw=80.0, side=70.0)
        else:
            t = feed(det, t, 0.6, values[i % 5])
    feed(det, t, 0.3, 0.0)
    assert len(det.run_events) == n, len(det.run_events)
    return det


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


# ------------------------------------------------------------------ live label
def test_live_label():
    assert dashboard.live_label(72) == ("ACCEL 72", GREEN, True)
    assert dashboard.live_label(-86) == ("BRAKING", RED, False)
    assert dashboard.live_label(3, moving=True) == ("CRUISING", dashboard.DIM, False)
    assert dashboard.live_label(3, moving=False) == ("STOPPED", dashboard.DIM, False)
    assert dashboard.live_label(-3, moving=False)[0] == "STOPPED"
    assert dashboard.live_label(None) == ("--", dashboard.DIM, False)


def test_braking_label_has_no_digits():
    for a in (-5.0, -6.0, -20.0, -86.0, -140.0, -299.0):
        txt, col, shown = dashboard.live_label(a)
        assert txt == "BRAKING" and col == RED and not shown
        assert not any(ch.isdigit() for ch in txt)


def _sensor_kin(accel):
    imu = ImuState()
    imu.accel = accel
    kin = Kinematics()
    kin.imu, kin.sensor_ok, kin.source = imu, True, IMU
    return kin


def test_views_render_with_braking():
    """Wide and compact data views draw while braking (labels without numbers) and set the buttons."""
    det = EventDetector(thresholds=TH)
    t = feed(det, 0.0, 0.3, 0.0)
    feed(det, t, 0.5, -86.0)       # braking event in progress
    assert det.ongoing is not None and det.ongoing.kind == BRAKE
    kin = _sensor_kin(-86.0)
    dashboard.render_data(kin, None, False, (1920, 1080), det)
    assert dashboard.DOWNLOAD_BTN == (0, 0, 0, 0)        # nothing finished yet: disabled
    img = dashboard.render_data(kin, None, False, (540, 621), det, toast=("Saved 1 event -> x", True))
    assert img.shape[:2] == (621, 540) and dashboard.DOWNLOAD_BTN == (0, 0, 0, 0)


# ------------------------------------------------------------------ export
def test_export_all_events_oldest_first_with_summary():
    det = run_with_events(210)                        # more than the table and its 200-event deque
    assert len(log_rows(det, 8)) == 8 and len(det.events) == 200
    with tempfile.TemporaryDirectory() as d:
        n, path = export_csv(det, d)
        rows = read(path)
    assert n == 210 and os.path.basename(path).startswith("events_export_") and path.endswith(".csv")
    assert rows[0] == EXPORT_HEADER == ["date", "time", "type", "level", "peak_cms2", "duration_s", "direction",
                                        "turn_deg"]
    body = rows[1:211]
    assert [r[2] for r in body[:5]] == ["Acceleration", "Braking", "Acceleration", "Braking", "Cornering"]
    assert [r[3] for r in body[:5]] == ["NORMAL", "MEDIUM", "HARD", "NORMAL", "MEDIUM"]
    assert body[1][4] == "120.0" and body[1][5] == "0.60"          # braking peaks are in the export
    assert body[4][6] == "LEFT" and body[4][7] != ""
    assert all(r[0] in ("2023-11-14", "2023-11-15") for r in body)   # local date of the wall clock
    stamps = [(r[0], r[1]) for r in body]
    assert stamps == sorted(stamps)                   # oldest first
    assert rows[211] == []
    end = rows.index([], 212)
    summary = {(r[1], r[2]): r[3] for r in rows[213:end]}
    assert rows[212] == ["summary", "type", "level", "count"]
    assert summary[("Acceleration", "NORMAL")] == "42" and summary[("Acceleration", "HARD")] == "42"
    assert summary[("Braking", "MEDIUM")] == "42" and summary[("Braking", "NORMAL")] == "42"
    assert summary[("Cornering", "MEDIUM")] == "42" and summary[("Braking", "Total")] == "84"
    assert ["thresholds", "type", "level", "min_cms2"] in rows
    assert ["", "Braking", "NORMAL", "40"] in rows and ["", "Braking", "HARD", "150"] in rows
    assert ["", "Braking", "peak max", "200"] in rows and ["", "Acceleration", "HARD", "100"] in rows
    assert ["", "Cornering", "MEDIUM", "50"] in rows


def test_export_after_reset_only_new_events():
    det = run_with_events(3)
    det.reset()
    assert det.run_events == []
    t = feed(det, 100.0, 0.3, 0.0)
    feed(det, feed(det, t, 0.6, -60.0), 0.3, 0.0)
    with tempfile.TemporaryDirectory() as d:
        rows = read(export_csv(det, d)[1])
    assert [r[2] for r in rows[1:rows.index([])]] == ["Braking"]


def test_same_second_never_overwrites():
    det = run_with_events(2)
    with tempfile.TemporaryDirectory() as d:
        now = 1_700_000_000.0
        n1, p1 = export_csv(det, d, now)
        first = read(p1)
        n2, p2 = export_csv(det, d, now)
        n3, p3 = export_csv(det, d, now)
        assert len({p1, p2, p3}) == 3 and all(os.path.exists(p) for p in (p1, p2, p3))
        assert p2.endswith("_2.csv") and p3.endswith("_3.csv")
        assert read(p1) == first == read(p2)


def _fake_monitor(det):
    return types.SimpleNamespace(events=det, _toast=None, _dl_flash_until=0.0)


def test_no_events_button_disabled_and_nothing_written():
    det = EventDetector(thresholds=TH)
    dashboard.render_data(_sensor_kin(0.0), None, False, (1920, 1080), det)
    assert dashboard.DOWNLOAD_BTN == (0, 0, 0, 0)
    saved = C.EVENT_EXPORT_DIR
    with tempfile.TemporaryDirectory() as d:
        C.EVENT_EXPORT_DIR = d
        try:
            m = _fake_monitor(det)
            assert monitor.Monitor.export_events(m) is None
            assert os.listdir(d) == [] and m._toast[1] is None
        finally:
            C.EVENT_EXPORT_DIR = saved
    det = run_with_events(1)
    dashboard.render_data(_sensor_kin(0.0), None, False, (1920, 1080), det)
    x, y, w, h = dashboard.DOWNLOAD_BTN
    assert w > 0 and h > 0 and 1000 < x and x + w <= 1340 and 580 < y < 660   # top right of the EVENT LOG card


def test_export_via_monitor_and_write_error():
    det = run_with_events(23)
    saved = C.EVENT_EXPORT_DIR
    with tempfile.TemporaryDirectory() as d:
        try:
            C.EVENT_EXPORT_DIR = d
            m = _fake_monitor(det)
            assert monitor.Monitor.export_events(m) is True
            text, ok, _ = m._toast
            assert ok is True and text.startswith("Saved 23 events -> ") and text.endswith(".csv")
            assert os.path.isfile(text.split(" -> ", 1)[1])
            # write error: the target "folder" is a file -> failure message, no crash
            blocker = os.path.join(d, "not_a_folder")
            open(blocker, "w").close()
            assert export_dir() == d
            C.EVENT_EXPORT_DIR = os.path.join(blocker, "sub")    # missing -> falls back to logs/imu
            assert export_dir() == C.IMU_LOG_DIR
            m2 = _fake_monitor(det)
            orig = monitor.export_dir
            monitor.export_dir = lambda: os.path.join(blocker, "sub")
            try:
                assert monitor.Monitor.export_events(m2) is False
            finally:
                monitor.export_dir = orig
            assert m2._toast[0].startswith("Save failed: ") and m2._toast[1] is False
        finally:
            C.EVENT_EXPORT_DIR = saved


def test_click_on_download_button():
    """The mouse callback saves on a click inside DOWNLOAD_BTN only (like RESET_BTN)."""
    det = run_with_events(4)
    dashboard.render_data(_sensor_kin(0.0), None, False, (1920, 1080), det)
    x, y, w, h = dashboard.DOWNLOAD_BTN
    calls = []
    m = types.SimpleNamespace(fullscreen=False, view="data", _disp=(1.0, 0, 0), reset=lambda: calls.append("reset"),
                              export_events=lambda: calls.append("export"))
    monitor.Monitor._on_mouse(m, monitor.cv2.EVENT_LBUTTONDOWN, x + w // 2, y + h // 2, 0, None)
    monitor.Monitor._on_mouse(m, monitor.cv2.EVENT_LBUTTONDOWN, x - 30, y + h // 2, 0, None)   # beside it
    monitor.Monitor._on_mouse(m, monitor.cv2.EVENT_MOUSEMOVE, x + w // 2, y + h // 2, 0, None)
    assert calls == ["export"], calls


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")
