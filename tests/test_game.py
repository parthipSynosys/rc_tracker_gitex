"""Run: python tests/test_game.py  (also works with pytest). Driving game: timer, score out of 100, events counted
only during a game, START / END wiring and the data view preview. No sensor, camera or window needed."""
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
import score as S
from events import ACCEL, BRAKE, CORNER, HARD, MEDIUM, NORMAL, EventDetector, Thresholds, export_csv
from game import FINISHED, OVERTIME, READY, RUNNING, GameTimer
from imu_state import ImuState
from kinematics import IMU, Kinematics

HZ = 100
TH = Thresholds(accel_min=20.0, accel_medium=50.0, accel_hard=100.0,
                brake_min=40.0, brake_medium=100.0, brake_hard=150.0, brake_peak_max=200.0,
                hyst=0.5, min_duration=0.3, glitch=300.0, glitch_hold=0.3,
                corner_medium=50.0, corner_hard=100.0, turn=25.0, turn_hyst=0.5,
                max_duration=5.0, corner_max_duration=5.0, corner_max_deg=360.0, rezero_still=1.0,
                offset_warn=1.0, offset_warn_max=5.0, gap=1.0)


def feed(det, t, secs, accel):
    for _ in range(int(round(secs * HZ))):
        det.update(t, accel, wall=1_700_000_000.0 + t)
        t += 1 / HZ
    return t


def push(det, t, value):
    """Cruise, hold `value` for 0.6 s, cruise. Returns the end time."""
    return feed(det, feed(det, feed(det, t, 0.3, 0.0), 0.6, value), 0.3, 0.0)


def counts(**kw):
    """counts(BRAKE_NORMAL=2, ...) -> {(kind, level): n}"""
    out = {}
    for k, n in kw.items():
        kind, lv = k.split("_")
        out[(kind, lv)] = n
    return out


# ------------------------------------------------------------------ timer
def test_timer_countdown_overtime_end_restart():
    g = GameTimer(30.0)
    assert g.state(0.0) == READY and g.number == 0 and g.clock(5.0) == "0:30"
    g.start(100.0)
    assert g.number == 1 and g.state(100.0) == RUNNING
    assert [g.clock(100.0 + s) for s in (0.0, 0.5, 10.0, 20.2, 29.9)] == ["0:30", "0:30", "0:20", "0:10", "0:01"]
    assert g.state(129.99) == RUNNING and g.state(130.0) == OVERTIME and g.clock(130.0) == "0:00"
    assert g.clock(131.0) == "-0:01" and g.clock(133.9) == "-0:03" and g.clock(160.0) == "-0:30"
    assert g.clock(195.0) == "-1:05"
    g.end(134.0)
    assert g.state(500.0) == FINISHED and g.overtime(500.0) == 4.0 and g.clock(500.0) == "-0:04"   # frozen
    assert g.elapsed(999.0) == 34.0 and not g.active(999.0)
    g.end(600.0)                                   # END again does nothing
    assert g.overtime(700.0) == 4.0
    g.start(1000.0)
    assert g.number == 2 and g.state(1001.0) == RUNNING and g.clock(1001.0) == "0:29"


def test_game_start_clears_counts():
    det = EventDetector(thresholds=TH)
    det.start_game()
    push(det, 0.0, -60)
    assert det.count(BRAKE) == 1 and det.events
    det.end_game()
    det.start_game()                               # next game
    assert det.count(BRAKE) == 0 and not det.events and not det.run_events and det.last_corner is None


# ------------------------------------------------------------------ score
def test_time_points():
    assert [S.time_points(o) for o in (0, 3, 4, 7, 8, 59, 60, 300)] == [15, 15, 14, 14, 13, 1, 0, 0]


def test_score_example_57():
    sc = S.compute(counts(BRAKE_NORMAL=2, BRAKE_MEDIUM=1, ACCEL_NORMAL=2, ACCEL_MEDIUM=1, CORNER_HARD=2), 4.0)
    kept = {c.key: c.kept for c in sc.categories}
    assert kept == {"braking": 22, "acceleration": 16, "cornering": 5, "time": 14}, kept
    assert sc.total == 57 and sc.available == 100
    text = {c.key: S.detail_text(c) for c in sc.categories}
    assert text["braking"] == "-13 (2 normal, 1 medium)" and text["acceleration"] == "-9 (2 normal, 1 medium)"
    assert text["cornering"] == "-20 (2 hard)" and text["time"] == "-1 (4 s over: 1 per 4 s)"
    assert S.compute({}, 0.0).total == 100 and S.detail_text(S.compute({}, 0).categories[0]) == "no events"


def test_category_never_below_zero():
    sc = S.compute(counts(BRAKE_HARD=5), 0.0)
    kept = {c.key: c.kept for c in sc.categories}
    assert kept == {"braking": 0, "acceleration": 25, "cornering": 25, "time": 15} and sc.total == 65
    assert sc.categories[0].lost == 35


def test_no_sensor_shows_dashes():
    sc = S.compute(counts(BRAKE_HARD=1), 8.0, sensor=False)
    assert sc.total is None and [c.kept for c in sc.categories] == [None, None, None, 13]
    assert S.for_game(GameTimer(), EventDetector(), 0.0) is None   # before the first game


# ------------------------------------------------------------------ events per game
def test_events_outside_a_game_do_not_count():
    det, g = EventDetector(thresholds=TH), GameTimer()
    det.counting = False                           # READY (as monitor.py starts)
    t = push(det, 0.0, -120)
    assert det.count(BRAKE) == 0 and not det.events
    g.start(0.0); g.sensor = True; det.start_game()
    t = push(det, t, -60)
    assert det.count(BRAKE, NORMAL) == 1
    g.end(10.0); det.end_game()
    before = S.for_game(g, det, 20.0)
    t = push(det, t, -170)                         # FINISHED: detected, not counted
    after = S.for_game(g, det, 99.0)
    assert det.count(BRAKE) == 1 and before == after and after.total == 97


def test_event_running_at_end_is_counted():
    det = EventDetector(thresholds=TH)
    det.start_game()
    t = feed(det, feed(det, 0.0, 0.3, 0.0), 0.5, -120.0)   # braking, still going
    assert det.ongoing is not None and det.count(BRAKE) == 0
    done = det.end_game()
    assert [(e.kind, e.level) for e in done] == [(BRAKE, MEDIUM)] and det.count(BRAKE, MEDIUM) == 1
    assert det.ongoing is None and not det.counting
    feed(det, t, 0.5, -120.0)                      # keeps braking after END: a new event, not counted
    feed(det, t + 0.5, 0.3, 0.0)
    assert det.count(BRAKE) == 1


def test_event_started_before_start_counts_from_start():
    det = EventDetector(thresholds=TH)
    det.counting = False
    t = feed(det, feed(det, 0.0, 0.3, 0.0), 0.4, 70.0)     # accelerating before START
    det.start_game()
    t = feed(det, t, 0.5, 70.0)
    feed(det, t, 0.3, 0.0)
    assert det.count(ACCEL) == 1 and abs(det.events[0].duration - 0.5) < 0.02   # counted from START


# ------------------------------------------------------------------ wiring
def _fake_monitor(det):
    from finish import FinishWatcher
    m = types.SimpleNamespace(game=GameTimer(), events=det, _imu_connected=True, _toast=None, _dl_flash_until=0.0,
                              track=None, finish=FinishWatcher(), _popup=None)
    m._begin_game = lambda now: monitor.Monitor._begin_game(m, now)
    m._end_game = lambda now, why: monitor.Monitor._end_game(m, now, why)
    return m


def test_toggle_game_and_per_game_csv():
    saved = C.IMU_LOG_DIR
    with tempfile.TemporaryDirectory() as d:
        C.IMU_LOG_DIR = d
        try:
            det = EventDetector(thresholds=TH)
            det.counting = False
            m = _fake_monitor(det)
            monitor.Monitor.toggle_game(m)
            assert m.game.number == 1 and m.game.active(m.game.t_start + 1) and det.counting and m.game.sensor
            push(det, 0.0, -60)
            monitor.Monitor.toggle_game(m)
            assert not det.counting and m.game.t_end is not None
            files = [f for f in os.listdir(d) if f.endswith("_game1.csv")]
            assert len(files) == 1
            rows = list(csv.reader(open(os.path.join(d, files[0]), encoding="utf-8")))
            assert rows[1][1:3] == ["Braking", "NORMAL"], rows
            m.game.start(0.0)                       # export carries the score breakdown
            m.game.sensor = True                    # (monitor.py sets this while the sensor is connected)
            m.game.end(34.0)
            n, path = export_csv(det, d, score=S.for_game(m.game, det, 50.0), game=m.game.number)
            out = list(csv.reader(open(path, encoding="utf-8")))
            assert ["score game 2", "category", "kept", "available", "lost", "detail"] in out
            assert ["", "Braking", "32", "35", "3", "1 normal"] in out and ["", "Total", "96", "100", "", ""] in out
        finally:
            C.IMU_LOG_DIR = saved


def _sensor_kin():
    imu = ImuState()
    kin = Kinematics()
    kin.imu, kin.sensor_ok, kin.source = imu, True, IMU
    return kin


def test_click_on_game_button():
    det, g = EventDetector(thresholds=TH), GameTimer()
    img = dashboard.render_data(_sensor_kin(), None, False, (1920, 1080), det, game=g, now=0.0)
    assert img.shape == (1080, 1920, 3) and dashboard.RESET_BTN == (0, 0, 0, 0)
    x, y, w, h = dashboard.GAME_BTN
    assert w > 0 and x > 1500 and y < 250
    calls = []
    m = types.SimpleNamespace(fullscreen=False, view="data", _disp=(1.0, 0, 0), reset=lambda: calls.append("reset"),
                              export_events=lambda: calls.append("export"), toggle_game=lambda: calls.append("game"))
    monitor.Monitor._on_mouse(m, monitor.cv2.EVENT_LBUTTONDOWN, x + w // 2, y + h // 2, 0, None)
    monitor.Monitor._on_mouse(m, monitor.cv2.EVENT_LBUTTONDOWN, 5, 5, 0, None)   # top-left: no hidden RESET
    assert calls == ["game"], calls
    dashboard.render_data(_sensor_kin(), None, False, (540, 621), det, game=g, now=0.0)
    assert dashboard.GAME_BTN == (0, 0, 0, 0)       # compact panel: key g only


def test_live_label_digits():
    assert not any(ch.isdigit() for ch in dashboard.live_label(-120)[0])
    assert any(ch.isdigit() for ch in dashboard.live_label(72)[0])


def test_views_render_in_every_state():
    det, g = EventDetector(thresholds=TH), GameTimer()
    kin = _sensor_kin()
    for now, action in ((0.0, None), (1.0, "start"), (25.0, None), (40.0, None), (41.0, "end"), (60.0, None)):
        if action == "start":
            g.start(now); det.start_game()
        elif action == "end":
            g.end(now); det.end_game()
        for size in ((1920, 1080), (1280, 720), (540, 621)):
            assert dashboard.render_data(kin, None, False, size, det, game=g, now=now).shape == (size[1], size[0], 3)
    kin_cam = Kinematics()                          # camera-only mode: no sensor at all
    assert dashboard.render_data(kin_cam, None, False, (1920, 1080), None, game=g, now=60.0).shape == (1080, 1920, 3)


def test_threshold_box_reads_config():
    table, notes = dashboard.threshold_rows()
    assert table[0] == (NORMAL, "20", "25", "-") and table[2] == (HARD, "20", "25", "20")
    assert [r[0] for r in table] == [NORMAL, MEDIUM, HARD]
    assert dict(notes) == {"Brake capped at": "200", "Turning above": "25 deg/s", "Min. duration": "0.3 s",
                           "Live deadband": "5"}
    saved = C.BRAKE_HARD_MIN, C.CORNER_MEDIUM_MIN
    C.BRAKE_HARD_MIN, C.CORNER_MEDIUM_MIN = 160, 55.5
    try:
        table, _ = dashboard.threshold_rows()
        assert table[2][2] == "160" and table[1][3] == "55.5"
    finally:
        C.BRAKE_HARD_MIN, C.CORNER_MEDIUM_MIN = saved


def test_preview_writes_data_preview():
    with tempfile.TemporaryDirectory() as d:
        img = dashboard.write_previews(d, docs=False)
        assert os.path.isfile(os.path.join(d, "data_preview.png")) and img.shape == (1080, 1920, 3)
        assert tuple(int(v) for v in img[200, 960]) == C.THEME["card"]          # white card on the light page
        assert tuple(int(v) for v in img[1075, 960]) == C.THEME["bg"]


def test_game_ends_by_itself_at_the_overtime_limit():
    saved = C.IMU_LOG_DIR, C.GAME_MAX_OVERTIME_S
    with tempfile.TemporaryDirectory() as d:
        C.IMU_LOG_DIR, C.GAME_MAX_OVERTIME_S = d, 30.0
        try:
            m = _fake_monitor(EventDetector(thresholds=TH))
            reported = []
            m.session = None
            m._report_result = lambda now: reported.append(now)
            monitor.Monitor._begin_game(m, 100.0)
            g = m.game
            monitor.Monitor._check_time_limit(m, 100.0 + g.duration + 29.9)   # -0:29: still running
            assert g.active(160.0) and g.state(159.9) == OVERTIME
            monitor.Monitor._check_time_limit(m, 100.0 + g.duration + 30.4)   # loop a bit late
            assert g.t_end == 100.0 + g.duration + 30.0 and g.end_reason == "time"
            assert g.clock(500.0) == "-0:30" and not m.events.counting
            monitor.Monitor._check_time_limit(m, 600.0)                      # already over: nothing more
            assert g.t_end == 100.0 + g.duration + 30.0

            C.GAME_MAX_OVERTIME_S = None                                     # no limit: overtime counts on
            monitor.Monitor._begin_game(m, 1000.0)
            monitor.Monitor._check_time_limit(m, 5000.0)
            assert m.game.active(5000.0)
        finally:
            C.IMU_LOG_DIR, C.GAME_MAX_OVERTIME_S = saved


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")

