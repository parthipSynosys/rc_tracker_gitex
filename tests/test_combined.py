"""Run: python tests/test_combined.py  (also works with pytest). The combined map + dashboard screen
(ui/combined.py): draws in every game state and window size, START / STOP and CSV clicks reach monitor.py.
No camera, sensor or window needed."""
import os
import sys
import tempfile
import types

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))

import combined
import config as C
import dashboard
import monitor
from events import EventDetector
from game import GameTimer
from imu_state import ImuState
from kinematics import IMU, Kinematics
from track import Track

SQUARE = Track([(200, 150), (1000, 150), (1000, 550), (200, 550)], closed=True, frame_size=(1280, 720))


def _kin(x=None, y=None):
    kin = Kinematics()
    kin.imu, kin.sensor_ok, kin.source = ImuState(), True, IMU
    if x is not None:
        kin.update(0.0, x, y, 80.0)
        kin.update(0.1, x + 5, y, 80.0)
    return kin


def test_draws_in_every_state_and_size():
    det, g = EventDetector(), GameTimer(30.0)
    det.counting = False
    states = [0.0]
    for size in ((1600, 900), (1920, 1080), (800, 600), (2560, 1080)):
        for track in (SQUARE, None):
            kin = _kin(600, 150)
            info = track.project(kin.pos_px, kin.scale) if track else None
            img = combined.render_combined(kin, track, info, [(590, 150), (600, 150)], (1280, 720), size, det, g, 0.0)
            assert img.shape == (size[1], size[0], 3)
    g.start(0.0)
    det.start_game()
    for now in (5.0, 29.0, 40.0):   # running, last seconds, overtime
        combined.render_combined(_kin(), SQUARE, None, [], (1280, 720), (1600, 900), det, g, now)
        states.append(g.state(now))
    g.end(41.0)
    img = combined.render_combined(_kin(), SQUARE, None, [], (1280, 720), (1600, 900), det, g, 50.0,
                                   popup=dict(time="0:41", over=True, score=85, available=100),
                                   toast=("Saved 0 events", True))
    assert img.shape == (900, 1600, 3) and g.state(50.0) == "FINISHED"


def test_start_button_click_and_no_csv_without_events():
    det = EventDetector()
    calls = []
    m = types.SimpleNamespace(fullscreen=False, view="dashboard", _disp=(1.0, 0, 0),
                              reset=lambda: calls.append("reset"), export_events=lambda: calls.append("export"),
                              toggle_game=lambda: calls.append("game"))
    for size in ((1600, 900), (1920, 1080), (1280, 800)):
        combined.render_combined(_kin(), SQUARE, None, [], (1280, 720), size, det, GameTimer(), 0.0)
        x, y, w, h = dashboard.GAME_BTN
        assert w > 0 and x + w <= size[0] and y + h <= size[1]
        assert dashboard.DOWNLOAD_BTN == (0, 0, 0, 0) and dashboard.RESET_BTN == (0, 0, 0, 0)
        monitor.Monitor._on_mouse(m, monitor.cv2.EVENT_LBUTTONDOWN, x + w // 2, y + h // 2, 0, None)
        monitor.Monitor._on_mouse(m, monitor.cv2.EVENT_LBUTTONDOWN, 5, 5, 0, None)
    assert calls == ["game"] * 3, calls


def test_preview():
    with tempfile.TemporaryDirectory() as d:
        img = combined.write_preview(os.path.join(d, "c.png"))
        assert os.path.isfile(os.path.join(d, "c.png")) and img.shape == (1080, 1920, 3)
        assert dashboard.DOWNLOAD_BTN[2] > 0          # the fake game has events: CSV (d) is clickable


def test_remaining_format():
    assert combined._fmt_remaining(36.8974) == ("00:36", ".897")
    assert combined._fmt_remaining(-4.12) == ("-00:04", ".120")
    assert combined._fmt_remaining(60.0) == ("01:00", ".000")
    driven, rest = combined._split([(0, 0), (10, 0), (10, 10)], 25.0, False)
    assert driven[-1] == (5.0, 0.0) and rest[0] == (5.0, 0.0)


# ------------------------------------------------------------------ event dots on the map
def _drive(det, t, secs, accel, hz=50):
    """Feed the detector and the dot tracker on one clock (wall = 1000 + t); the car moves 100 px/s along x."""
    for _ in range(int(round(secs * hz))):
        det.update(t, accel, wall=1000.0 + t)
        combined.update_marks(det, (100.0 + 100.0 * t, 300.0), 1000.0 + t)
        t += 1.0 / hz
    return t


def test_event_dot_stays_at_its_start_until_new_game():
    det = EventDetector()
    det.start_game()
    t = _drive(det, 0.0, 1.0, 0.0)
    t = _drive(det, t, 0.4, 60.0)                       # in progress: no dot yet (it may still be discarded)
    assert det.ongoing is not None and combined._marks == {}
    t = _drive(det, t, 0.4, 60.0)
    t = _drive(det, t, 0.5, 0.0)                        # finished + kept: dot where it began (t = 1.0 s)
    assert len(det.events) == 1 and det.events[0].level == "HARD"
    (key, p), = combined._marks.items()
    assert key[0] == "ACCEL" and abs(p[0] - 200.0) <= 2.0, p
    t = _drive(det, t, 20.0, 0.0)                       # much later, and after a second event: still there
    t = _drive(det, _drive(det, t, 0.8, -80.0), 0.5, 0.0)
    assert len(combined._marks) == 2 and combined._marks[key] == p
    det.end_game()
    _drive(det, t, 1.0, 0.0)                            # FINISHED: the dots stay
    assert len(combined._marks) == 2
    det.start_game()                                    # START GAME clears them
    _drive(det, t + 2, 0.1, 0.0)
    assert combined._marks == {}
    t = _drive(det, _drive(det, t + 3, 0.8, 70.0), 0.5, 0.0)
    assert len(combined._marks) == 1
    det.reset()                                         # RESET clears them too
    _drive(det, t, 0.1, 0.0)
    assert combined._marks == {}


def test_discarded_live_event_leaves_no_dot():
    det = EventDetector()
    det.start_game()
    t = _drive(det, 0.0, 0.5, 0.0)
    t = _drive(det, t, 0.2, 80.0)                       # too short
    t = _drive(det, t, 0.5, 0.0)
    t = _drive(det, t, 6.0, 80.0)                       # too long (> EVENT_MAX_DURATION_S): an offset
    t = _drive(det, t, 0.5, 0.0)
    assert not det.events and combined._marks == {} and det.discarded == 1


def test_hard_only_counts_score_and_csv():
    import csv
    import score as S
    from events import export_csv
    det, g = EventDetector(), GameTimer(30.0)
    g.start(0.0)
    g.sensor = True
    det.start_game()
    t = _drive(det, 0.0, 0.5, 0.0)
    for a in (35.0, -45.0):                             # just over 30: HARD, not NORMAL
        t = _drive(det, _drive(det, t, 0.6, a), 0.5, 0.0)
    assert det.count("ACCEL", "HARD") == 1 and det.count("BRAKE", "HARD") == 1
    assert det.count("ACCEL") == 1 and det.count("BRAKE") == 1
    g.end(20.0)
    sc = S.for_game(g, det, 20.0)
    kept = {c.key: c.kept for c in sc.categories}
    for cat in ("braking", "acceleration"):             # one HARD deduction each
        assert kept[cat] == max(0, C.SCORE_POINTS[cat] - C.SCORE_DEDUCT[cat]["HARD"]), kept
    with tempfile.TemporaryDirectory() as d:
        _, path = export_csv(det, d, score=sc, game=1)
        rows = list(csv.reader(open(path, encoding="utf-8")))
    levels = {r[3] for r in rows[1:] if len(r) > 3 and r[2] in ("Acceleration", "Braking")}
    assert levels == {"HARD"}, rows[:4]
    img = combined.render_combined(_kin(600, 150), SQUARE, None, [], (1280, 720), (1600, 900), det, g, 20.0)
    assert img.shape == (900, 1600, 3)
    assert dashboard.render_data(_kin(600, 150), None, False, (1920, 1080), det, game=g, now=20.0).shape == (1080, 1920, 3)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")
