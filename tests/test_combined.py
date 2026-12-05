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


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")
