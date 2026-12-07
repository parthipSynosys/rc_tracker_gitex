"""Run: python tests/test_followline.py  (also works with pytest). FOLLOW LINE mode: checkpoints along the route
are reached in order (one message each, new round from the first), the screen draws in every size, and the header
switch toggles the mode from both screens. No camera, sensor or window needed."""
import os
import sys
import types

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))

import combined
import config as C
import dashboard
import follow
import monitor
from events import EventDetector
from followline import FollowLine, point_at
from game import GameTimer
from kinematics import Kinematics
from track import Track

SQUARE = Track([(200, 150), (1000, 150), (1000, 550), (200, 550)], closed=True, frame_size=(1280, 720))
SPEC = ((25.0, "A", "first"), (50.0, "B", "second"), (75.0, "C", "third"))
SCALE = 0.1   # cm per px: FOLLOW_REACH_CM 12 cm = 120 px


def _lap(fl, steps=400):
    """Drive one lap of SQUARE; returns the messages in the order they fired."""
    pts = SQUARE.points + [SQUARE.points[0]]
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        for i in range(steps // 4):
            p = (a[0] + (b[0] - a[0]) * i / (steps // 4), a[1] + (b[1] - a[1]) * i / (steps // 4))
            cp = fl.update(p, SCALE)
            if cp is not None:
                out.append(cp.message)
    return out


def test_point_at_follows_the_route():
    assert point_at(SQUARE, 0.0) == (200, 150)
    assert point_at(SQUARE, 25.0) == (800.0, 150.0)           # loop length 2400 px: 25 % = 600 px along the top
    assert point_at(SQUARE, 50.0) == (1000.0, 550.0)          # 1200 px = second corner
    open_line = Track([(0, 0), (100, 0)])
    assert point_at(open_line, 50.0) == (50.0, 0.0)


def test_checkpoints_fire_once_each_in_order_and_new_round():
    fl = FollowLine(SQUARE, SPEC)
    assert _lap(fl) == ["first", "second", "third"]
    assert fl.done == 3 and fl.rounds == 1 and fl.next == 0
    assert [cp.message for _, cp in fl.log] == ["first", "second", "third"]   # activity list, oldest first
    assert _lap(fl) == ["first", "second", "third"]            # next lap: again, first clears the old ticks
    assert fl.rounds == 2


def test_out_of_order_and_lost_marker_do_not_fire():
    fl = FollowLine(SQUARE, SPEC)
    assert fl.update(point_at(SQUARE, 50.0), SCALE) is None    # B before A: nothing
    assert fl.update(None, SCALE) is None and fl.update(point_at(SQUARE, 25.0), None) is None
    assert fl.update(point_at(SQUARE, 25.0), SCALE).message == "first"
    assert fl.update(point_at(SQUARE, 25.0), SCALE) is None    # standing on it: only once
    fl.reset()
    assert fl.done == 0 and fl.next == 0
    assert FollowLine(None, SPEC).update((0, 0), SCALE) is None   # no route: no checkpoints


def test_zone_and_status():
    fl = FollowLine(SQUARE, SPEC)
    assert fl.zone(point_at(SQUARE, 50.0), SCALE).label == "B"
    assert fl.zone((600, 350), SCALE) is None
    fl.observe(True, False)
    assert fl.idle_since is not None and fl.last_seen is not None
    fl.observe(True, True)
    assert fl.idle_since is None


def test_screen_draws_in_every_size():
    for size in ((1600, 900), (1920, 1080), (800, 600), (2560, 1080)):
        for track in (SQUARE, None):
            kin = Kinematics()
            kin.update(0.0, 600, 150, 80.0)
            kin.update(0.1, 610, 150, 80.0)
            fl = FollowLine(track, SPEC)
            event = None
            if track is not None:
                cp = fl.update(point_at(track, 25.0), kin.scale)
                event = (cp, 10.0)
            info = track.project(kin.pos_px, kin.scale) if track else None
            for now in (10.1, 11.0, 30.0):   # bubble popping in, showing, gone
                img = follow.render_follow(kin, track, info, (1280, 720), size, fl, now, event)
                assert img.shape == (size[1], size[0], 3)
            x, y, w, h = dashboard.FOLLOW_BTN
            assert w > 0 and x + w <= size[0] and y + h <= size[1]
            assert dashboard.GAME_BTN == (0, 0, 0, 0)
    assert follow.render_follow(Kinematics(), SQUARE, None, (1280, 720), (1600, 900)).shape == (900, 1600, 3)


def test_switch_click_toggles_from_both_screens():
    calls = []
    m = types.SimpleNamespace(fullscreen=False, view="dashboard", _disp=(1.0, 0, 0),
                              reset=lambda: calls.append("reset"), export_events=lambda: calls.append("export"),
                              toggle_game=lambda: calls.append("game"), toggle_follow=lambda: calls.append("follow"))
    combined.render_combined(Kinematics(), SQUARE, None, [], (1280, 720), (1600, 900), EventDetector(), GameTimer(), 0.0)
    x, y, w, h = dashboard.FOLLOW_BTN
    monitor.Monitor._on_mouse(m, monitor.cv2.EVENT_LBUTTONDOWN, x + w // 2, y + h // 2, 0, None)
    follow.render_follow(Kinematics(), SQUARE, None, (1280, 720), (1600, 900), FollowLine(SQUARE))
    x, y, w, h = dashboard.FOLLOW_BTN
    monitor.Monitor._on_mouse(m, monitor.cv2.EVENT_LBUTTONDOWN, x + w // 2, y + h // 2, 0, None)
    assert calls == ["follow", "follow"], calls


def test_toggle_follow_ends_a_running_game():
    m = monitor.Monitor.__new__(monitor.Monitor)
    m.follow, m._fl_event, m._popup = False, None, None
    m.game, m.events, m.track = GameTimer(30.0), EventDetector(), SQUARE
    m.followline = FollowLine(SQUARE, SPEC)
    m.followline.update(point_at(SQUARE, 25.0), SCALE)
    import time
    m.game.start(time.perf_counter())
    m.events.start_game()
    m.toggle_follow()
    assert m.follow and not m.game.active(time.perf_counter()) and m.followline.done == 0
    m.toggle_follow()
    assert not m.follow


def test_preview():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        img = follow.write_preview(os.path.join(d, "f.png"))
        assert os.path.isfile(os.path.join(d, "f.png")) and img.shape == (1080, 1920, 3)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")
