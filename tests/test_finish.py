"""Run: python tests/test_finish.py  (also works with pytest). Game START / FINISH: leaving START, reaching FINISH
(anti-cheat distance / lap progress), marker lost, overtime, auto start, track.json and the track editor keys.
No camera or window needed: positions are fed as camera px with a 0.1 cm/px scale."""
import math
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
import track_editor
from events import EventDetector
from finish import FINISHED, LEFT_START, FinishWatcher
from game import ARMED, BY_BUTTON, BY_FINISH, FINISHED as G_FINISHED, OVERTIME, RUNNING, GameTimer
from track import Track, game_points

SCALE = 0.1   # cm per camera px: radius 8 cm = 80 px


def fake_monitor(track):
    m = types.SimpleNamespace(game=GameTimer(), events=EventDetector(), _imu_connected=True, _toast=None,
                              _dl_flash_until=0.0, track=track, finish=FinishWatcher(), _popup=None,
                              kin=types.SimpleNamespace(pos_px=None, scale=SCALE, distance=0.0))
    m.events.counting = False
    m._begin_game = lambda now: monitor.Monitor._begin_game(m, now)
    m._end_game = lambda now, why: monitor.Monitor._end_game(m, now, why)
    return m


def drive(m, path, t0, dt=0.1, info=None):
    """Move the car along `path` (camera px, None = marker lost), one frame per point, dt s apart.
    Returns the time of the frame where the game ended (None = still running)."""
    k = m.kin
    for i, p in enumerate(path):
        now = t0 + i * dt
        if p is not None and k.pos_px is not None:
            k.distance += math.dist(p, k.pos_px) * SCALE     # like kin.distance: only while seen
        if p is not None:
            k.pos_px = p
        else:
            k.pos_px = None
        prog = info(p) if (info and p is not None) else None
        was = m.game.active(now)
        monitor.Monitor._check_finish(m, prog, now)
        if was and not m.game.active(now):
            return now
    return None


def line(a, b, step=10.0):
    n = max(1, int(math.dist(a, b) / step))
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]


def ring(cx=640.0, cy=360.0, r=300.0, n=48):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def start_game(m):
    monitor.Monitor.toggle_game(m)
    return m.game.t_start


# ------------------------------------------------------------------ open track
def test_reaches_finish_after_leaving_start():
    tr = Track([(100, 300), (1300, 300)], start=(100, 300), finish=(1300, 300))
    m = fake_monitor(tr)
    m.kin.pos_px = (100, 300)
    t0 = start_game(m)
    t_end = drive(m, line((100, 300), (1300, 300)), t0)
    assert t_end is not None and m.game.end_reason == BY_FINISH and m.game.state(t_end + 50) == G_FINISHED
    x_end = m.kin.pos_px[0]
    assert 1220 <= x_end <= 1230, x_end                   # within 8 cm (80 px) of FINISH
    assert m.game.elapsed(t_end + 99) == t_end - t0            # frozen at that frame
    assert m._popup is not None and m._popup[0]["time"] == m.game.clock(t_end)


def test_finish_before_leaving_start_or_too_short_does_not_end():
    tr = Track([(100, 300), (1100, 300)], start=(100, 300), finish=(150, 300))   # FINISH inside the START zone
    m = fake_monitor(tr)
    m.kin.pos_px = (100, 300)
    t0 = start_game(m)
    assert drive(m, line((100, 300), (160, 300), 2.0), t0) is None and m.game.active(t0 + 10)
    tr = Track([(100, 300), (1100, 300)], start=(100, 300), finish=(400, 300))   # 30 cm away < 100 cm
    m = fake_monitor(tr)
    m.kin.pos_px = (100, 300)
    t0 = start_game(m)
    assert drive(m, line((100, 300), (420, 300)), t0) is None
    assert m.finish.left_start and m.finish.distance < C.GAME_MIN_DISTANCE_CM
    # drives on and comes back: now far enough
    t_end = drive(m, line((420, 300), (900, 300)) + line((900, 300), (400, 300)), t0 + 10)
    assert t_end is not None and m.game.end_reason == BY_FINISH


def test_finish_in_overtime():
    tr = Track([(100, 300), (1100, 300)], start=(100, 300), finish=(1100, 300))
    m = fake_monitor(tr)
    m.kin.pos_px = (100, 300)
    t0 = start_game(m)
    path = line((100, 300), (1100, 300))
    t_end = drive(m, path, t0, dt=36.0 / len(path))           # slow: reaches FINISH after 0:30
    assert t_end is not None and m.game.state(t_end) == G_FINISHED and m.game.end_reason == BY_FINISH
    over = m.game.overtime(t_end + 100)
    assert over > 4 and m.game.clock(t_end + 100).startswith("-")
    sc = S.for_game(m.game, m.events, t_end + 100)
    assert sc.categories[3].kept == S.time_points(over) == 15 - int(over // 4)
    assert m._popup[0]["over"] is True


def test_marker_lost_at_finish_waits_until_seen():
    tr = Track([(100, 300), (1300, 300)], start=(100, 300), finish=(1300, 300))
    m = fake_monitor(tr)
    m.kin.pos_px = (100, 300)
    t0 = start_game(m)
    assert drive(m, line((100, 300), (1200, 300)), t0) is None             # just outside the radius
    m.kin.distance += 9.0                                                    # drove on unseen into FINISH
    assert drive(m, [None] * 20, t0 + 20) is None and m.game.active(t0 + 30)
    t_end = drive(m, [(1295, 302)], t0 + 30)                                 # seen again inside: ends
    assert t_end == t0 + 30 and m.game.end_reason == BY_FINISH


# ------------------------------------------------------------------ closed ring, START = FINISH
def test_lap_start_equals_finish():
    pts = ring()
    tr = Track(pts, closed=True, start=pts[0], finish=pts[0])
    m = fake_monitor(tr)
    saved = C.GAME_MIN_DISTANCE_CM
    C.GAME_MIN_DISTANCE_CM = 1e9          # only the lap progress rule here
    try:
        m.kin.pos_px = pts[0]
        t0 = start_game(m)
        info = lambda p: tr.project(p, SCALE)
        out = pts[:13]                     # ~25 % of the lap ...
        assert drive(m, out + out[::-1], t0, info=info) is None    # ... and back to START: no end
        assert m.game.active(t0 + 5) and abs(m.finish.covered) < 5
        t_end = drive(m, pts + [pts[0]], t0 + 10, info=info)       # a full lap: ends on the way back in
        assert t_end is not None and m.game.end_reason == BY_FINISH and m.finish.covered > 50
    finally:
        C.GAME_MIN_DISTANCE_CM = saved
    m = fake_monitor(tr)                   # right after START: never an instant end
    m.kin.pos_px = pts[0]
    t0 = start_game(m)
    assert drive(m, [pts[0], pts[1], pts[0], pts[-1], pts[0]], t0, info=lambda p: tr.project(p, SCALE)) is None


# ------------------------------------------------------------------ auto start, button
def test_auto_start_timer_starts_when_leaving_start():
    tr = Track([(100, 300), (1100, 300)], start=(100, 300), finish=(1100, 300))
    m = fake_monitor(tr)
    saved = C.GAME_AUTO_START
    C.GAME_AUTO_START = True
    try:
        m.kin.pos_px = (100, 300)
        monitor.Monitor.toggle_game(m)
        assert m.game.state(0.0) == ARMED and not m.game.active(0.0) and m.game.number == 1
        assert not m.events.counting
        path = line((100, 300), (300, 300))
        drive(m, path, 500.0)
        left_at = 500.0 + next(i for i, p in enumerate(path) if math.dist(p, (100, 300)) * SCALE > 8) * 0.1
        assert m.game.state(left_at) == RUNNING and abs(m.game.t_start - left_at) < 1e-9 and m.events.counting
        assert m.game.number == 1
        monitor.Monitor.toggle_game(m)                     # END by button
        assert m.game.end_reason == BY_BUTTON
        monitor.Monitor.toggle_game(m)                     # arm game 2, then cancel
        assert m.game.state(0) == ARMED and m.game.number == 2
        monitor.Monitor.toggle_game(m)
        assert m.game.number == 1 and m.game.state(0) == G_FINISHED
    finally:
        C.GAME_AUTO_START = saved


def test_data_view_shows_how_it_ended():
    det = EventDetector()
    from kinematics import Kinematics
    kin = Kinematics()
    for reason in (BY_FINISH, BY_BUTTON):
        g = GameTimer(); g.start(0.0); g.end(20.0, reason)
        img = dashboard.render_data(kin, None, False, (1920, 1080), det, game=g, now=30.0)
        assert img.shape == (1080, 1920, 3)
    g = GameTimer(); g.arm()
    assert dashboard.render_data(kin, None, False, (1920, 1080), det, game=g, now=30.0).shape == (1080, 1920, 3)


def test_map_draws_flags_and_popup():
    from kinematics import Kinematics
    kin = Kinematics()
    kin.update(0.0, 640, 360, 80.0)
    pts = ring()
    tr = Track(pts, closed=True, start=pts[0], finish=pts[0], frame_size=(1280, 720))
    plain = dashboard.render_map(kin, tr, None, (), (1280, 720), (960, 540))
    pop = dashboard.render_map(kin, tr, None, (), (1280, 720), (960, 540),
                               dict(time="-0:04", over=True, score=82, available=100))
    assert plain.shape == pop.shape == (540, 960, 3) and (plain != pop).any()


# ------------------------------------------------------------------ track.json + editor
def test_track_json_start_finish_and_fallback():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "track.json")
        Track([(10, 20), (300, 40), (500, 60)], start=(11, 21), finish=(499, 59), finish_radius_cm=6).save(path)
        t = Track.load(path)
        assert t.start == (11.0, 21.0) and t.finish == (499.0, 59.0) and game_points(t) == ((11.0, 21.0), (499.0, 59.0), 6.0)
        Track([(10, 20), (300, 40), (500, 60)]).save(path)        # no start / finish in the file
        t = Track.load(path)
        assert t.start is None and game_points(t) == ((10.0, 20.0), (500.0, 60.0), C.GAME_FINISH_RADIUS_CM)
        t.closed = True                                           # loop: FINISH = START
        assert game_points(t)[0] == game_points(t)[1] == (10.0, 20.0)
    saved = C.GAME_START_PX, C.GAME_FINISH_PX
    C.GAME_START_PX, C.GAME_FINISH_PX = (5, 6), (7, 8)            # config fallback before the track ends
    try:
        assert game_points(Track([(10, 20), (500, 60)]))[:2] == ((5.0, 6.0), (7.0, 8.0))
        assert game_points(None)[:2] == ((5.0, 6.0), (7.0, 8.0))
    finally:
        C.GAME_START_PX, C.GAME_FINISH_PX = saved


def test_editor_keys_place_and_save():
    saved = C.TRACK_FILE
    with tempfile.TemporaryDirectory() as d:
        C.TRACK_FILE = os.path.join(d, "track.json")
        try:
            tr, state = Track([(10, 20), (300, 40)]), {"msg": "", "place": None}
            track_editor.handle_key(tr, state, ord("s"))
            track_editor.handle_click(tr, state, 50, 60)
            track_editor.handle_key(tr, state, ord("f"))
            track_editor.handle_click(tr, state, 50, 60)          # same spot: a lap
            track_editor.handle_click(tr, state, 400, 80)         # no key: a normal waypoint
            assert tr.start == tr.finish == (50.0, 60.0) and tr.points[-1] == (400.0, 80.0)
            assert track_editor.handle_key(tr, state, ord("w")) is True
            t = Track.load()
            assert t.start == t.finish == (50.0, 60.0) and len(t.points) == 3
        finally:
            C.TRACK_FILE = saved


def test_export_writes_how_the_game_ended():
    import csv
    from events import export_csv
    det = EventDetector()
    det.start_game()
    for i in range(80):                    # one braking event
        det.update(i * 0.01, -120.0 if 20 <= i < 60 else 0.0, wall=1_700_000_000.0 + i * 0.01)
    g = GameTimer(); g.start(0.0); g.sensor = True; g.end(20.0, BY_FINISH)
    with tempfile.TemporaryDirectory() as d:
        _, path = export_csv(det, d, score=S.for_game(g, det, 30.0), game=g.number, ended=g.end_reason)
        rows = list(csv.reader(open(path, encoding="utf-8")))
    assert ["", "ended", "finish", "", "", ""] in rows


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")
