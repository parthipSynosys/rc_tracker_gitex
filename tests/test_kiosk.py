"""Run: python tests/test_kiosk.py  (also works with pytest). Kiosk / backend: start_session -> ack -> countdown ->
the existing toggle_game -> one result; busy rejection; g cancels the countdown; outbox resend after a restart;
BACKEND_ENABLED = False makes no request; payload JSON; countdown UI; admin START with nobody playing ->
start_request (queued -> the session's normal countdown and game; not queued / offline / no reply -> local
toggle_game); player_summary -> results popup (all attempts + best). No camera, sensor, window or network: the
HTTP transport is a fake in memory."""
import json
import os
import re
import sys
import tempfile
import threading
import time
import types
import urllib.error
from urllib.parse import parse_qs, urlparse

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor", "net"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))

import numpy as np

import backend_client as BC
import combined
import config as C
import dashboard
import monitor
import score as S
from events import BRAKE, HARD, EventDetector, Thresholds
from finish import FinishWatcher
from game import BY_BUTTON, GameTimer
from payload import result_payload, status_payload

HZ = 100
TH = Thresholds(accel_min=20.0, accel_medium=50.0, accel_hard=100.0,
                brake_min=40.0, brake_medium=100.0, brake_hard=150.0, brake_peak_max=200.0,
                hyst=0.5, min_duration=0.3, glitch=300.0, glitch_hold=0.3,
                corner_medium=50.0, corner_hard=100.0, turn=25.0, turn_hyst=0.5,
                max_duration=5.0, corner_max_duration=5.0, corner_max_deg=360.0, rezero_still=1.0,
                offset_warn=1.0, offset_warn_max=5.0, gap=1.0)
ISO = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}[+-]\d\d:\d\d$")
RESULT_KEYS = {"device_id", "session_id", "game_number", "started_at", "ended_at", "end_reason", "elapsed_s",
               "overtime_s", "clock", "sensor_connected", "score", "counts", "events", "distance_cm"}
STATUS_KEYS = {"device_id", "session_id", "state", "countdown_left", "clock", "elapsed_s", "live_score", "events",
               "sensor_connected", "camera_ok", "sent_at"}


def cmd(sid="s-1", name="Aisha K.", attempt=2, mx=3, countdown=6):
    return {"type": "start_session", "session_id": sid, "player_name": name, "attempt": attempt,
            "max_attempts": mx, "countdown_s": countdown}


class FakeServer:
    """Transport for BackendClient: serves queued commands on the long poll, records every POST."""

    def __init__(self, commands=(), fail=False, result_reply=(200, {"ok": True}),
                 start_reply=(200, {"queued": True, "session_id": "s-2"})):
        self.commands, self.fail, self.result_reply = list(commands), fail, result_reply
        self.start_reply = start_reply   # (code, body), "hang" (no answer until the timeout) or "fail" (network)
        self.posts, self.gets, self.keys = [], 0, set()
        self.lock = threading.Lock()

    def __call__(self, method, url, headers, body, timeout):
        if method == "POST" and urlparse(url).path == "/api/device/start_request" and not self.fail:
            with self.lock:              # answered outside the lock: a hanging reply must not block the poll
                self.keys.add(headers.get("X-Device-Key"))
                self.posts.append(("/api/device/start_request", json.loads(body)))
                r = self.start_reply
            if r == "hang":
                time.sleep(timeout)
                raise TimeoutError("timed out")
            if r == "fail":
                raise urllib.error.URLError("connection refused")
            return r[0], (r[1] if isinstance(r[1], bytes) else json.dumps(r[1]).encode())
        with self.lock:
            self.keys.add(headers.get("X-Device-Key"))
            if self.fail:
                raise urllib.error.URLError("connection refused")
            u = urlparse(url)
            if method == "GET":
                self.gets += 1
                assert u.path == "/api/device/commands" and parse_qs(u.query)["device_id"] == ["track-1"]
                c = self.commands.pop(0) if self.commands else None
                if c is not None:
                    return 200, json.dumps({"command": c}).encode()
            else:
                self.posts.append((u.path, json.loads(body)))
                if u.path == "/api/device/results":
                    code, reply = self.result_reply
                    return code, json.dumps(reply).encode()
                return 200, b'{"ok": true}'
        time.sleep(0.01)   # empty long poll
        return 204, b""

    def sent(self, path):
        with self.lock:
            return [p for pa, p in self.posts if pa == path]


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def client(server, outbox):
    return BC.BackendClient("http://backend.test", "track-1", "secret-key", outbox, server, poll_wait=1,
                            log=lambda *a: None)


def kiosk_monitor(backend):
    """Monitor without camera / sensor / windows; toggle_game is the real one, its calls are recorded."""
    m = monitor.Monitor.__new__(monitor.Monitor)
    m.game, m.events = GameTimer(), EventDetector(thresholds=TH)
    m.events.counting = False
    m.finish, m.track, m.follow, m._popup, m._fl_event = FinishWatcher(), None, False, None, None
    m._imu_connected, m._camera_ok = True, True
    m.backend, m.session, m.countdown_until = backend, None, None
    m._go_until, m._status_due, m._last_player = 0.0, 0.0, None
    m._start_pending, m._start_queued = None, False
    m._summary, m._attempts = None, None
    m.calls = []

    def toggle_game():
        m.calls.append("toggle_game")
        monitor.Monitor.toggle_game(m)
    m.toggle_game = toggle_game
    return m


def brake(det, t, wall0):
    """One HARD braking event (0.6 s at -170 cm/s^2). Returns the end time."""
    for secs, a in ((0.3, 0.0), (0.6, -170.0), (0.3, 0.0)):
        for _ in range(int(secs * HZ)):
            det.update(t, a, wall=wall0 + t)
            t += 1 / HZ
    return t


class _Tmp:
    """Temp folder; game CSVs go there too (config IMU_LOG_DIR), restored afterwards."""

    def __enter__(self):
        self.d = tempfile.TemporaryDirectory()
        self.saved = C.IMU_LOG_DIR, C.BACKEND_ENABLED
        C.IMU_LOG_DIR = self.d.name
        return self.d.name

    def __exit__(self, *exc):
        C.IMU_LOG_DIR, C.BACKEND_ENABLED = self.saved
        self.d.cleanup()


# ------------------------------------------------------------------ the whole flow
def test_start_ack_countdown_game_result():
    with _Tmp() as d:
        srv = FakeServer([cmd()])
        b = client(srv, os.path.join(d, "outbox.jsonl"))
        b.start()
        try:
            m = kiosk_monitor(b)
            assert wait_for(lambda: not b.commands.empty())
            t0 = time.perf_counter()
            m._tick_backend(t0)
            assert m.session["session_id"] == "s-1" and m.session["player_name"] == "Aisha K."
            assert abs(m.countdown_until - (t0 + 6.0)) < 1e-9 and m.calls == []
            assert wait_for(lambda: srv.sent("/api/device/ack"))
            assert srv.sent("/api/device/ack") == [{"device_id": "track-1", "session_id": "s-1", "accepted": True}]
            assert srv.keys == {"secret-key"}
            assert wait_for(lambda: srv.sent("/api/device/status"))
            st = srv.sent("/api/device/status")[0]
            assert set(st) == STATUS_KEYS and st["state"] == "COUNTDOWN" and st["countdown_left"] == 6
            assert st["session_id"] == "s-1" and ISO.match(st["sent_at"])
            ui = m._kiosk_ui(t0 + 2.5)
            assert ui["driver"] == "Aisha K." and ui["attempt"] == (2, 3) and abs(ui["countdown"] - 3.5) < 1e-9
            for dt in (1.0, 3.0, 5.0, 5.99):         # the countdown runs; no game yet
                m._tick_backend(t0 + dt)
                assert m.calls == [] and not m.game.active(time.perf_counter())
            m._tick_backend(t0 + 6.0)                # 0 -> the existing START GAME
            assert m.calls == ["toggle_game"] and m.countdown_until is None
            assert m.game.active(time.perf_counter()) and m.game.number == 1 and m.session is not None
            assert m._kiosk_ui(t0 + 6.1)["go"] and not m._kiosk_ui(t0 + 6.0 + C.GO_SHOW_S + 0.01)["go"]
            # drive: one HARD braking, 312.5 cm
            brake(m.events, 0.0, time.time())
            m.finish.update(None, None, 100.0)
            m.finish.update(None, None, 412.5)
            assert srv.sent("/api/device/results") == []
            m.toggle_game()                          # END GAME by button (unchanged)
            assert m.session is None and m.game.end_reason == BY_BUTTON
            now = m.game.t_end
            expected = S.for_game(m.game, m.events, now)
            assert wait_for(lambda: srv.sent("/api/device/results"))
            time.sleep(0.1)
            res = srv.sent("/api/device/results")
            assert len(res) == 1, res
            r = res[0]
            assert set(r) == RESULT_KEYS
            json.dumps(r, allow_nan=False)
            assert r["device_id"] == "track-1" and r["session_id"] == "s-1" and r["game_number"] == 1
            assert ISO.match(r["started_at"]) and ISO.match(r["ended_at"]) and r["started_at"] <= r["ended_at"]
            assert r["end_reason"] == "button" and r["clock"] == m.game.clock(now)
            assert r["elapsed_s"] == round(m.game.elapsed(now), 2) and r["overtime_s"] == 0.0
            assert r["sensor_connected"] is True and r["distance_cm"] == 312.5
            assert r["score"]["total"] == expected.total == 100 - C.SCORE_DEDUCT["braking"][HARD]
            assert r["score"]["available"] == 100
            assert [c["key"] for c in r["score"]["categories"]] == ["braking", "acceleration", "cornering", "time"]
            bc = r["score"]["categories"][0]
            assert bc == {"key": "braking", "name": "Braking", "kept": 23, "available": 35, "lost": 12,
                          "detail": "1 hard"}
            assert r["counts"] == {"BRAKE": {"NORMAL": 0, "MEDIUM": 0, "HARD": 1},
                                   "ACCEL": {"NORMAL": 0, "MEDIUM": 0, "HARD": 0},
                                   "CORNER": {"MEDIUM": 0, "HARD": 0}}
            assert len(r["events"]) == 1
            e = r["events"][0]
            assert set(e) == {"time", "type", "level", "peak_cms2", "duration_s", "direction", "turn_deg"}
            assert e["type"] == BRAKE and e["level"] == HARD and e["peak_cms2"] == 170.0
            assert re.match(r"^\d\d:\d\d:\d\d\.\d$", e["time"]) and e["direction"] is None and e["turn_deg"] is None
            assert wait_for(lambda: b.pending_results == 0)
            m._tick_backend(time.perf_counter() + 100)   # after the game: idle again, no second result
            time.sleep(0.1)
            assert len(srv.sent("/api/device/results")) == 1
        finally:
            b.stop()


def test_follow_line_is_turned_off_by_start_session():
    with _Tmp() as d:
        srv = FakeServer()
        b = client(srv, os.path.join(d, "o.jsonl"))
        m = kiosk_monitor(b)
        m.follow = True
        b.commands.put(cmd())
        m._tick_backend(time.perf_counter())
        assert not m.follow and m.session is not None and m.countdown_until is not None


def test_busy_rejection():
    with _Tmp() as d:
        srv = FakeServer()
        b = client(srv, os.path.join(d, "o.jsonl"))
        m = kiosk_monitor(b)
        acks = []
        b.ack = lambda sid, ok, reason=None: acks.append((sid, ok, reason))
        t0 = time.perf_counter()
        b.commands.put(cmd("a"))
        m._tick_backend(t0)
        b.commands.put(cmd("b"))                 # during the countdown
        m._tick_backend(t0 + 1)
        b.commands.put(cmd("a"))                 # the same session again (first ack lost): still accepted
        m._tick_backend(t0 + 2)
        assert acks == [("a", True, None), ("b", False, "busy"), ("a", True, None)]
        assert m.session["session_id"] == "a"
        # a local game (key g, no session) is running -> busy, and it is never reported
        m2 = kiosk_monitor(b)
        m2.toggle_game()
        acks.clear()
        b.commands.put(cmd("c"))
        m2._tick_backend(time.perf_counter())
        assert acks == [("c", False, "busy")] and m2.session is None
        posted = []
        b.post_result = posted.append
        m2.toggle_game()                         # END: local game, no session -> nothing posted
        assert posted == [] and m2.calls == ["toggle_game", "toggle_game"]


def test_g_cancels_the_countdown_only():
    with _Tmp() as d:
        srv = FakeServer()
        b = client(srv, os.path.join(d, "o.jsonl"))
        m = kiosk_monitor(b)
        acks, posted = [], []
        b.ack = lambda sid, ok, reason=None: acks.append((sid, ok, reason))
        b.post_result = posted.append
        t0 = time.perf_counter()
        b.commands.put(cmd())
        m._tick_backend(t0)
        m._tick_backend(t0 + 2)
        monitor.Monitor._game_key(m)             # key g / space during the countdown
        assert m.countdown_until is None and m.session is None and m.calls == []
        for dt in (6.0, 7.0, 20.0):
            m._tick_backend(t0 + dt)
        assert m.calls == [] and m.game.number == 0 and acks == [("s-1", True, None)] and posted == []
        assert m._kiosk_ui(t0 + 7)["register_hint"]
        starts = []
        b.request_start = lambda: starts.append(1)
        monitor.Monitor._game_key(m)             # no countdown, nobody playing: g asks the backend (see below)
        assert starts == [1] and m.calls == [] and m._start_pending is not None


def test_status_heartbeat_rate():
    with _Tmp() as d:
        b = client(FakeServer(), os.path.join(d, "o.jsonl"))
        m = kiosk_monitor(b)
        sent = []
        b.send_status = lambda p: sent.append(p)
        t0 = time.perf_counter()
        for i in range(41):                      # idle for 4 s, ticking every 0.1 s
            m._tick_backend(t0 + i * 0.1)
        assert len(sent) == 3 and all(p["state"] == "IDLE" and p["session_id"] is None for p in sent)
        sent.clear()
        b.commands.put(cmd(countdown=3))
        for i in range(30):                      # countdown 3 s: every 0.5 s, 3 -> 1
            m._tick_backend(t0 + 5 + i * 0.1)
        assert [p["countdown_left"] for p in sent] == [3, 3, 2, 2, 1, 1]
        assert all(set(p) == STATUS_KEYS and p["state"] == "COUNTDOWN" for p in sent)
        json.dumps(sent, allow_nan=False)


# ------------------------------------------------------------------ admin START with nobody playing
def test_start_queued_then_the_session_runs_the_normal_game():
    with _Tmp() as d:
        srv = FakeServer(start_reply=(200, {"queued": True, "session_id": "s-2"}))
        b = client(srv, os.path.join(d, "o.jsonl"))
        b.start()
        try:
            m = kiosk_monitor(b)
            t0 = time.perf_counter()
            assert m._kiosk_ui(t0)["register_hint"] and not m._kiosk_ui(t0)["starting"]
            monitor.Monitor._game_key(m, t0)                 # admin presses START (g / space)
            assert m._start_pending == t0 and m.calls == []
            ui = m._kiosk_ui(t0)
            assert ui["starting"] and not ui["register_hint"]
            monitor.Monitor._game_key(m, t0 + 0.1)           # a second press while pending: nothing
            assert wait_for(lambda: not b.start_replies.empty())
            assert srv.sent("/api/device/start_request") == [{"device_id": "track-1"}]
            assert srv.keys == {"secret-key"}
            m._tick_backend(t0 + 0.2)                        # queued: wait for the start_session
            assert m._start_queued and m.calls == [] and m.session is None
            for dt in (3.0, 5.0, 9.9):                       # no local game while it is on its way
                m._tick_backend(t0 + dt)
                monitor.Monitor._game_key(m, t0 + dt)        # presses meanwhile do nothing either
            assert m.calls == [] and m._kiosk_ui(t0 + 9.9)["starting"]
            time.sleep(0.1)
            assert len(srv.sent("/api/device/start_request")) == 1
            with srv.lock:                                   # the backend's start_session arrives on the poll
                srv.commands.append(cmd("s-2", "Omar B.", attempt=3, countdown=3))
            assert wait_for(lambda: not b.commands.empty())
            t1 = t0 + 9.95
            m._tick_backend(t1)
            assert m.session["session_id"] == "s-2" and abs(m.countdown_until - (t1 + 3.0)) < 1e-9
            assert m._start_pending is None and not m._start_queued
            ui = m._kiosk_ui(t1)
            assert not ui["starting"] and ui["driver"] == "Omar B." and ui["attempt"] == (3, 3)
            assert wait_for(lambda: srv.sent("/api/device/ack"))
            assert srv.sent("/api/device/ack") == [{"device_id": "track-1", "session_id": "s-2", "accepted": True}]
            m._tick_backend(t1 + 2.9)
            assert m.calls == []
            m._tick_backend(t1 + 3.0)                        # countdown 0 -> the existing START GAME
            assert m.calls == ["toggle_game"] and m.game.active(time.perf_counter()) and m.game.number == 1
            brake(m.events, 0.0, time.time())
            m.toggle_game()                                  # END GAME
            assert m.session is None
            assert wait_for(lambda: srv.sent("/api/device/results"))
            time.sleep(0.1)
            res = srv.sent("/api/device/results")
            assert len(res) == 1 and res[0]["session_id"] == "s-2" and res[0]["game_number"] == 1
            assert set(res[0]) == RESULT_KEYS
            m._tick_backend(time.perf_counter() + 100)
            assert m.calls == ["toggle_game"] * 2 and len(srv.sent("/api/device/start_request")) == 1   # START, END
        finally:
            b.stop()


def test_start_not_queued_starts_a_local_game():
    with _Tmp() as d:
        srv = FakeServer(start_reply=(200, {"queued": False, "reason": "no player waiting"}))
        b = client(srv, os.path.join(d, "o.jsonl"))
        b.start()
        try:
            m = kiosk_monitor(b)
            t0 = time.perf_counter()
            monitor.Monitor._game_key(m, t0)
            assert wait_for(lambda: not b.start_replies.empty())
            m._tick_backend(t0 + 0.1)
            assert m.calls == ["toggle_game"] and m.game.active(time.perf_counter()) and m.session is None
            assert m._start_pending is None and not m._kiosk_ui(t0 + 0.1)["starting"]
            monitor.Monitor._game_key(m)                     # g during that game ends it (no new request)
            assert m.calls == ["toggle_game", "toggle_game"] and not m.game.active(time.perf_counter())
            time.sleep(0.2)
            assert srv.sent("/api/device/results") == []     # local test game: not reported
            assert len(srv.sent("/api/device/start_request")) == 1
        finally:
            b.stop()


def test_start_offline_local_game_after_the_timeout():
    with _Tmp() as d:
        # no reply at all (client thread not running): the monitor's own 3 s timeout
        b = client(FakeServer(), os.path.join(d, "o.jsonl"))
        m = kiosk_monitor(b)
        t0 = time.perf_counter()
        monitor.Monitor._game_key(m, t0)
        for dt in (0.5, 1.5, 2.99):
            m._tick_backend(t0 + dt)
            assert m.calls == [] and m._kiosk_ui(t0 + dt)["starting"]
        m._tick_backend(t0 + monitor.START_REPLY_TIMEOUT_S)
        assert m.calls == ["toggle_game"] and m._start_pending is None and m.session is None
        b.start_replies.put(dict(BC.OFFLINE))                # a late reply after the fallback: ignored
        m._tick_backend(t0 + 4.0)
        assert m.calls == ["toggle_game"] and b.get_start_reply() is None
        # backend hangs: the client gives up after 2 s -> "offline" -> local game (real time, real thread)
        srv = FakeServer(start_reply="hang")
        b2 = client(srv, os.path.join(d, "o2.jsonl"))
        b2.start()
        try:
            m2 = kiosk_monitor(b2)
            t0 = time.perf_counter()
            monitor.Monitor._game_key(m2)
            assert wait_for(lambda: m2._tick_backend() or m2.calls, 4.0)
            took = time.perf_counter() - t0
            assert 1.9 <= took < 2.9, took                   # the client's 2 s, before the monitor's 3 s
            assert m2.calls == ["toggle_game"] and m2.game.active(time.perf_counter())
        finally:
            b2.stop()


def test_request_start_replies():
    with tempfile.TemporaryDirectory() as d:
        def reply(start_reply=None, fail=False):
            srv = FakeServer(fail=fail, start_reply=start_reply)
            b = client(srv, os.path.join(d, "o.jsonl"))
            assert b.get_start_reply() is None
            b.start()
            try:
                t0 = time.monotonic()
                b.request_start()                            # returns at once
                assert time.monotonic() - t0 < 0.1
                assert wait_for(lambda: not b.start_replies.empty(), 3.0)
                return b.get_start_reply()
            finally:
                b.stop()
        assert reply((200, {"queued": True, "session_id": "abc"})) == {"queued": True, "session_id": "abc"}
        assert reply((200, {"queued": False, "reason": "no player waiting"})) == \
            {"queued": False, "reason": "no player waiting"}
        assert reply((200, b"not json")) == {"queued": False, "reason": "not queued"}
        assert reply((404, {"error": "not found"})) == {"queued": False, "reason": "HTTP 404"}
        assert reply((409, {"queued": False, "reason": "busy"})) == {"queued": False, "reason": "busy"}
        assert reply("fail") == BC.OFFLINE
        assert reply(fail=True) == BC.OFFLINE                # whole backend down
        late = client(FakeServer(), os.path.join(d, "o.jsonl"))
        late.request_start()
        time.sleep(BC.START_REQUEST_TIMEOUT_S + 0.05)        # thread busy longer than 2 s: not sent, "offline"
        late.start()
        try:
            assert wait_for(lambda: not late.start_replies.empty())
            assert late.get_start_reply() == BC.OFFLINE and late.transport.sent("/api/device/start_request") == []
        finally:
            late.stop()


def test_g_during_a_game_still_ends_it():
    with _Tmp() as d:
        b = client(FakeServer(), os.path.join(d, "o.jsonl"))
        m = kiosk_monitor(b)
        starts, posted = [], []
        b.request_start = lambda: starts.append(1)
        b.post_result = posted.append
        b.ack = lambda *a, **k: None
        m.toggle_game()                                      # a running game
        monitor.Monitor._game_key(m)
        assert m.calls == ["toggle_game", "toggle_game"] and not m.game.active(time.perf_counter())
        m.calls.clear()
        m.game.arm()                                         # an armed game: g cancels it
        monitor.Monitor._game_key(m)
        assert m.calls == ["toggle_game"] and not m.game.armed
        m.calls.clear()
        t0 = time.perf_counter()                             # a kiosk game: g ends it, its result is posted
        b.commands.put(cmd("k-1"))
        m._tick_backend(t0)
        m._tick_backend(t0 + 6.0)
        assert m.calls == ["toggle_game"] and m.game.active(time.perf_counter())
        monitor.Monitor._game_key(m)
        assert m.calls == ["toggle_game", "toggle_game"] and m.game.end_reason == BY_BUTTON
        assert [p["session_id"] for p in posted] == ["k-1"] and starts == []


def test_start_button_click_is_the_same_as_g():
    saved = dashboard.RESET_BTN, dashboard.FOLLOW_BTN, dashboard.GAME_BTN, dashboard.DOWNLOAD_BTN
    try:
        dashboard.RESET_BTN = dashboard.FOLLOW_BTN = dashboard.DOWNLOAD_BTN = (0, 0, 0, 0)
        dashboard.GAME_BTN = (100, 100, 50, 30)
        with _Tmp() as d:
            b = client(FakeServer(), os.path.join(d, "o.jsonl"))
            m = kiosk_monitor(b)
            m.fullscreen, m.view, m._disp = False, "dashboard", (1.0, 0, 0)
            starts = []
            b.request_start = lambda: starts.append(1)
            click = lambda: monitor.Monitor._on_mouse(m, monitor.cv2.EVENT_LBUTTONDOWN, 120, 110, 0, None)
            click()
            click()                                          # pending: the second click does nothing
            assert starts == [1] and m.calls == [] and m._start_pending is not None
            m._tick_backend(m._start_pending + monitor.START_REPLY_TIMEOUT_S)   # no reply -> local game
            assert m.calls == ["toggle_game"]
            click()                                          # during the game: END GAME
            assert m.calls == ["toggle_game", "toggle_game"] and starts == [1]
            m2 = kiosk_monitor(None)                         # backend disabled: the normal START GAME
            m2.fullscreen, m2.view, m2._disp = False, "dashboard", (1.0, 0, 0)
            monitor.Monitor._on_mouse(m2, monitor.cv2.EVENT_LBUTTONDOWN, 120, 110, 0, None)
            assert m2.calls == ["toggle_game"] and m2.game.active(time.perf_counter())
    finally:
        dashboard.RESET_BTN, dashboard.FOLLOW_BTN, dashboard.GAME_BTN, dashboard.DOWNLOAD_BTN = saved


# ------------------------------------------------------------------ results popup (player_summary)
def cats(braking=23, accel=25, corner=19, time_=15):
    return [{"key": "braking", "name": "Braking", "kept": braking, "available": 35, "lost": 35 - braking,
             "detail": "1 hard"},
            {"key": "acceleration", "name": "Acceleration", "kept": accel, "available": 25, "lost": 0, "detail": ""},
            {"key": "cornering", "name": "Cornering", "kept": corner, "available": 25, "lost": 0, "detail": ""},
            {"key": "time", "name": "Time", "kept": time_, "available": 15, "lost": 0, "detail": ""}]


def summary_cmd(scores=(82, 91, 47), best=2, reason="all_attempts", mx=3, name="Aisha K."):
    return {"type": "player_summary", "player_name": name, "max_attempts": mx, "reason": reason,
            "best_attempt": best,
            "attempts": [{"attempt": i + 1, "score": sc, "available": 100, "clock": "0:12", "end_reason": "finish",
                          "categories": cats()} for i, sc in enumerate(scores)]}


def idle_kiosk(d):
    b = client(FakeServer(), os.path.join(d, "o.jsonl"))   # not started: commands are put in by hand
    b.ack = lambda *a, **k: None
    return b, kiosk_monitor(b)


def test_summary_after_all_attempts_shows_every_attempt_and_the_best():
    with _Tmp() as d:
        srv = FakeServer([summary_cmd()])
        b = client(srv, os.path.join(d, "o.jsonl"))
        b.start()                                            # arrives on the real long poll
        try:
            m = kiosk_monitor(b)
            assert wait_for(lambda: not b.commands.empty())
            t0 = time.perf_counter()
            m._tick_backend(t0)
            ui = m._kiosk_ui(t0 + 1)
            s = ui["summary"]
            assert s["player_name"] == "Aisha K." and s["max_attempts"] == 3 and s["best"] == 2
            assert [r["score"] for r in s["attempts"]] == [82, 91, 47]
            assert [c["name"] for c in s["attempts"][0]["categories"]] == ["Braking", "Acceleration", "Cornering",
                                                                           "Time"]
            assert s["attempts"][0]["categories"][0] == {"name": "Braking", "kept": 23, "available": 35,
                                                         "detail": "1 hard"}
            assert not ui["register_hint"] and m.calls == []
            assert srv.sent("/api/device/ack") == []         # no ack for a summary
        finally:
            b.stop()
        k = __import__("kinematics").Kinematics()
        with_popup = combined.render_combined(k, size=(1280, 720), now=0.1, summary=s)
        plain = combined.render_combined(k, size=(1280, 720), now=0.1)
        assert with_popup.shape == (720, 1280, 3) and with_popup.mean() != plain.mean()
        other = combined.draw_summary(np.full((540, 960, 3), 200, np.uint8), s)   # the other screens
        assert other.shape == (540, 960, 3) and other.mean() < 200
        assert combined.draw_summary(plain.copy(), None).mean() == plain.mean()


def test_summary_done_early_ties_no_scores_and_bad_rows():
    done = monitor.summary_from_command(summary_cmd((77,), best=None, reason="done"))
    assert [r["attempt"] for r in done["attempts"]] == [1] and done["best"] == 1 and done["reason"] == "done"
    assert [(n, r is not None) for n, r in combined.summary_columns(done)] == [(1, True), (2, False), (3, False)]
    tie = monitor.summary_from_command(summary_cmd((80, 90, 90), best=None))
    assert tie["best"] == 2                                  # tie -> earliest
    wrong = monitor.summary_from_command(summary_cmd((80, 90, 70), best=7))
    assert wrong["best"] == 2                                # backend best not a row -> highest score
    none = monitor.summary_from_command(summary_cmd((None, None), best=None))
    assert none["best"] is None
    bad = summary_cmd((60, 70))
    bad["attempts"] += ["x", {"attempt": "3", "score": 99}, {"attempt": True, "score": 99},
                        {"attempt": 3, "score": float("nan"), "categories": "oops"}]
    del bad["attempts"][0]["categories"]
    s = monitor.summary_from_command(bad)
    assert [r["attempt"] for r in s["attempts"]] == [1, 2, 3] and s["attempts"][2]["score"] is None
    assert s["attempts"][0]["categories"] == [] and s["attempts"][2]["categories"] == []
    assert monitor.summary_from_command({"type": "player_summary"})["attempts"] == []
    img = np.zeros((720, 1280, 3), np.uint8)
    for sm in (done, tie, none, s, monitor.summary_from_command({"type": "player_summary", "max_attempts": 9,
                                                                  "player_name": "Zoë Ünal"})):
        assert combined.draw_summary(img.copy(), sm).shape == img.shape   # no crash, ASCII only
    assert len(combined.summary_columns({"attempts": [], "max_attempts": 9})) == 6


def play(m, b, t, sid, name, att, mx, brakes=0):
    """One whole kiosk attempt: start_session -> 1 s countdown -> game (n HARD brakings) -> END. Returns t."""
    b.commands.put(cmd(sid, name, attempt=att, mx=mx, countdown=1))
    m._tick_backend(t)
    m._tick_backend(t + 1.0)                                 # countdown 0 -> the existing START GAME
    assert m.game.active(time.perf_counter())
    tt = 0.0
    for _ in range(brakes):
        tt = brake(m.events, tt, time.time())
    m.toggle_game()                                          # END GAME
    return t + 2.0


def test_tracker_opens_the_results_popup_after_the_last_attempt():
    with _Tmp() as d:
        b, m = idle_kiosk(d)
        posted = []
        b.post_result = posted.append
        t = time.perf_counter()
        t = play(m, b, t, "a1", "Aisha K.", 1, 3, brakes=1)
        t = play(m, b, t, "a2", "Aisha K.", 2, 3)
        assert m._summary is None                            # not before the last attempt
        t = play(m, b, t, "a3", "Aisha K.", 3, 3, brakes=2)
        s = m._kiosk_ui(t)["summary"]
        assert s is not None and s["player_name"] == "Aisha K." and s["max_attempts"] == 3
        assert [r["attempt"] for r in s["attempts"]] == [1, 2, 3]
        assert [r["score"] for r in s["attempts"]] == [p["score"]["total"] for p in posted]   # the posted scores
        assert s["attempts"][0]["categories"] == [
            {"name": c["name"], "kept": c["kept"], "available": c["available"], "detail": c["detail"]}
            for c in posted[0]["score"]["categories"]]
        assert [r["clock"] for r in s["attempts"]] == [p["clock"] for p in posted]
        assert s["attempts"][1]["score"] == 100 and s["best"] == 2   # no events -> best
        assert s["attempts"][0]["score"] > s["attempts"][2]["score"]
        assert m._attempts is None and m.calls == ["toggle_game"] * 6
        assert combined.draw_summary(np.zeros((720, 1280, 3), np.uint8), s).any()
        m._tick_backend(t + C.SUMMARY_SHOW_S)                # closes like the backend's popup
        assert m._summary is None


def test_tracker_results_reset_for_a_new_player_and_skip_local_games():
    with _Tmp() as d:
        b, m = idle_kiosk(d)
        b.post_result = lambda p: None
        t = time.perf_counter()
        t = play(m, b, t, "a1", "Aisha K.", 1, 3)
        t = play(m, b, t, "a2", "Aisha K.", 2, 3)
        m.toggle_game()                                      # a local test game in between: not counted
        m.toggle_game()
        t = play(m, b, t, "o1", "Omar B.", 1, 2, brakes=1)   # a new player: Aisha's list is dropped
        assert m._summary is None and [r["attempt"] for r in m._attempts["rows"]] == [1]
        t = play(m, b, t, "o2", "Omar B.", 2, 2)
        s = m._summary[0]
        assert s["player_name"] == "Omar B." and [r["attempt"] for r in s["attempts"]] == [1, 2] and s["best"] == 2
        b.commands.put(cmd("x1", "Lee", attempt=1, mx=1, countdown=1))   # the next start_session closes it
        m._tick_backend(t)
        assert m._summary is None
        m._cancel_countdown()
        t = play(m, b, t + 1, "z1", "Zed", 1, 3)
        t = play(m, b, t, "z1b", "Zed", 1, 3)                # attempt 1 again: a new list
        assert [r["attempt"] for r in m._attempts["rows"]] == [1]


def test_results_popup_best_on_top_and_close_button():
    s = monitor.summary_from_command(summary_cmd((40, 50, 80), best=None))
    assert s["best"] == 3                                    # 40, 50, 80 -> best 80 (attempt 3)
    combined.SUMMARY_CLOSE_BTN = (0, 0, 0, 0)
    combined.draw_summary(np.zeros((1080, 1920, 3), np.uint8), s)
    bx, by, bw, bh = combined.SUMMARY_CLOSE_BTN
    assert bw > 100 and bh > 30 and by > 800 and abs(bx + bw / 2 - 960) < 3   # bottom centre
    saved = dashboard.GAME_BTN
    try:
        dashboard.GAME_BTN = (0, 0, 1920, 1080)              # START "under" the popup everywhere
        with _Tmp() as d:
            b, m = idle_kiosk(d)
            m.fullscreen, m.view, m._disp = False, "dashboard", (1.0, 0, 0)
            starts = []
            b.request_start = lambda: starts.append(1)
            m._summary = (s, time.perf_counter() + 60)
            click = lambda x, y: monitor.Monitor._on_mouse(m, monitor.cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
            click(100, 100)                                  # outside CLOSE: nothing (START below is ignored)
            assert m._summary is not None and starts == [] and m.calls == []
            click(bx + bw // 2, by + bh // 2)                # CLOSE
            assert m._summary is None and starts == [] and m.calls == []
            click(100, 100)                                  # popup gone: START works again
            assert starts == [1]
    finally:
        dashboard.GAME_BTN = saved
        combined.SUMMARY_CLOSE_BTN = (0, 0, 0, 0)


def test_summary_is_ignored_during_a_game_or_countdown():
    with _Tmp() as d:
        b, m = idle_kiosk(d)
        t0 = time.perf_counter()
        b.commands.put(cmd())
        m._tick_backend(t0)                                  # countdown running
        b.commands.put(summary_cmd())
        m._tick_backend(t0 + 1)
        assert m._summary is None and m._kiosk_ui(t0 + 1)["summary"] is None
        m._tick_backend(t0 + 6.0)                            # the game runs
        assert m.game.active(time.perf_counter())
        b.commands.put(summary_cmd())
        m._tick_backend(t0 + 7)
        assert m._summary is None and m.calls == ["toggle_game"]


def test_summary_closes_on_timeout_start_session_and_g():
    with _Tmp() as d:
        b, m = idle_kiosk(d)
        t0 = time.perf_counter()
        b.commands.put(summary_cmd())
        m._tick_backend(t0)
        assert m._kiosk_ui(t0 + C.SUMMARY_SHOW_S - 0.1)["summary"] is not None
        m._tick_backend(t0 + C.SUMMARY_SHOW_S)               # timed out
        assert m._summary is None and m._kiosk_ui(t0 + C.SUMMARY_SHOW_S)["summary"] is None
        b.commands.put(summary_cmd())
        m._tick_backend(t0 + 30)
        b.commands.put(cmd("next"))                          # the next player's start_session closes it
        m._tick_backend(t0 + 31)
        assert m._summary is None and m.session["session_id"] == "next"
        m._cancel_countdown()
        starts = []
        b.request_start = lambda: starts.append(1)
        b.commands.put(summary_cmd())
        m._tick_backend(t0 + 40)
        assert m._summary is not None
        monitor.Monitor._game_key(m, t0 + 41)                # g / START closes it and still asks for the next
        assert m._summary is None and starts == [1] and m._start_pending == t0 + 41 and m.calls == []


# ------------------------------------------------------------------ backend client
def test_outbox_resend_after_restart_and_duplicate_clears_it():
    with tempfile.TemporaryDirectory() as d:
        box = os.path.join(d, "logs", "outbox.jsonl")
        down = FakeServer(fail=True)
        b1 = client(down, box)
        b1.start()
        b1.post_result({"device_id": "track-1", "session_id": "s-9", "score": {"total": 82}})
        with open(box, encoding="utf-8") as f:   # on disk before anything is sent
            assert [json.loads(x)["session_id"] for x in f] == ["s-9"]
        time.sleep(0.3)
        assert b1.pending_results == 1 and b1.connected is False
        b1.stop()                                # "crash" / restart
        assert not os.path.exists(box + ".tmp")
        up = FakeServer(result_reply=(200, {"duplicate": True}))   # the backend already had it
        b2 = client(up, box)
        assert b2.pending_results == 1           # reloaded from the file
        b2.start()
        try:
            assert wait_for(lambda: b2.pending_results == 0)
            assert [p["session_id"] for p in up.sent("/api/device/results")] == ["s-9"]
            with open(box, encoding="utf-8") as f:
                assert f.read() == ""
            assert b2.connected is True
        finally:
            b2.stop()


def test_result_retried_until_2xx_with_backoff():
    with tempfile.TemporaryDirectory() as d:
        srv = FakeServer(result_reply=(503, {"error": "db down"}))
        b = client(srv, os.path.join(d, "o.jsonl"))
        b.start()
        try:
            b.post_result({"session_id": "s-1"})
            assert wait_for(lambda: len(srv.sent("/api/device/results")) >= 2, 3.0)   # 1st try, then after 1 s
            time.sleep(0.5)
            assert len(srv.sent("/api/device/results")) == 2   # next retry only after 2 s (backoff)
            assert b.pending_results == 1
            srv.result_reply = (200, {"ok": True})
            assert wait_for(lambda: b.pending_results == 0, 4.0)
        finally:
            b.stop()


def test_only_the_newest_status_is_sent_and_methods_never_raise():
    with tempfile.TemporaryDirectory() as d:
        srv = FakeServer()
        b = client(srv, os.path.join(d, "o.jsonl"))
        for i in range(5):                       # queued before the thread runs: only the last survives
            b.send_status({"n": i})
        b.start()
        try:
            assert wait_for(lambda: srv.sent("/api/device/status"))
            time.sleep(0.1)
            assert srv.sent("/api/device/status") == [{"n": 4}]
        finally:
            b.stop()
        bad = BC.BackendClient("http://x", "track-1", None, os.path.join(d, "missing", "\0bad"), FakeServer(fail=True),
                               log=lambda *a: None)
        bad.post_result({"session_id": "x"})     # unwritable outbox: logged, not raised
        bad.ack("x", False)
        bad.send_status({})
        assert bad.get_command() is None


def test_backend_disabled_makes_no_request():
    with _Tmp():
        C.BACKEND_ENABLED = False
        srv = FakeServer()
        threads = threading.active_count()
        m = kiosk_monitor(None)
        assert monitor.Monitor._start_backend(m, transport=srv) is None
        m.backend = None
        for i in range(30):
            m._tick_backend(time.perf_counter() + i)
        m.toggle_game()
        m.toggle_game()                          # a whole local game: nothing to send, no thread
        monitor.Monitor._game_key(m)             # g / space: the normal START / END, no start_request
        monitor.Monitor._game_key(m)
        assert m.calls == ["toggle_game"] * 4 and m._start_pending is None
        assert srv.gets == 0 and srv.posts == [] and threading.active_count() == threads
        assert m._kiosk_ui(time.perf_counter()) == {}


# ------------------------------------------------------------------ payloads + UI
def test_payload_json_and_iso_times():
    g, det = GameTimer(30.0), EventDetector(thresholds=TH)
    g.start(100.0)
    g.sensor = True
    det.start_game()
    brake(det, 0.0, 1_700_000_000.0)
    g.end(140.0)                                 # 10 s overtime
    r = result_payload("track-1", "s", g, det, float("nan"), 150.0, wall_now=1_800_000_000.0)
    json.dumps(r, allow_nan=False)
    assert r["distance_cm"] is None and r["overtime_s"] == 10.0 and r["clock"] == "-0:10"
    assert r["score"]["categories"][3]["kept"] == C.SCORE_POINTS["time"] - 2
    assert ISO.match(r["started_at"]) and r["started_at"] < r["ended_at"]
    st = status_payload("track-1", None, GameTimer(), det, 5.0)
    assert st["state"] == "IDLE" and st["live_score"] is None and st["countdown_left"] is None
    assert st["events"] == {"BRAKE": 1, "ACCEL": 0, "CORNER": 0}


def test_countdown_ui_and_old_calls_still_work():
    from kinematics import Kinematics
    k = Kinematics()
    combined.render_combined(k, size=(1280, 720))                         # the old call, no kiosk args
    img = combined.render_combined(k, size=(1280, 720), countdown=5.2, driver="Zoë Ünal", attempt=(2, 3),
                                   server=False)
    assert img.shape == (720, 1280, 3)
    idle = combined.render_combined(k, size=(1280, 720), server=True, register_hint=True)
    assert idle.mean() > img.mean()                                       # countdown dims the screen
    head = lambda im: im[:60].astype(int)
    starting = combined.render_combined(k, size=(1280, 720), now=0.1, server=True, starting=True)
    plain = combined.render_combined(k, size=(1280, 720), now=0.1, server=True)
    assert np.abs(head(starting) - head(plain)).sum() > 0                 # "Starting next attempt..." chip
    other = combined.draw_countdown(np.full((600, 600, 3), 200, np.uint8), None, True, "x", None)   # GO!
    assert other.shape == (600, 600, 3)
    assert combined.display_name("Zoë Ünal") == "Zoe Unal" and combined.display_name(None) == ""
    with tempfile.TemporaryDirectory() as d:
        combined.write_preview(os.path.join(d, "c.png"))
        assert os.path.isfile(os.path.join(d, "c_countdown.png"))


def test_end_session_command_ends_only_the_running_kiosk_game():
    from game import GameTimer
    ended = []
    g = GameTimer()
    m = types.SimpleNamespace(backend=None, game=g, session=None,
                              _end_game=lambda now, why: (g.end(now, why), ended.append((now, why))))
    monitor.Monitor._on_command(m, {"type": "end_session", "session_id": "s-1"}, 5.0)   # no game: ignored
    assert ended == []
    g.start(0.0)
    m.session = dict(session_id="s-1", player_name="Aisha K.", attempt=1, max_attempts=3)
    monitor.Monitor._on_command(m, {"type": "end_session", "session_id": "other"}, 34.0)  # not this game
    assert ended == [] and g.active(34.0)
    monitor.Monitor._on_command(m, {"type": "end_session", "session_id": "s-1", "reason": "play_again"}, 34.0)
    assert ended == [(34.0, BY_BUTTON)] and g.clock(99.0) == "-0:04"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")
