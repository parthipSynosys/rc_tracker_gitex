"""Main loop: python monitor.py

Keys: g / space = START GAME / END GAME (data view game timer, GAME_TIME_S; the game also ends when the car reaches
FINISH, see fusion/finish.py) | r = reset stats
| d = save this game's events + score as CSV (EVENT_EXPORT_DIR, default Downloads)
| f = full screen <-> windows | v = switch view in full screen (camera -> dashboard -> map -> data)
| m = map view in full screen | l = FOLLOW LINE on / off (also the switch in the header) | q / Esc = quit.
Kiosk (config BACKEND_ENABLED, net/): the backend's start_session shows a COUNTDOWN_S countdown, then presses the
normal START GAME (toggle_game); the game's result is posted when it ends. g / space during the countdown cancels it.
g / space / START with nobody playing asks the backend to start the waiting player's next attempt (it then arrives as a
start_session); if the backend queues no one (or does not answer in START_REPLY_TIMEOUT_S) a local test game starts.
Results popup (every attempt's score details and the best): opened by the tracker itself when a player's last attempt
(attempt == max_attempts) ends, or by the backend's player_summary (e.g. Done pressed early). It shows for
SUMMARY_SHOW_S, until the next start_session, or until g / space / START (which then goes on).
FOLLOW LINE (combined screen): demo while no customer drives - the car follows the line on its own, the screen shows
the map, a vehicle card and three checkpoints (ui/follow.py); each one reached pops a bubble + toast. No game then.
Windows mode: config COMBINED_VIEW = one window with map + dashboard (ui/combined.py; also the full-screen
"dashboard" view) and the Camera window beside it; else (SEPARATE_DATA_WINDOW) Map, Data and Camera each get their own window.
The RESET STATS button on the dashboard, and START / END GAME and DOWNLOAD CSV on the data view, can also be clicked.

Motion sensor (ESP32 + MPU-6050, see README): position and speed come from the camera;
accelerating / braking / turning come from the sensor only (config MOTION_SOURCE).
"""
import csv
import math
import os
import sys
import time
from collections import deque
from datetime import datetime

# modules live in subfolders; make them importable when running `python monitor.py`
_ROOT = os.path.dirname(os.path.abspath(__file__))
for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor", "net"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))

import cv2
import numpy as np

import backend_client
import combined
import config as C
import dashboard
import follow
import score
from events import EventDetector, camera_turn, event_label, export_csv, export_dir, is_moving, is_stationary
from finish import FINISHED, LEFT_START, FinishWatcher
from followline import FollowLine
from game import BY_BUTTON, BY_FINISH, BY_TIME, GameTimer
from imu_reader import ImuReader, stamp
from imu_state import ImuState
from kinematics import Kinematics, IMU, STRAIGHT, marker_facing
from payload import result_payload, status_payload
from track import Track, draw_track, game_points
from tracker import MarkerTracker, draw_detection

CSV_HEADER = ["time_s", "x_px", "y_px", "x_cm", "y_cm", "speed_cms", "accel_cms2",
              "state", "on_track", "deviation_cm", "progress_pct", "turn", "yaw_dps", "source"]
IMU_CSV_HEADER = ["time_s", "device_time_s", "ax_ms2", "ay_ms2", "az_ms2", "gx_dps", "gy_dps", "gz_dps",
                  "forward_cms2_smoothed", "yaw_dps_smoothed", "motion", "turn",
                  "moving", "turn_angle_deg", "speed_est_cms", "distance_est_cm"]
CAM_WIN, DASH_WIN, MAP_WIN, FULL_WIN, DATA_WIN = "Camera", "Dashboard", "Map", "Tracker", "Data"
COMBO_WIN = "Driver Behaviour Test"   # COMBINED_VIEW: map + dashboard in one window
VIEWS = ("camera", "dashboard", "map", "data")
START_REPLY_TIMEOUT_S = 3.0    # kiosk START: no reply from the backend by then -> local test game
START_SESSION_WAIT_S = 10.0    # kiosk START queued: stop waiting for its start_session after this (no local game)


def summary_from_command(cmd):
    """player_summary command -> dict for the results popup (UI only: the scores are shown exactly as sent).
    Rows without an int attempt are skipped; best = the backend's best_attempt if it is one of the rows, else the
    highest score (ties -> earliest attempt; no scores -> None)."""
    def num(v):
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None

    def whole(v):
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    rows = {}
    attempts = cmd.get("attempts")
    for a in attempts if isinstance(attempts, list) else []:
        n = whole(a.get("attempt")) if isinstance(a, dict) else None
        if n is None or n in rows:
            continue
        cats = a.get("categories")
        rows[n] = dict(attempt=n, score=num(a.get("score")), available=num(a.get("available")),
                       clock=str(a.get("clock") or ""), end_reason=str(a.get("end_reason") or ""),
                       categories=[dict(name=str(c.get("name") or c.get("key") or ""), kept=num(c.get("kept")),
                                        available=num(c.get("available")), detail=str(c.get("detail") or ""))
                                   for c in (cats if isinstance(cats, list) else []) if isinstance(c, dict)])
    best = whole(cmd.get("best_attempt"))
    if best not in rows:
        scored = [r for r in rows.values() if r["score"] is not None]
        best = max(scored, key=lambda r: (r["score"], -r["attempt"]))["attempt"] if scored else None
    mx = whole(cmd.get("max_attempts"))
    return dict(player_name=str(cmd.get("player_name") or "").strip(), max_attempts=mx if mx and mx > 0 else None,
                reason=str(cmd.get("reason") or ""), attempts=[rows[k] for k in sorted(rows)], best=best)


class Monitor:
    def __init__(self):
        self.tracker = MarkerTracker()
        self.kin = Kinematics()
        self.track = Track.load()
        if self.track is None:
            print(f"No {C.TRACK_FILE} found - run `python track_editor.py` to draw a route. "
                  "Continuing without track features.")
        self.trail = deque(maxlen=C.TRAIL_MAX)
        self.show_map = False
        self.frame_size = (C.FRAME_WIDTH, C.FRAME_HEIGHT)
        self._csv_file = self._csv = None
        self._rows = 0
        self._last_state = None
        self._last_print = 0.0
        self._disp = (1.0, 0, 0)       # (scale, x offset, y offset) of the dashboard on screen
        self._flash_until = 0.0        # reset button highlight
        self._dl_flash_until = 0.0     # DOWNLOAD CSV button highlight
        self._toast = None             # (text, ok, perf_counter() until) - DOWNLOAD CSV result in the data view
        self.fullscreen = C.FULLSCREEN
        self.view = C.START_VIEW if C.START_VIEW in VIEWS else "camera"
        self.imu_reader = ImuReader() if C.IMU_ENABLED else None
        self.imu = ImuState()
        self._offset_warned = False
        self._pause_reason = None
        self._imu_flushed = None       # t_pc of the last sensor-log flush
        self.events = EventDetector(os.path.join(C.IMU_LOG_DIR, f"events_{datetime.now():%Y%m%d_%H%M%S}.csv"))
        self.events.counting = False   # events count only during a game (START GAME)
        self.game = GameTimer()
        self.finish = FinishWatcher()  # START left / FINISH reached (camera position)
        self._popup = None             # (FINISH! card dict, perf_counter() until) on the map
        self.follow = False            # FOLLOW LINE mode (header switch / key l)
        self.followline = FollowLine(self.track)
        self._fl_event = None          # (Checkpoint, perf_counter() when reached): bubble + toast
        self._imu_connected = False
        self._imu_csv_file = self._imu_csv = None
        self._last_turn = STRAIGHT
        self._t_start = 0.0            # perf_counter() at start, for the sensor log times
        # kiosk / backend (config BACKEND_ENABLED): UI + reporting only, the game itself is unchanged
        self.backend = None            # net/backend_client.BackendClient while run() runs (None = disabled)
        self.session = None            # start_session command being played (accepted, result not sent yet)
        self.countdown_until = None    # perf_counter() when the countdown reaches 0 and START GAME is pressed
        self._go_until = 0.0           # "GO!" shown until then
        self._status_due = 0.0         # next status heartbeat
        self._last_player = None       # name on the FINISH! card of the last kiosk game
        self._start_pending = None     # perf_counter() of a START sent to the backend (None = none waiting)
        self._start_queued = False     # the backend queued that START: wait for its start_session
        self._summary = None           # (player_summary dict, perf_counter() until): results popup
        self._attempts = None          # {"player": name, "rows": [...]}: this kiosk player's results so far
        self._camera_ok = False        # the latest camera read returned a frame

    # ------------------------------------------------------------ window helpers
    def reset(self):
        self.kin.reset()
        self.imu.reset_estimates()
        self.events.reset()
        self.trail.clear()
        self._flash_until = time.perf_counter() + 0.3
        print("Stats reset.")

    def toggle_game(self):
        """START GAME / END GAME (button / key g). START clears the counts, table and score and opens a CSV for
        this game (GAME_AUTO_START: arms it, the timer starts when the car leaves START); END finishes the events
        in progress (counted) and freezes the time and score. While only armed, END cancels."""
        now = time.perf_counter()
        g = self.game
        if g.active(now):
            self._end_game(now, BY_BUTTON)
        elif g.armed:
            g.cancel()
            print(f"[{stamp()}] Game cancelled before the start.")
        else:
            start, finish, radius = game_points(self.track)
            self.finish.arm(start, finish, radius, bool(self.track is not None and self.track.closed))
            self._popup = None
            if C.GAME_AUTO_START and start is not None:
                g.arm()
                g.sensor = self._imu_connected
                print(f"[{stamp()}] GAME #{g.number} armed - the timer starts when the car leaves START")
            else:
                self._begin_game(now)

    def toggle_follow(self):
        """FOLLOW LINE on / off (header switch / key l). Turning it on ends a running game (cancels an armed one)
        and starts the checkpoints from the first one."""
        now = time.perf_counter()
        self.follow = not self.follow
        self._fl_event = None
        if self.follow:
            g = self.game
            if g.active(now):
                self._end_game(now, BY_BUTTON)
            elif g.armed:
                g.cancel()
            self._popup = None
            self.followline.reset()
        print(f"[{stamp()}] FOLLOW LINE " + ("on - the car drives the line, checkpoints armed" if self.follow
                                             else "off - back to the driver test"))

    def _check_follow(self):
        """Per camera frame in FOLLOW LINE mode: vehicle status + checkpoint reached -> bubble + toast."""
        k = self.kin
        self.followline.observe(k.pos_px is not None, k.speed > C.STOP_SPEED + C.STOP_HYST)
        cp = self.followline.update(k.pos_px, k.scale)
        if cp is not None:
            self._fl_event = (cp, time.perf_counter())
            print(f"[{stamp()}] CHECKPOINT {cp.index + 1}/{len(self.followline.points)}: {cp.message}")

    def _begin_game(self, now):
        """The timer starts: count events from now on."""
        g = self.game
        g.start(now)
        g.sensor = g.sensor or self._imu_connected
        self.events.start_game(os.path.join(C.IMU_LOG_DIR,
                                            f"events_{datetime.now():%Y%m%d_%H%M%S}_game{g.number}.csv"))
        print(f"[{stamp()}] GAME #{g.number} started - {C.GAME_TIME_S:g} s")

    def _end_game(self, now, reason):
        """END GAME (button), FINISH reached or time up: freeze time and score, count the events in progress."""
        g = self.game
        g.end(now, reason)
        for e in self.events.end_game():
            print(f"EVENT {e.start}  {event_label(e)} {e.level}  peak {e.peak:.0f} cm/s2  {e.duration:.1f} s")
        sc = score.for_game(g, self.events, now)
        total = "--" if sc.total is None else sc.total
        if reason == BY_FINISH:
            print(f"[{stamp()}] GAME #{g.number} finished at FINISH  time {g.clock(now)}  score {total}")
            self._popup = (dict(time=g.clock(now), over=g.remaining(now) < 0, score=total, available=sc.available),
                           now + C.FINISH_POPUP_S)
        else:
            parts = ", ".join(f"{c.name.lower()} {'--' if c.kept is None else c.kept}/{c.available}"
                              for c in sc.categories)
            how = "time up" if reason == BY_TIME else "button"
            print(f"[{stamp()}] GAME #{g.number} ended ({how}) at {g.clock(now)} ({g.elapsed(now):.1f} s) - "
                  f"score {total}/{sc.available} ({parts})")
        Monitor._report_result(self, now)   # kiosk: post this result (via the class so test doubles work too)

    # ------------------------------------------------------------ kiosk / backend (UI + reporting only)
    def _report_result(self, now):
        """End of a game: a kiosk game (session) posts its result exactly as computed above, then the session is
        over. Local games (key g, no session) are not reported."""
        s = getattr(self, "session", None)
        self._last_player = s.get("player_name") if s else None
        if not s:
            return
        self.session = None
        b = getattr(self, "backend", None)
        if b is not None:
            p = result_payload(C.DEVICE_ID, s["session_id"], self.game, self.events, self.finish.distance, now)
            b.post_result(p)
            Monitor._record_attempt(self, s, p, now)

    def _record_attempt(self, s, p, now):
        """Results popup on the tracker (UI only): keep this player's attempts (the result just posted, unchanged)
        and open the popup when their last attempt (attempt == max_attempts) has ended. A new player, or an attempt
        number that is not higher than the last one, starts a new list."""
        try:
            name, att, mx = s.get("player_name") or "", s.get("attempt"), s.get("max_attempts")
            rec = getattr(self, "_attempts", None)
            if (rec is None or rec["player"] != name or not isinstance(att, int)
                    or any(isinstance(r["attempt"], int) and r["attempt"] >= att for r in rec["rows"])):
                rec = self._attempts = dict(player=name, rows=[])
            sc = p.get("score") or {}
            rec["rows"].append(dict(attempt=att, score=sc.get("total"), available=sc.get("available"),
                                    clock=p.get("clock"), end_reason=p.get("end_reason"),
                                    categories=sc.get("categories") or []))
            if isinstance(att, int) and isinstance(mx, int) and att >= mx:
                sm = summary_from_command(dict(type="player_summary", player_name=name, max_attempts=mx,
                                               reason="all_attempts", attempts=rec["rows"]))
                self._summary, self._attempts = (sm, now + C.SUMMARY_SHOW_S), None
                Monitor._print_summary(sm)
        except Exception as e:   # the popup is only UI: never break the game loop
            print(f"[{stamp()}] KIOSK results popup skipped ({type(e).__name__}: {e}).")

    def _start_backend(self, transport=None):
        """BACKEND_ENABLED: start the client threads; else None (no thread, no network)."""
        if not C.BACKEND_ENABLED:
            return None
        if not os.environ.get(C.DEVICE_KEY_ENV, "").strip():
            print(f"WARNING: {C.DEVICE_KEY_ENV} is not set - backend disabled (set the environment variable to the "
                  "device key from the kiosk backend, then restart).")
            return None
        b = backend_client.from_config(C, transport)
        b.start()
        print(f"Kiosk backend: {C.BACKEND_URL} as {C.DEVICE_ID}.")
        return b

    def _tick_backend(self, now=None):
        """Once per loop (main thread): handle commands, run the countdown, send the status heartbeat."""
        b = self.backend
        if b is None:
            return
        now = time.perf_counter() if now is None else now
        while True:
            cmd = b.get_command()
            if cmd is None:
                break
            self._on_command(cmd, now)
        if getattr(self, "_summary", None) is not None and now >= self._summary[1]:
            self._summary = None         # results popup timed out
        self._tick_start_request(now)
        g = self.game
        if self.countdown_until is not None:
            if self.follow:
                self._cancel_countdown("FOLLOW LINE switched on")
            elif now >= self.countdown_until:
                self.countdown_until = None
                self._go_until = now + C.GO_SHOW_S
                self.toggle_game()       # the existing START GAME: the only way a kiosk game starts
        elif self.session is not None and not (g.armed or g.active(now)):
            # armed game cancelled before the car left START: no game was played, nothing to report
            print(f"[{stamp()}] KIOSK session {self.session['session_id'][:8]} cancelled before the start.")
            self.session = None
        if now >= self._status_due:
            busy = self.countdown_until is not None or g.armed or g.active(now)
            self._status_due = now + (C.STATUS_ACTIVE_S if busy else C.STATUS_IDLE_S)
            left = None if self.countdown_until is None else max(1, math.ceil(self.countdown_until - now))
            b.send_status(status_payload(C.DEVICE_ID, self.session["session_id"] if self.session else None, g,
                                         self.events, now, left, self._imu_connected, self._camera_ok))

    def _on_command(self, cmd, now):
        b = self.backend
        if isinstance(cmd, dict) and cmd.get("type") == "player_summary":
            self._on_summary(cmd, now)
            return
        if isinstance(cmd, dict) and cmd.get("type") == "end_session":
            Monitor._on_end_session(self, cmd, now)
            return
        if not isinstance(cmd, dict) or cmd.get("type") != "start_session":
            print(f"[{stamp()}] KIOSK: ignored unknown command {cmd.get('type') if isinstance(cmd, dict) else cmd!r}")
            return
        sid = cmd.get("session_id")
        if not isinstance(sid, str) or not sid:
            print(f"[{stamp()}] KIOSK: ignored start_session without a session_id")
            return
        if self.session is not None and self.session["session_id"] == sid:
            b.ack(sid, True)             # the same command again (our first ack was lost): still accepted
            return
        g = self.game
        if g.active(now) or g.armed or self.countdown_until is not None or self.session is not None:
            b.ack(sid, False, "busy")
            print(f"[{stamp()}] KIOSK session {sid[:8]} refused - busy")
            return
        if self.follow:
            self.toggle_follow()         # back to the driver test
        cd = cmd.get("countdown_s")
        cd = float(cd) if isinstance(cd, (int, float)) and 0 < cd <= 60 else float(C.COUNTDOWN_S)
        name = str(cmd.get("player_name") or "").strip()
        att, mx = cmd.get("attempt"), cmd.get("max_attempts")
        self.session = dict(session_id=sid, player_name=name, attempt=att if isinstance(att, int) else None,
                            max_attempts=mx if isinstance(mx, int) else None)
        self.countdown_until = now + cd
        self._summary = None             # the next attempt starts: close the results popup
        self._status_due = now           # tell the backend about the countdown at once
        b.ack(sid, True)
        print(f"[{stamp()}] KIOSK session {sid[:8]}: {name or 'driver'} attempt {att}/{mx} - countdown {cd:g} s")

    def _on_end_session(self, cmd, now):
        """Kiosk "Play again" in overtime: end this session's game now, exactly like END GAME (the result is
        posted as usual). Ignored for any other session or when no game is running."""
        s, g = self.session, self.game
        sid = cmd.get("session_id")
        if s is None or s["session_id"] != sid or not g.active(now):
            print(f"[{stamp()}] KIOSK: end_session for {str(sid)[:8]} ignored - not the running game")
            return
        print(f"[{stamp()}] KIOSK session {sid[:8]}: Play again pressed on the kiosk - ending the game")
        self._end_game(now, BY_BUTTON)

    def _on_summary(self, cmd, now):
        """player_summary: show the results popup (UI only, no ack). Ignored while a game or countdown runs."""
        g = self.game
        name = str(cmd.get("player_name") or "").strip() or "driver"
        if g.active(now) or g.armed or self.countdown_until is not None:
            print(f"[{stamp()}] KIOSK summary ignored - busy ({name}).")
            return
        s = summary_from_command(cmd)
        self._summary = (s, now + C.SUMMARY_SHOW_S)
        Monitor._print_summary(s)

    @staticmethod
    def _print_summary(s):
        n = len(s["attempts"])
        best = next((r for r in s["attempts"] if r["attempt"] == s["best"]), None)
        if best is None:
            tail = "no best score"
        else:
            sc = "--" if best["score"] is None else f"{best['score']:g}"
            tail = f"best #{best['attempt']} ({sc}" + (f"/{best['available']:g})" if best["available"] else ")")
        print(f"[{stamp()}] KIOSK summary: {s['player_name'] or 'driver'} - {n} attempt{'s' if n != 1 else ''}, "
              f"{tail}")

    def _tick_start_request(self, now):
        """Kiosk START sent to the backend: queued -> wait for the start_session (normal countdown -> toggle_game);
        not queued / offline / no reply in START_REPLY_TIMEOUT_S -> the existing toggle_game (local, not reported)."""
        reply = self.backend.get_start_reply()
        pending = getattr(self, "_start_pending", None)
        if pending is None:
            if reply is not None:
                print(f"[{stamp()}] START: late backend reply ignored ({self._start_reason(reply)}).")
            return
        if self.session is not None:     # the start_session arrived: its countdown takes over
            self._start_pending, self._start_queued = None, False
            return
        if reply is not None and not self._start_queued:
            if reply.get("queued") is True:
                self._start_queued = True
                sid = str(reply.get("session_id") or "?")[:8]
                print(f"[{stamp()}] START: the backend queued session {sid} - waiting for its start_session.")
                return
            self._start_local(f"backend: {self._start_reason(reply)}")
        elif self._start_queued:
            if now - pending >= START_SESSION_WAIT_S:
                self._start_pending, self._start_queued = None, False
                print(f"[{stamp()}] START: the queued session did not arrive within {START_SESSION_WAIT_S:g} s - "
                      "press START again.")
        elif now - pending >= START_REPLY_TIMEOUT_S:
            self._start_local(f"no reply from the backend within {START_REPLY_TIMEOUT_S:g} s")

    @staticmethod
    def _start_reason(reply):
        if not isinstance(reply, dict):
            return repr(reply)
        return "queued" if reply.get("queued") is True else str(reply.get("reason") or "not queued")

    def _start_local(self, why):
        """Kiosk START not taken by the backend: the existing START GAME, a local test game (not reported)."""
        self._start_pending, self._start_queued = None, False
        if self.follow:                  # FOLLOW LINE switched on meanwhile: no game there
            print(f"[{stamp()}] START: {why} - no game (FOLLOW LINE is on).")
            return
        print(f"[{stamp()}] START: {why} - local test game (not reported).")
        self.toggle_game()

    def _cancel_countdown(self, why="g pressed"):
        """Countdown stopped before START GAME (UI only): no game, so no result; the session is dropped."""
        sid = self.session["session_id"][:8] if self.session else "?"
        self.countdown_until, self.session, self._go_until = None, None, 0.0
        print(f"[{stamp()}] KIOSK session {sid} countdown cancelled ({why}).")

    def _game_key(self, now=None, why="g pressed"):
        """Key g / space / START button. A game running / armed: the normal END / cancel (toggle_game). A kiosk
        countdown: cancel it. Backend on and nobody playing: ask the backend for the waiting player (a second press
        while that is pending does nothing). Else the normal START GAME."""
        now = time.perf_counter() if now is None else now
        if getattr(self, "_summary", None) is not None:
            self._summary = None         # close the results popup, then the press goes on as usual
            print(f"[{stamp()}] KIOSK results popup closed.")
        g = getattr(self, "game", None)  # getattr: test doubles may have only toggle_game
        if g is not None and (g.active(now) or g.armed):
            self.toggle_game()
        elif getattr(self, "countdown_until", None) is not None:
            self._cancel_countdown(why)
        elif getattr(self, "_start_pending", None) is not None:
            return
        elif getattr(self, "backend", None) is not None and getattr(self, "session", None) is None:
            self.backend.request_start()
            self._start_pending, self._start_queued = now, False
            print(f"[{stamp()}] START -> asking the kiosk backend for the waiting player")
        else:
            self.toggle_game()

    def _kiosk_ui(self, now):
        """Keyword args for combined.render_combined / draw_countdown (empty when the backend is disabled)."""
        b = getattr(self, "backend", None)
        if b is None:
            return {}
        s, g = self.session, self.game
        cd = None if self.countdown_until is None else max(0.0, self.countdown_until - now)
        starting = getattr(self, "_start_pending", None) is not None
        sm = getattr(self, "_summary", None)
        summary = sm[0] if sm is not None and now < sm[1] else None
        return dict(countdown=cd, go=cd is None and now < self._go_until,
                    driver=s["player_name"] or "DRIVER" if s else None,
                    attempt=(s["attempt"], s["max_attempts"]) if s else None,
                    server=bool(b.connected),
                    register_hint=s is None and cd is None and not starting and summary is None
                    and not (g.armed or g.active(now)),
                    starting=starting, summary=summary)

    def _check_finish(self, info, now=None):
        """Per camera frame while armed / running: leaving START (auto start) and reaching FINISH (marker seen)."""
        now = time.perf_counter() if now is None else now
        g = self.game
        if not (g.armed or g.active(now)):
            return
        k = self.kin
        r = self.finish.update(k.pos_px, k.scale, k.distance, info["progress_pct"] if info is not None else None)
        if r == LEFT_START and g.armed:
            self._begin_game(now)
        elif r == FINISHED and g.active(now):
            self._end_game(now, BY_FINISH)

    def _check_time_limit(self, now=None):
        """Every loop: the overtime reached GAME_MAX_OVERTIME_S (-0:30) -> the game ends by itself, like END GAME.
        The end time is the limit itself, so the result always says exactly -0:30 however late the loop runs."""
        now = time.perf_counter() if now is None else now
        g = self.game
        limit = C.GAME_MAX_OVERTIME_S
        if g.time_up(now, limit):
            g.end(g.t_start + g.duration + limit, BY_TIME)   # timer frozen at -0:30 ...
            self._end_game(now, BY_TIME)                     # ... the rest exactly like END GAME

    def export_events(self):
        """DOWNLOAD CSV (button / key d): every event since the last reset -> EVENT_EXPORT_DIR, written
        directly (no dialog). Shows the result as a toast and prints it. Returns True / False / None (no events)."""
        now = time.perf_counter()
        n = len(self.events.run_events)
        if not n:   # button is disabled then; key d writes nothing either
            msg, ok = "No events to save yet", None
        else:
            self._dl_flash_until = now + 0.3
            try:
                g = getattr(self, "game", None)
                ended = None if g is None or not g.number else (g.end_reason or "running")
                n, path = export_csv(self.events, export_dir(), score=score.for_game(g, self.events, now),
                                     game=g.number if g is not None and g.number else None, ended=ended)
                msg, ok = f"Saved {n} event{'s' if n != 1 else ''} -> {path}", True
            except Exception as e:   # e.g. folder not writable: report it, keep running
                reason = getattr(e, "strerror", None) or str(e) or type(e).__name__
                msg, ok = f"Save failed: {reason}", False
        self._toast = (msg, ok, now + C.TOAST_S)
        print(f"[{stamp()}] {msg}")
        return ok

    def _on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if getattr(self, "_summary", None) is not None:   # kiosk results popup on top: only its CLOSE reacts
            s, ox, oy = self._disp
            px, py = (x - ox) / s, (y - oy) / s
            bx, by, bw, bh = combined.SUMMARY_CLOSE_BTN
            if bw and bx <= px <= bx + bw and by <= py <= by + bh:
                self._summary = None
                print(f"[{stamp()}] KIOSK results popup closed.")
            return
        if self.fullscreen and self.view not in ("dashboard", "data"):
            return  # the reset button only exists on the dashboard / data view
        s, ox, oy = self._disp
        px, py = (x - ox) / s, (y - oy) / s  # screen -> dashboard coordinates
        bx, by, bw, bh = dashboard.RESET_BTN     # (0, 0, 0, 0) = not on screen
        if bw and bx <= px <= bx + bw and by <= py <= by + bh:
            self.reset()
        bx, by, bw, bh = dashboard.FOLLOW_BTN    # FOLLOW LINE switch (combined / follow screen header)
        if bw and bx <= px <= bx + bw and by <= py <= by + bh:
            self.toggle_follow()
            return
        bx, by, bw, bh = dashboard.GAME_BTN
        if bw and bx <= px <= bx + bw and by <= py <= by + bh:
            Monitor._game_key(self, why="START / STOP clicked")   # same as key g (via the class: test doubles)
        bx, by, bw, bh = dashboard.DOWNLOAD_BTN   # (0, 0, 0, 0) = disabled / not on screen
        if bw and bx <= px <= bx + bw and by <= py <= by + bh:
            self.export_events()

    def _setup_windows(self):
        """(Re)create the windows for the current mode."""
        cv2.destroyAllWindows()
        self.show_map = False
        if self.fullscreen:
            cv2.namedWindow(FULL_WIN, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(FULL_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            cv2.setMouseCallback(FULL_WIN, self._on_mouse)
        else:
            try:  # screen size (Windows) so the two windows can sit side by side
                import ctypes
                sw = ctypes.windll.user32.GetSystemMetrics(0)
                sh = ctypes.windll.user32.GetSystemMetrics(1)
            except Exception:
                sw, sh = 1920, 1080
            if C.COMBINED_VIEW:   # map + dashboard window (16:9) on the left, Camera window on the right
                w = min(sw * 7 // 10, (sh - 80) * 16 // 9)
                cv2.namedWindow(COMBO_WIN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(COMBO_WIN, w, w * 9 // 16)
                cv2.moveWindow(COMBO_WIN, 0, 0)
                cv2.setMouseCallback(COMBO_WIN, self._on_mouse)
                cw = max(320, sw - w)
                cv2.namedWindow(CAM_WIN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(CAM_WIN, cw, cw * 9 // 16)
                cv2.moveWindow(CAM_WIN, min(w, sw - cw), 0)
                return
            if C.SEPARATE_DATA_WINDOW:
                # Map: left 2/3 of the screen. Right column: Data on top, Camera below.
                mw, top = sw * 2 // 3, sh - 80
                rw = sw - mw
                dh = min(top * 6 // 10, rw * dashboard.PH // dashboard.PW)
                cv2.namedWindow(MAP_WIN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(MAP_WIN, mw, top)
                cv2.moveWindow(MAP_WIN, 0, 0)
                cv2.namedWindow(DATA_WIN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(DATA_WIN, rw, dh)
                cv2.moveWindow(DATA_WIN, mw, 0)
                cv2.setMouseCallback(DATA_WIN, self._on_mouse)
                cv2.namedWindow(CAM_WIN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(CAM_WIN, rw, max(120, min(rw * 9 // 16, top - dh - 40)))
                cv2.moveWindow(CAM_WIN, mw, dh + 40)
                return
            half = sw // 2
            cv2.namedWindow(CAM_WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(CAM_WIN, half, min(sh - 80, half * 9 // 16))
            cv2.moveWindow(CAM_WIN, 0, 0)
            if C.SHOW_DASHBOARD:
                cv2.namedWindow(DASH_WIN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(DASH_WIN, half, min(sh - 80, half * 9 // 16))
                cv2.moveWindow(DASH_WIN, half, 0)
                cv2.setMouseCallback(DASH_WIN, self._on_mouse)

    @staticmethod
    def _fit(win, img):
        """Scale img to fit window `win` (aspect ratio kept, letterboxed).
        Returns (image to show, (scale, x offset, y offset))."""
        h, w = img.shape[:2]
        try:
            _, _, ww, wh = cv2.getWindowImageRect(win)
        except cv2.error:
            ww, wh = w, h
        if ww <= 0 or wh <= 0:
            ww, wh = w, h
        s = min(ww / w, wh / h)
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        interp = cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA
        out = np.full((wh, ww, 3), dashboard.BG, np.uint8)
        ox, oy = (ww - nw) // 2, (wh - nh) // 2
        out[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=interp)
        return out, (s, ox, oy)

    @staticmethod
    def _win_size(win, minimum=(320, 180), default=None):
        """Current drawable size of a window (falls back to `default`, else DASHBOARD_SIZE)."""
        try:
            _, _, ww, wh = cv2.getWindowImageRect(win)
        except cv2.error:
            ww = wh = 0
        if ww < minimum[0] or wh < minimum[1]:
            return tuple(default or C.DASHBOARD_SIZE)
        return ww, wh

    def _display(self, frame, info):
        """The dashboard / map are drawn at the window's own size, so the map fills the screen."""
        now = time.perf_counter()
        pressed = now < self._flash_until
        dl = now < self._dl_flash_until
        toast = self._toast[:2] if self._toast and now < self._toast[2] else None
        popup = self._popup[0] if self._popup and now < self._popup[1] else None   # FINISH! card on the map
        if popup is not None and getattr(self, "_last_player", None):
            popup = dict(popup, player=self._last_player)                          # kiosk: driver's name on it
        ko = self._kiosk_ui(now) if getattr(self, "backend", None) is not None else {}

        def cd(img):   # kiosk results popup / countdown / GO! on the screens other than the combined one
            if ko.get("summary") is not None and ko.get("countdown") is None and not ko.get("go"):
                return combined.draw_summary(img, ko["summary"])
            if ko.get("countdown") is None and not ko.get("go"):
                return img
            return combined.draw_countdown(img, ko["countdown"], ko["go"], ko["driver"], ko["attempt"])
        dashboard.FOLLOW_BTN = (0, 0, 0, 0)      # only the screens that draw the switch make it clickable
        combined.SUMMARY_CLOSE_BTN = (0, 0, 0, 0)  # set again by the results popup when it is drawn
        dash = lambda win: dashboard.render(self.kin, self.track, info, self.trail, self.frame_size, pressed,
                                            self._win_size(win), popup)

        def both(win):   # combined screen, or the FOLLOW LINE screen in its place
            if self.follow:
                return follow.render_follow(self.kin, self.track, info, self.frame_size, self._win_size(win),
                                            self.followline, now, self._fl_event)
            return combined.render_combined(self.kin, self.track, info, self.trail, self.frame_size,
                                            self._win_size(win), self.events, self.game, now, popup, dl, toast,
                                            **ko)
        if self.fullscreen:
            if self.view == "camera":
                cv2.putText(frame, "v: next view   f: windows   r: reset   q: quit", (10, frame.shape[0] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                out = self._fit(FULL_WIN, frame)[0]
            elif self.view == "dashboard":
                out = both(FULL_WIN) if C.COMBINED_VIEW else dash(FULL_WIN)
                self._disp = (1.0, 0, 0)
            elif self.view == "data":
                out = dashboard.render_data(self.kin, info, pressed, self._win_size(FULL_WIN), self.events, dl, toast,
                                            self.game, now)
                self._disp = (1.0, 0, 0)
            else:
                out = dashboard.render_map(self.kin, self.track, info, self.trail, self.frame_size,
                                           self._win_size(FULL_WIN), popup)
            if not (self.view == "dashboard" and C.COMBINED_VIEW and not self.follow):
                out = cd(out)
            cv2.imshow(FULL_WIN, out)
        elif C.COMBINED_VIEW:
            cv2.imshow(CAM_WIN, self._fit(CAM_WIN, frame)[0])
            cv2.imshow(COMBO_WIN, cd(both(COMBO_WIN)) if self.follow else both(COMBO_WIN))   # kiosk overlays
            self._disp = (1.0, 0, 0)
        elif C.SEPARATE_DATA_WINDOW:
            cv2.imshow(CAM_WIN, self._fit(CAM_WIN, frame)[0])
            cv2.imshow(MAP_WIN, cd(dashboard.render_map(self.kin, self.track, info, self.trail, self.frame_size,
                                                        self._win_size(MAP_WIN), popup)))
            cv2.imshow(DATA_WIN, dashboard.render_data(self.kin, info, pressed,
                                                       self._win_size(DATA_WIN, (100, 100), (540, 621)),
                                                       self.events, dl, toast, self.game, now))
            self._disp = (1.0, 0, 0)
        else:
            cv2.imshow(CAM_WIN, self._fit(CAM_WIN, frame)[0])
            if C.SHOW_DASHBOARD:
                cv2.imshow(DASH_WIN, cd(dash(DASH_WIN)))
                self._disp = (1.0, 0, 0)
            if self.show_map:
                cv2.imshow(MAP_WIN, dashboard.render_map(self.kin, self.track, info, self.trail, self.frame_size,
                                                         (960, 540), popup))

    # ------------------------------------------------------------ per-frame logic (no camera needed)
    def process(self, frame, t):
        """Detect, update kinematics, project on track, draw overlays. Returns (det, info)."""
        h, w = frame.shape[:2]
        self.frame_size = (w, h)
        det = self.tracker.detect(frame)
        self._update_imu()
        info = None
        if det.found:
            self.kin.update(t, det.center[0], det.center[1], det.side_px, marker_facing(det.corners, det.center))
            self.trail.append(det.center)
            if self.track is not None and self.kin.scale:
                info = self.track.project(det.center, self.kin.scale)
        else:
            self.kin.update_lost(t)
        self._check_finish(info)   # game: left START / reached FINISH (camera position only)
        if self.follow:
            self._check_follow()   # FOLLOW LINE: checkpoints (camera position only)
        self._draw_camera(frame, det, info)
        self._log_csv(t, det, info)
        self._print(t, info)
        return det, info

    def _update_imu(self):
        """Feed new sensor readings; tell the kinematics whether to use the sensor this frame."""
        if self.imu_reader is None:
            self.kin.imu = None
            return
        reversing = self.kin.reversing
        k = self.kin
        seen = k.pos_px is not None
        cam_yaw = camera_turn(k)     # marker turn rate (deg/s), None off camera
        now_pc, now_wall = time.perf_counter(), time.time()
        for s in self.imu_reader.read():
            self.imu.feed(s)
            self._log_imu(s)
            if self.imu.ready:  # acceleration / braking / cornering events (sensor only)
                i, ev = self.imu, self.events
                still = is_stationary(k, i)   # camera STOPPED + marker not rotating, or no vibration off camera
                for e in ev.update(i.t, i.accel, i.raw, now_wall - (now_pc - s.t_pc), reversing,
                                   yaw_rate=i.yaw_rate, side=i.side, side_raw=i.side_raw, stationary=still,
                                   moving=is_moving(k, i), cam_yaw=cam_yaw):
                    print(f"EVENT {e.start}  {event_label(e)} {e.level}  peak {e.peak:.0f} cm/s2  {e.duration:.1f} s")
                if still and ev.rezero_due:   # standing still long enough: remove tilt / gyro drift
                    self.imu_reader.rezero(s, confirmed=seen)   # camera-confirmed: large offsets may go too
                if ev.offset_warning != self._offset_warned:
                    self._offset_warned = ev.offset_warning
                    print(f"[{stamp()}] " + ("SENSOR OFFSET - re-zeroing (car standing still but the sensor reads motion)"
                                             if ev.offset_warning else "Sensor offset warning cleared."))
        connected = self.imu_reader.connected
        if connected != self._imu_connected:
            self._imu_connected = connected
            if connected:
                print(f"[{stamp()}] Sensor connected ({self.imu_reader.device}).")
                self.events.disconnected = False
            elif self.events.t is not None or self.imu.samples:   # it was sending before: reconnecting
                print(f"[{stamp()}] Sensor disconnected - RECONNECTING; accelerating / braking / turning show "
                      "NO SENSOR until it is back.")
                self.imu.reset()
                self.events.cancel()
                self.events.disconnected = True
        self.kin.imu = self.imu if connected else None
        if connected and self.game.active(now_pc):
            self.game.sensor = True    # the score's event categories count for this game
        reason = self.events.pause_reason
        if reason != self._pause_reason:
            self._pause_reason = reason
            print(f"[{stamp()}] Events " + (f"paused - {reason}" if reason else "resumed"))

    def _log_imu(self, s):
        if self._imu_csv is None:
            os.makedirs(C.IMU_LOG_DIR, exist_ok=True)
            path = os.path.join(C.IMU_LOG_DIR, f"imu_{datetime.now():%Y%m%d_%H%M%S}.csv")
            self._imu_csv_file = open(path, "w", newline="", encoding="utf-8")
            self._imu_csv = csv.writer(self._imu_csv_file)
            self._imu_csv.writerow(IMU_CSV_HEADER)
            print(f"Sensor log: {path}")
        i = self.imu
        self._imu_csv.writerow([f"{s.t_pc - self._t_start:.3f}", f"{s.t_dev:.3f}", s.ax, s.ay, s.az, s.gx, s.gy, s.gz,
                                f"{i.accel:.1f}", f"{i.yaw_rate:.1f}", i.motion, i.turn,
                                int(i.moving), f"{i.heading:.1f}", f"{i.speed:.1f}", f"{i.distance:.1f}"])
        if self._imu_flushed is None or not 0 <= s.t_pc - self._imu_flushed < C.IMU_LOG_FLUSH_S:
            self._imu_csv_file.flush()       # at least once per IMU_LOG_FLUSH_S: a crash loses <= 1 s
            self._imu_flushed = s.t_pc

    def close_logs(self):
        """Close every log file (safe to call more than once)."""
        for f in (self._csv_file, self._imu_csv_file):
            if f is not None:
                try:
                    f.close()
                except OSError:
                    pass
        self._csv_file = self._csv = self._imu_csv_file = self._imu_csv = None
        self.events.close()

    def _windows_closed(self):
        """True when the user closed a window with its X button."""
        if self.fullscreen:
            names = (FULL_WIN,)
        elif C.COMBINED_VIEW:
            names = (COMBO_WIN, CAM_WIN)
        elif C.SEPARATE_DATA_WINDOW:
            names = (CAM_WIN, MAP_WIN, DATA_WIN)
        else:
            names = (CAM_WIN,) + ((DASH_WIN,) if C.SHOW_DASHBOARD else ())
        try:
            return any(cv2.getWindowProperty(n, cv2.WND_PROP_VISIBLE) < 1 for n in names)
        except cv2.error:
            return True

    def _draw_camera(self, frame, det, info):
        if self.track is not None:
            corridor = C.OFF_TRACK_CM / self.kin.scale if self.kin.scale else None
            draw_track(frame, self.track, corridor, cm_per_px=self.kin.scale)
        draw_detection(frame, det)
        k = self.kin
        spd = f"{k.speed:.1f}" if k.pos_px is not None else "--"  # camera speed is unknown while lost
        if self.follow:   # FOLLOW LINE: camera only - no accel / turn / sensor
            txt, col = f"FOLLOW LINE  {spd} cm/s", (255, 255, 255)
        else:
            txt, col = f"{k.state}  {spd} cm/s  {k.accel:+.0f} cm/s2", C.STATE_COLORS.get(k.state, (255, 255, 255))
            if k.turn != STRAIGHT:
                txt += f"  TURN {k.turn}"
            if k.source == IMU and not k.sensor_ok:
                txt += "  (waiting for sensor)"
        if info is not None:
            txt += f"  {'ON' if info['on_track'] else 'OFF'} TRACK {info['dist_cm']:.1f}cm"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(frame, txt, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)

    # ------------------------------------------------------------ csv / terminal
    def _open_csv(self):
        os.makedirs(C.LOG_DIR, exist_ok=True)
        path = os.path.join(C.LOG_DIR, f"run_{datetime.now():%Y%m%d_%H%M%S}.csv")
        self._csv_file = open(path, "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._csv_file)
        self._csv.writerow(CSV_HEADER)
        print(f"Logging to {path}")

    def _log_csv(self, t, det, info):
        if self._csv is None:
            return
        k = self.kin
        if det.found and k.scale:
            xp, yp = f"{det.center[0]:.1f}", f"{det.center[1]:.1f}"
            xc, yc = f"{det.center[0] * k.scale:.2f}", f"{det.center[1] * k.scale:.2f}"
        else:
            xp = yp = xc = yc = ""
        on, dev, prog = ("", "", "") if info is None else (int(info["on_track"]), f"{info['dist_cm']:.2f}", f"{info['progress_pct']:.1f}")
        t0 = k.t0 if k.t0 is not None else t
        self._csv.writerow([f"{t - t0:.3f}", xp, yp, xc, yc, f"{k.speed:.2f}", f"{k.accel:.1f}", k.state, on, dev, prog,
                            k.turn, f"{k.yaw_rate:.1f}", k.source])
        self._rows += 1
        if self._rows % C.CSV_FLUSH_EVERY == 0:
            self._csv_file.flush()

    def _print(self, t, info):
        k = self.kin
        if self.follow:   # FOLLOW LINE: checkpoints print on their own; no sensor states in the terminal
            return
        changed = k.state != self._last_state or k.turn != self._last_turn
        if not changed and t - self._last_print < C.PRINT_INTERVAL_S:
            return
        self._last_state, self._last_turn, self._last_print = k.state, k.turn, t
        spd = f"{k.speed:6.1f}" if k.pos_px is not None else "    --"
        line = f"[{k.elapsed:7.1f}s] {k.state:<12} {spd} cm/s  {k.accel:+7.1f} cm/s2"
        if k.turn != STRAIGHT:
            line += f"  turn {k.turn}"
        line += f"  ({k.source.lower()})"
        if info is not None and k.pos_px is not None:
            line += f" | {'ON ' if info['on_track'] else 'OFF'} TRACK {info['dist_cm']:5.1f} cm, {info['progress_pct']:3.0f}%"
        print(line + ("" if changed else "   (periodic)"))

    # ------------------------------------------------------------ main loop
    def run(self):
        if not self.tracker.open():
            print(f"ERROR: could not open camera {C.CAMERA_INDEX}. Close other apps using it "
                  "and check CAMERA_INDEX in config.py.")
            return 1
        self._open_csv()
        if self.imu_reader is not None and self.imu_reader.start():
            print(f"Motion sensor: {self.imu_reader.describe}.")
        if C.MOTION_SOURCE == "sensor" and self.imu_reader is None:
            print("WARNING: MOTION_SOURCE is 'sensor' but IMU_ENABLED is False - the state will show NO SENSOR.")
        t_start = self._t_start = time.perf_counter()
        self._setup_windows()
        try:
            self.backend = self._start_backend()
            while True:
                frame = self.tracker.read()
                self._camera_ok = frame is not None
                self._tick_backend()     # kiosk: commands, countdown -> START GAME, status (no-op when disabled)
                self._check_time_limit()  # -0:30 overtime: the game ends by itself
                if frame is None:
                    if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                        break
                    continue
                t = time.perf_counter() - t_start
                det, info = self.process(frame, t)
                self._display(frame, info)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27) or self._windows_closed():
                    break
                elif k == ord("r"):
                    self.reset()
                elif k == ord("d"):
                    self.export_events()
                elif k in (ord("g"), ord(" ")) and not self.follow:   # START / STOP (no game in FOLLOW LINE)
                    self._game_key()
                elif k == ord("l"):
                    self.toggle_follow()
                elif k == ord("f"):
                    self.fullscreen = not self.fullscreen
                    self._setup_windows()
                    self._display(frame, info)   # draw the new windows before they are checked for closing
                elif k in (ord("v"), 9) and self.fullscreen:  # v or Tab
                    self.view = VIEWS[(VIEWS.index(self.view) + 1) % len(VIEWS)]
                elif k == ord("m"):
                    if self.fullscreen:
                        self.view = "map"
                    elif not (C.SEPARATE_DATA_WINDOW or C.COMBINED_VIEW):  # these modes always show the map
                        self.show_map = not self.show_map
                        if not self.show_map:
                            cv2.destroyWindow(MAP_WIN)
        except KeyboardInterrupt:
            pass
        finally:   # also on Ctrl+C, window close and errors: every log is closed cleanly
            try:
                if self.backend is not None:
                    self.backend.stop()
                self.tracker.release()
                if self.imu_reader is not None:
                    self.imu_reader.stop()
            finally:
                self.close_logs()
                cv2.destroyAllWindows()
                print(f"[{stamp()}] Logs closed.")
        return 0


if __name__ == "__main__":
    raise SystemExit(Monitor().run())
