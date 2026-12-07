"""Main loop: python monitor.py

Keys: g / space = START GAME / END GAME (data view game timer, GAME_TIME_S; the game also ends when the car reaches
FINISH, see fusion/finish.py) | r = reset stats
| d = save this game's events + score as CSV (EVENT_EXPORT_DIR, default Downloads)
| f = full screen <-> windows | v = switch view in full screen (camera -> dashboard -> map -> data)
| m = map view in full screen | l = FOLLOW LINE on / off (also the switch in the header) | q / Esc = quit.
FOLLOW LINE (combined screen): demo while no customer drives - the car follows the line on its own, the screen shows
the map, a vehicle card and three checkpoints (ui/follow.py); each one reached pops a bubble + toast. No game then.
Windows mode: config COMBINED_VIEW = one window with map + dashboard (ui/combined.py; also the full-screen
"dashboard" view) and the Camera window beside it; else (SEPARATE_DATA_WINDOW) Map, Data and Camera each get their own window.
The RESET STATS button on the dashboard, and START / END GAME and DOWNLOAD CSV on the data view, can also be clicked.

Motion sensor (ESP32 + MPU-6050, see README): position and speed come from the camera;
accelerating / braking / turning come from the sensor only (config MOTION_SOURCE).
"""
import csv
import os
import sys
import time
from collections import deque
from datetime import datetime

# modules live in subfolders; make them importable when running `python monitor.py`
_ROOT = os.path.dirname(os.path.abspath(__file__))
for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))

import cv2
import numpy as np

import combined
import config as C
import dashboard
import follow
import score
from events import EventDetector, camera_turn, event_label, export_csv, export_dir, is_moving, is_stationary
from finish import FINISHED, LEFT_START, FinishWatcher
from followline import FollowLine
from game import BY_BUTTON, BY_FINISH, GameTimer
from imu_reader import ImuReader, stamp
from imu_state import ImuState
from kinematics import Kinematics, IMU, STRAIGHT, marker_facing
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
        """END GAME (button) or FINISH reached: freeze time and score, count the events in progress."""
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
            print(f"[{stamp()}] GAME #{g.number} ended (button) at {g.clock(now)} ({g.elapsed(now):.1f} s) - "
                  f"score {total}/{sc.available} ({parts})")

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
            self.toggle_game()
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
        dashboard.FOLLOW_BTN = (0, 0, 0, 0)      # only the screens that draw the switch make it clickable
        dash = lambda win: dashboard.render(self.kin, self.track, info, self.trail, self.frame_size, pressed,
                                            self._win_size(win), popup)

        def both(win):   # combined screen, or the FOLLOW LINE screen in its place
            if self.follow:
                return follow.render_follow(self.kin, self.track, info, self.frame_size, self._win_size(win),
                                            self.followline, now, self._fl_event)
            return combined.render_combined(self.kin, self.track, info, self.trail, self.frame_size,
                                            self._win_size(win), self.events, self.game, now, popup, dl, toast)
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
            cv2.imshow(FULL_WIN, out)
        elif C.COMBINED_VIEW:
            cv2.imshow(CAM_WIN, self._fit(CAM_WIN, frame)[0])
            cv2.imshow(COMBO_WIN, both(COMBO_WIN))
            self._disp = (1.0, 0, 0)
        elif C.SEPARATE_DATA_WINDOW:
            cv2.imshow(CAM_WIN, self._fit(CAM_WIN, frame)[0])
            cv2.imshow(MAP_WIN, dashboard.render_map(self.kin, self.track, info, self.trail, self.frame_size,
                                                     self._win_size(MAP_WIN), popup))
            cv2.imshow(DATA_WIN, dashboard.render_data(self.kin, info, pressed,
                                                       self._win_size(DATA_WIN, (100, 100), (540, 621)),
                                                       self.events, dl, toast, self.game, now))
            self._disp = (1.0, 0, 0)
        else:
            cv2.imshow(CAM_WIN, self._fit(CAM_WIN, frame)[0])
            if C.SHOW_DASHBOARD:
                cv2.imshow(DASH_WIN, dash(DASH_WIN))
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
            while True:
                frame = self.tracker.read()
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
                    self.toggle_game()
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
