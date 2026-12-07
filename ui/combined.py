"""Map + dashboard on one screen (dark 'DRIVER BEHAVIOUR TEST' layout).

Left: the board map with the route (blue = still to drive, green = driven), dots where events happened and the
car as a navigation arrow. Right: time remaining, speedometer, odometer, HARD event counts. Bottom: driver
score, event log and the START / STOP button. Drawn on a 1600 x 900 grid scaled to the window (letterboxed).
Pure function of the state (render_combined), like dashboard.render(); it sets dashboard.GAME_BTN /
DOWNLOAD_BTN (window px) so monitor.py's clicks work unchanged. RESET is key r only here.

Kiosk (config BACKEND_ENABLED): render_combined's countdown / go / driver / attempt / server / register_hint /
starting / summary keywords draw the countdown overlay, the DRIVER chip, the server dot, the idle "register" banner,
the "Starting next attempt..." chip (START sent to the backend, waiting for the player's session) and the results
popup (every attempt's score details + the best, draw_summary).

    python ui/combined.py        writes combined_preview.png (+ combined_preview_countdown.png) from fake data
"""
import math
import time
import unicodedata
from collections import deque
from functools import lru_cache

import cv2
import numpy as np

if __name__ == "__main__":   # run directly: make the project modules importable
    import os as _os
    import sys as _sys
    _r = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor"):
        _sys.path.insert(0, _os.path.join(_r, _sub))

import config as C
import city_map
import dashboard as D
import game as G
import score as S
from events import ACCEL, BRAKE, CORNER, HARD, log_rows
from kinematics import IMU
from track import game_points

FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA
GW, GH = 1600, 900            # layout grid

# colours (BGR)
BG = (38, 21, 11)
HEAD_TOP, HEAD_BOT = (72, 38, 17), (46, 25, 12)
CARD, CARD_EDGE, INSET = (54, 31, 18), (86, 55, 35), (36, 20, 10)
TEXT, LABEL, DIM = (248, 248, 248), (192, 170, 152), (128, 110, 96)
BLUE, BLUE_DEEP, CYAN = (246, 130, 59), (216, 78, 29), (248, 189, 56)
GREEN, RED, AMBER = (94, 197, 34), (68, 68, 239), (11, 158, 245)
GAUGE_RED, DIGIT_HOT = (70, 50, 190), (35, 166, 245)
KIND_COL = {ACCEL: BLUE, BRAKE: RED, CORNER: AMBER}
# (kind, title, bar full scale cm/s^2): one scale for all three, not tied to *_HARD_MIN (30 would fill every bar)
CARDS = ((BRAKE, ("EXTREME BRAKING",), C.BRAKE_PEAK_MAX), (CORNER, ("HARSH CORNERING",), C.BRAKE_PEAK_MAX),
         (ACCEL, ("HARSH", "ACCELERATION"), C.BRAKE_PEAK_MAX))
G_CM_S2 = 981.0               # 1 g in cm/s^2 (display only)

_heading = -math.pi / 2       # car arrow points up until the car has moved
_marks = {}                   # (kind, start wall) -> camera px where that event began (dots on the map)
_marks_of = None              # the events.events deque the dots belong to (a new one = reset / START GAME)
_path = deque(maxlen=3000)    # (wall s, camera px) of recent frames: where the car was when an event began


# ------------------------------------------------------------------ small drawing helpers
@lru_cache(maxsize=256)
def _rmask(w, h, r):
    """Anti-aliased rounded-rectangle mask (float32 0..1, cached: do not modify)."""
    m = np.zeros((h, w), np.uint8)
    r = int(max(0, min(r, w // 2, h // 2)))
    if r == 0:
        m[:] = 255
    else:
        cv2.rectangle(m, (r, 0), (w - 1 - r, h - 1), 255, -1)
        cv2.rectangle(m, (0, r), (w - 1, h - 1 - r), 255, -1)
        for cx, cy in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
            cv2.circle(m, (cx, cy), r, 255, -1, AA)
    return m.astype(np.float32) / 255


def _rrect(img, x0, y0, x1, y1, r, col, edge=None, bot=None, th=1):
    """Rounded rectangle (px): fill `col` (vertical gradient to `bot` if given), optional outline."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    w, h = x1 - x0, y1 - y0
    m = _rmask(w, h, r)[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0, None]
    if bot is None:
        fill = np.array(col, np.float32)
    else:
        k = np.linspace(0, 1, h, dtype=np.float32)[cy0 - y0:cy1 - y0, None, None]
        fill = np.array(col, np.float32) * (1 - k) + np.array(bot, np.float32) * k
    roi = img[cy0:cy1, cx0:cx1]
    roi[:] = (roi * (1 - m) + fill * m).astype(np.uint8)
    if edge is not None:
        r = int(max(0, min(r, w // 2, h // 2)))
        cv2.line(img, (x0 + r, y0), (x1 - 1 - r, y0), edge, th, AA)
        cv2.line(img, (x0 + r, y1 - 1), (x1 - 1 - r, y1 - 1), edge, th, AA)
        cv2.line(img, (x0, y0 + r), (x0, y1 - 1 - r), edge, th, AA)
        cv2.line(img, (x1 - 1, y0 + r), (x1 - 1, y1 - 1 - r), edge, th, AA)
        for (cx, cy), a in (((x0 + r, y0 + r), 180), ((x1 - 1 - r, y0 + r), 270), ((x1 - 1 - r, y1 - 1 - r), 0),
                            ((x0 + r, y1 - 1 - r), 90)):
            if r:
                cv2.ellipse(img, (cx, cy), (r, r), a, 0, 90, edge, th, AA)


def _fmt_remaining(r):
    """Seconds -> ('00:36', '.897'); negative (overtime) -> ('-00:04', '.120')."""
    sign = "-" if r < 0 else ""
    ms = int(round(abs(r) * 1000))
    m, rest = divmod(ms, 60000)
    s, ms = divmod(rest, 1000)
    return f"{sign}{m:02d}:{s:02d}", f".{ms:03d}"


def _nice_max(v):
    for m in (40, 80, 120, 160, 200, 240, 320, 400, 480, 800, 1200, 1600, 2000):   # quarters stay whole numbers
        if v <= m:
            return m
    return int(math.ceil(v / 1000.0) * 1000)


def _split(points, pct, closed):
    """Route polyline (camera px) cut at pct % of its length -> (driven, remaining)."""
    seq = list(points) + ([points[0]] if closed and len(points) >= 3 else [])
    seg = [math.dist(a, b) for a, b in zip(seq[:-1], seq[1:])]
    L = sum(seg)
    if L <= 0 or pct is None:
        return [], seq
    goal = max(0.0, min(1.0, pct / 100.0)) * L
    walked = 0.0
    for i, d in enumerate(seg):
        if walked + d >= goal:
            u = 0.0 if d == 0 else (goal - walked) / d
            a, b = seq[i], seq[i + 1]
            p = (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
            return seq[:i + 1] + [p], [p] + seq[i + 1:]
        walked += d
    return seq, []


# ------------------------------------------------------------------ event dots
def _pos_at(wall):
    """Camera px of the car at epoch time `wall` (nearest recorded frame; None = no position yet)."""
    if not _path:
        return None
    if wall is None:
        return _path[-1][1]
    return min(_path, key=lambda tp: abs(tp[0] - wall))[1]


def update_marks(events, here, wall=None):
    """Remember where each finished, kept event began. Dots stay for the whole game; they are cleared only when
    events.events is replaced (RESET / START GAME). Live events get no dot (they may still be discarded).
    here: car position now (camera px or None), wall: epoch s now (default time.time())."""
    global _marks_of
    wall = time.time() if wall is None else wall
    if here is not None:
        _path.append((wall, tuple(here)))
    if events.events is not _marks_of:
        _marks.clear()
        _marks_of = events.events
    for e in events.events:
        k = (e.kind, e.wall if e.wall is not None else e.start)
        if k not in _marks:
            p = _pos_at(e.wall)
            if p is not None:
                _marks[k] = p
    return _marks


# ------------------------------------------------------------------ the map card
def _map_card(kin, track, info, trail, frame_size, size, events, game, now, popup, u, overlay=None, status=None):
    """The board map at `size` (px) with route progress, event dots, start line and the car.
    overlay(img, to_screen, u) -> img draws extra marks under the car (FOLLOW LINE checkpoints);
    status replaces the camera / sensor chip text (bottom right)."""
    global _heading
    w, h = size
    ui = max(0.6, min(2.0, h / 700))
    to_screen, f = D._projector(frame_size, size)
    has_route = track is not None and bool(track.points)
    closed = has_route and track.closed and len(track.points) >= 3
    if D._city_mode():
        route = [D._ipt(to_screen(p)) for p in track.points] if has_route else None
        cm = city_map.get(size, route, closed, ui)
        img = cm.base.copy()
        city_map.animate(img, cm, time.perf_counter(), ui)
        road = getattr(cm, "road_w", int(30 * ui))
    else:
        img = D._base(size)[0].copy()
        road = int(30 * ui)

    def P(pts):
        return np.round(np.array([to_screen(p) for p in pts], np.float64) * 16).astype(np.int32).reshape(-1, 1, 2)

    # route: soft glow, then blue (to drive) and green (driven, up to the car's progress)
    if has_route and len(track.points) >= 2:
        pct = info["progress_pct"] if info is not None and kin.pos_px is not None else None
        driven, rest = _split(track.points, pct, closed)
        band = max(3, int(road * 0.42))
        glow = img.copy()
        for part, col in ((rest, BLUE), (driven, GREEN)):
            if len(part) >= 2:
                cv2.polylines(glow, [P(part)], False, col, band * 3, AA, 4)
        img = cv2.addWeighted(glow, 0.22, img, 0.78, 0)
        for part, col in ((rest, BLUE), (driven, GREEN)):
            if len(part) >= 2:
                cv2.polylines(img, [P(part)], False, col, band, AA, 4)

    # START line across the road (FINISH chequered, if it is somewhere else)
    start, finish, _ = game_points(track)
    for pt, kind in ((start, "START"), (finish, "FINISH")):
        if pt is None or (kind == "FINISH" and start is not None and math.dist(pt, start) < 1):
            continue
        c = np.array(to_screen(pt))
        d = np.array([1.0, 0.0])
        if has_route and len(track.points) >= 2:   # track direction at that point
            ps = np.array(track.points, np.float64)
            i = int(np.argmin(np.hypot(ps[:, 0] - pt[0], ps[:, 1] - pt[1])))
            a, b = ps[max(0, i - 1)], ps[min(len(ps) - 1, i + 1)]
            if np.hypot(*(b - a)) > 0:
                d = (b - a) / np.hypot(*(b - a))
        n = np.array([-d[1], d[0]]) * road * 0.75
        th = max(3, int(road * 0.22))
        p0, p1 = c - n, c + n
        cv2.line(img, D._ipt(p0), D._ipt(p1), (30, 30, 30), th + 2, AA)
        if kind == "START":
            cv2.line(img, D._ipt(p0), D._ipt(p1), (255, 255, 255), th, AA)
        else:
            k = 6
            for j in range(k):
                q0, q1 = p0 + (p1 - p0) * j / k, p0 + (p1 - p0) * (j + 1) / k
                cv2.line(img, D._ipt(q0), D._ipt(q1), (255, 255, 255) if j % 2 else (30, 30, 30), th)

    # event dots: where each finished event of this game began
    if events is not None:
        update_marks(events, kin.pos_px if kin.pos_px is not None else kin.last_px)
        for (kind, _), p in _marks.items():
            c = D._ipt(to_screen(p))
            r = max(4, int(9 * u))
            cv2.circle(img, (c[0] + 1, c[1] + 2), r + 2, (20, 20, 20), -1, AA)
            cv2.circle(img, c, r + 2, (255, 255, 255), -1, AA)
            cv2.circle(img, c, r, KIND_COL.get(kind, BLUE), -1, AA)
    if overlay is not None:
        img = overlay(img, to_screen, u)

    # car: navigation arrow in a white disc (grey when the marker is lost)
    car = to_screen(kin.pos_px) if kin.pos_px is not None else None
    ghost = to_screen(kin.last_px) if car is None and kin.last_px is not None else None
    if car is not None and kin.heading is not None and kin.speed > C.STOP_SPEED:
        _heading = kin.heading
    if car is not None and info is not None and not info["on_track"]:
        cv2.line(img, D._ipt(car), D._ipt(to_screen(info["nearest_px"])), RED, max(2, int(2 * u)), AA)
    for c, col in ((car, BLUE), (ghost, (150, 150, 150))):
        if c is None:
            continue
        R = 21 * u
        if col is BLUE:
            glow = img.copy()
            cv2.circle(glow, D._ipt(c), int(R * 1.9), BLUE, -1, AA)
            img = cv2.addWeighted(glow, 0.25, img, 0.75, 0)
        cv2.circle(img, D._ipt((c[0] + 2 * u, c[1] + 3 * u)), int(R), (20, 20, 20), -1, AA)
        cv2.circle(img, D._ipt(c), int(R), col, -1, AA)
        cv2.circle(img, D._ipt(c), int(R * 0.8), (255, 255, 255), -1, AA)
        ca, sa = math.cos(_heading), math.sin(_heading)
        s = R * 0.55
        arrow = [(1.0, 0.0), (-0.75, -0.75), (-0.35, 0.0), (-0.75, 0.75)]
        D._poly(img, [(c[0] + (fx * ca - fy * sa) * s, c[1] + (fx * sa + fy * ca) * s) for fx, fy in arrow], col)
        if c is ghost:
            D.put(img, f"signal lost {kin.lost_for:.1f}s", (c[0] + R + 8 * u, c[1] + 6 * u), 0.55 * u, (60, 120, 255),
                  max(1, int(2 * u)))

    # chips: route + progress (top left), status (bottom right)
    def chip(text, x, y, anchor="l", col=TEXT, s=0.55):
        tw = _rich_w(text, s * u, max(1, int(2 * u)))
        pad = 12 * u
        x0 = x - tw - 2 * pad if anchor == "r" else x
        _rrect(img, x0, y, x0 + tw + 2 * pad, y + 34 * u, 8 * u, (40, 26, 16), edge=(70, 50, 36))
        _rich(img, text, (x0 + pad, y + 23 * u), s * u, col, max(1, int(2 * u)))
        return tw + 2 * pad
    x = 14 * u
    x += chip(f"ROUTE . {C.ROUTE_NAME}", x, 14 * u) + 10 * u
    pct = info["progress_pct"] if info is not None and kin.pos_px is not None else None
    chip(f"Progress {pct:.0f}%" if pct is not None else "Progress --", x, 14 * u)
    imu = kin.imu if kin.sensor_ok else None
    if status is not None:
        sens = status
    elif imu is not None and events is not None and events.offset_warning:
        sens = "sensor offset - re-zeroing"
    elif imu is not None:
        sens = f"sensor {imu.rate:.0f}/s"
    elif kin.source != IMU:
        sens = "camera mode - events need the sensor"
    elif events is not None and events.disconnected:
        sens = "sensor reconnecting"
    else:
        sens = "sensor not connected"
    cam = "camera tracking" if kin.pos_px is not None else "marker lost"
    _ = chip(f"{cam} . {sens}", w - 14 * u, h - 48 * u, "r", TEXT if kin.pos_px is not None else (90, 150, 255), 0.45)

    if popup:   # FINISH! card over the map
        who = display_name(popup.get("player"))
        parts = [("FINISH!", 1.0, GREEN, 3)] + ([("   " + who, 0.8, TEXT, 2)] if who else []) + [
                 ("   Time ", 0.7, LABEL, 2),
                 (popup["time"], 0.8, RED if popup["over"] else TEXT, 3), ("   Score ", 0.7, LABEL, 2),
                 (f"{popup['score']} / {popup['available']}", 0.8, BLUE, 3)]
        sizes = [cv2.getTextSize(t, FONT, s * u, max(1, int(th * u)))[0][0] for t, s, _, th in parts]
        pad, ch = 26 * u, 70 * u
        x0, y0 = (w - sum(sizes)) / 2 - pad, 70 * u
        _rrect(img, x0, y0, x0 + sum(sizes) + 2 * pad, y0 + ch, 12 * u, CARD, edge=GREEN, th=max(1, int(2 * u)))
        x = x0 + pad
        for (t, s, col, th), tw in zip(parts, sizes):
            D.put(img, t, (x, y0 + ch / 2 + 12 * u), s * u, col, max(1, int(th * u)))
            x += tw
    return img


def _rich_parts(text):
    """Split ' -> ' (arrow) and ' . ' (dot) separators out of a label."""
    out, buf = [], text
    while buf:
        i_a, i_d = buf.find(" -> "), buf.find(" . ")
        cands = [(i, s) for i, s in ((i_a, "->"), (i_d, ".")) if i >= 0]
        if not cands:
            out.append(buf)
            break
        i, sep = min(cands)
        out += [buf[:i], sep]
        buf = buf[i + (4 if sep == "->" else 3):]
    return out


def _sep_w(p, s, th):
    m = cv2.getTextSize("M", FONT, s, th)[0][0]
    return m * (1.9 if p == "->" else 1.0)


def _rich_w(text, s, th):
    return sum(_sep_w(p, s, th) if p in ("->", ".") else cv2.getTextSize(p, FONT, s, th)[0][0]
               for p in _rich_parts(text))


def _rich(img, text, org, s, col, th):
    """Text with drawn separators: ' -> ' as an arrow, ' . ' as a middle dot (Hershey fonts have neither)."""
    x, y = org
    xh = cv2.getTextSize("x", FONT, s, th)[0][1]
    for p in _rich_parts(text):
        if p in ("->", "."):
            gap = _sep_w(p, s, th)
        if p == "->":
            a, b = (int(x + gap * 0.2), int(y - xh / 2)), (int(x + gap * 0.8), int(y - xh / 2))
            cv2.arrowedLine(img, a, b, col, th, AA, tipLength=0.4)
            x += gap
        elif p == ".":
            cv2.circle(img, (int(x + gap / 2), int(y - xh / 2)), max(1, int(s * 4)), col, -1, AA)
            x += gap
        else:
            cv2.putText(img, p, (int(x), int(y)), FONT, s, col, th, AA)
            x += cv2.getTextSize(p, FONT, s, th)[0][0]
    return x


# ------------------------------------------------------------------ the whole screen
class _Grid:
    """Drawing on the 1600 x 900 layout grid, scaled and centred in an image."""

    def __init__(self, img):
        self.img = img
        H, W = img.shape[:2]
        self.u = u = min(W / GW, H / GH)
        self.ox, self.oy = (W - GW * u) / 2, (H - GH * u) / 2

    def X(self, x):
        return self.ox + x * self.u

    def Y(self, y):
        return self.oy + y * self.u

    def th(self, t):
        return max(1, int(round(t * self.u)))

    def tw(self, text, s, th=1, font=FONT):
        return cv2.getTextSize(text, font, s * self.u, self.th(th))[0][0] / self.u

    def T(self, text, x, y, s, col=TEXT, th=1, anchor="l", font=FONT):
        w = self.tw(text, s, th, font)
        xx = x - (w if anchor == "r" else w / 2 if anchor == "c" else 0)
        cv2.putText(self.img, text, (int(self.X(xx)), int(self.Y(y))), font, s * self.u, col, self.th(th), AA)
        return w

    def label(self, text, x, y, s=0.5, col=LABEL, th=1, spacing=2.2):   # letter-spaced caption
        for ch in text:
            self.T(ch, x, y, s, col, th)
            x += self.tw(ch, s, th) + spacing

    def rrect(self, x0, y0, x1, y1, r, col, **kw):
        _rrect(self.img, self.X(x0), self.Y(y0), self.X(x1), self.Y(y1), r * self.u, col, **kw)

    def card(self, x0, y0, x1, y1):
        self.rrect(x0, y0, x1, y1, 12, CARD, edge=CARD_EDGE)

    def bar(self, x0, x1, y0, y1, frac, col):
        if frac > 0:
            self.rrect(x0, y0, x0 + (x1 - x0) * min(1.0, frac), y1, (y1 - y0) / 2, col)

    def P(self, x, y):
        return int(self.X(x)), int(self.Y(y))


MAP_BOX = (27, 107, 917, 727)
GAUGE = (1101, 410, 104, 135.0, 405.0)   # centre x, y, radius, start / end angle (deg)
BUTTON = (940, 757, 1574, 865)
EVENT_X = (940, 1157, 1375)
_chrome_cache = {}


def _button_style(g_state):
    if g_state in (G.RUNNING, G.OVERTIME):
        return (96, 96, 244), (44, 44, 205), "STOP", (240, 236, 255)
    if g_state == G.ARMED:
        return (130, 100, 74), (92, 68, 48), "CANCEL", TEXT
    return (112, 236, 72), (58, 190, 30), "START", (22, 32, 18)


def _pill(g, text, xr, col, dot=None):
    """Right-aligned outlined header pill ending at grid x `xr`; returns its left edge."""
    x0 = xr - (g.tw(text, 0.55, 2) + 34 + (16 if dot else 0))
    g.rrect(x0, 25, xr, 61, 18, (60, 34, 20) if col != RED else (50, 30, 70), edge=col, th=max(1, int(2 * g.u)))
    tx = x0 + 17
    if dot:
        cv2.circle(g.img, g.P(tx + 4, 43), max(2, int(4 * g.u)), dot, -1, AA)
        tx += 16
    g.T(text, tx, 51, 0.55, TEXT if col != DIM else LABEL, 2)
    return x0


def follow_switch(g, xr, on):
    """FOLLOW LINE toggle in the header, ending at grid x `xr`: caption + sliding switch (green = on).
    Sets dashboard.FOLLOW_BTN (window px) so monitor.py's click works; returns its left edge."""
    text = "FOLLOW LINE"
    tw, sw, sh = g.tw(text, 0.5, 2), 46, 24
    x0 = xr - (tw + sw + 46)
    edge = GREEN if on else DIM
    g.rrect(x0, 25, xr, 61, 18, (60, 34, 20), edge=edge, th=max(1, int(2 * g.u)))
    g.T(text, x0 + 17, 50, 0.5, TEXT if on else LABEL, 2)
    tx0, ty0 = xr - 14 - sw, 43 - sh / 2
    g.rrect(tx0, ty0, tx0 + sw, ty0 + sh, sh / 2, GREEN if on else (88, 66, 50))
    kx = tx0 + (sw - sh / 2 - 1 if on else sh / 2 + 1)
    cv2.circle(g.img, g.P(kx, 43), max(3, int((sh / 2 - 3) * g.u)), (255, 255, 255) if on else LABEL, -1, AA)
    D.FOLLOW_BTN = (int(g.X(x0)), int(g.Y(25)), int(g.X(xr) - g.X(x0)), int(g.Y(61) - g.Y(25)))
    return x0


def _header(img, g, title, subtitle):
    """Header band: gradient, chequered flag, title, subtitle, Locator logo. Returns the grid x where the
    header pills must end (left of the logo)."""
    W, H, u = img.shape[1], img.shape[0], g.u
    hy = int(g.Y(88))
    k = np.linspace(0, 1, max(1, hy), dtype=np.float32)[:, None, None]
    img[:hy] = (np.array(HEAD_TOP, np.float32) * (1 - k) + np.array(HEAD_BOT, np.float32) * k).astype(np.uint8)
    cv2.line(img, (0, hy), (W, hy), CARD_EDGE, max(1, int(u)))
    fx0, fy0, fs = 28, 18, 48                         # chequered flag badge
    g.rrect(fx0, fy0, fx0 + fs, fy0 + fs, 10, (255, 255, 255))
    q, cell = 6, (fs - 12) / 6
    for i in range(q):
        for j in range(q):
            if (i + j) % 2 == 0:
                a, b = fx0 + 6 + i * cell, fy0 + 6 + j * cell
                cv2.rectangle(img, g.P(a, b), g.P(a + cell, b + cell), (20, 20, 20), -1)
    g.T(title, 95, 46, 1.45, TEXT, 4, font=FONT | cv2.FONT_ITALIC)
    _rich(img, subtitle, (g.X(95), g.Y(72)), 0.52 * u, LABEL, max(1, int(u)))
    lx1 = 1568
    src = D._load_logo()                               # Locator logo in white
    if src is not None:
        lh = max(8, int(30 * u))
        r = cv2.resize(src, (max(1, round(src.shape[1] * lh / src.shape[0])), lh), interpolation=cv2.INTER_AREA)
        a = r[:, :, 3:4].astype(np.float32) / 255
        x0, y0 = int(g.X(lx1)) - r.shape[1], int(g.Y(44)) - lh // 2
        if x0 >= 0 and y0 >= 0 and y0 + lh <= H:
            roi = img[y0:y0 + lh, x0:x0 + r.shape[1]]
            roi[:] = (roi * (1 - a) + 255 * a).astype(np.uint8)
            lx1 = (x0 - g.ox) / u
    else:
        lx1 -= g.T("LOCATOR", lx1, 56, 1.1, TEXT, 3, "r")
    return lx1


def _chrome(W, H, vmax, g_state):
    """Everything that does not change frame to frame (cached per size / gauge scale / button):
    background, header, cards, captions, empty bars, gauge dial, the START / STOP button.
    Returns (image, x where the header pills must end)."""
    btn = _button_style(g_state)
    key = (W, H, vmax, btn[2])
    if key in _chrome_cache:
        return _chrome_cache[key]
    img = np.full((H, W, 3), BG, np.uint8)
    g = _Grid(img)
    u = g.u
    lx1 = _header(img, g, C.UI_TITLE, C.UI_SUBTITLE)
    # cards and captions
    g.card(940, 107, 1574, 267)
    g.rrect(968, 249, 1545, 257, 4, INSET)
    g.card(940, 287, 1262, 525)
    g.card(1281, 287, 1574, 525)
    g.label("ODOMETER (M)", 1303, 322, 0.5)
    for i in range(6):
        x0 = 1303 + i * 43
        g.rrect(x0, 340, x0 + 36, 386, 6, (20, 12, 6), edge=(70, 50, 36))
    for i, lab in enumerate(("Avg speed", "Max speed", "Lateral")):
        g.T(lab, 1303, 418 + i * 40, 0.6, LABEL)
    for (kind, title, _), x0 in zip(CARDS, EVENT_X):
        g.card(x0, 545, x0 + 199, 738)
        for j, line in enumerate(title):
            g.label(line, x0 + 19, 578 + j * 24, 0.5, spacing=1.4)
        g.T("Last ", x0 + 19, 707, 0.6, LABEL)
        g.rrect(x0 + 19, 715, x0 + 180, 722, 3.5, INSET)
    g.card(27, 748, 298, 870)
    cv2.circle(img, g.P(93, 808), int(41 * u), (70, 45, 30), max(2, int(9 * u)), AA)
    g.label("DRIVER SCORE", 160, 782, 0.5, spacing=1.4)
    g.card(317, 748, 917, 870)
    g.label("EVENT LOG", 335, 774, 0.5)
    # gauge dial
    cx, cy, R, a0, a1 = GAUGE
    ring = max(2, int(13 * u))
    axes = (int(R * u), int(R * u))
    cv2.ellipse(img, g.P(cx, cy), axes, 0, a0, a1, (70, 45, 30), ring, AA)
    cv2.ellipse(img, g.P(cx, cy), axes, 0, a0 + (a1 - a0) * 0.85, a1, GAUGE_RED, ring, AA)
    for i in range(21):
        a = math.radians(a0 + (a1 - a0) * i / 20)
        major = i % 5 == 0
        r0, r1 = (R - 30, R - 14) if major else (R - 24, R - 16)
        cv2.line(img, g.P(cx + math.cos(a) * r0, cy + math.sin(a) * r0), g.P(cx + math.cos(a) * r1, cy + math.sin(a) * r1),
                 (90, 90, 230) if i >= 17 else (225, 225, 230), max(1, int((2 if major else 1) * u)), AA)
        if major:
            g.T(f"{vmax * i / 20:g}", cx + math.cos(a) * (R - 50), cy + math.sin(a) * (R - 50) + 7, 0.5, TEXT, 1, "c")
    g.label("CM/S", cx - g.tw("CM/S", 0.45) / 2 - 3, 514, 0.45, LABEL, 1, 1.5)
    # START / STOP button with a soft glow
    top, bot, txt, tcol = btn
    bx0, by0, bx1, by1 = BUTTON
    glow = np.zeros_like(img)
    _rrect(glow, g.X(bx0 - 6), g.Y(by0 - 4), g.X(bx1 + 6), g.Y(by1 + 10), 18 * u, bot)
    img[:] = cv2.add(img, (cv2.GaussianBlur(glow, (0, 0), max(1, 8 * u)) * 0.35).astype(np.uint8))
    g.rrect(bx0, by0, bx1, by1, 14, top, bot=bot)
    g.rrect(bx0, by1 - 8, bx1, by1, 6, tuple(int(v * 0.8) for v in bot))
    g.T(txt, (bx0 + bx1) / 2, (by0 + by1) / 2 + 22, 1.9, tcol, 6, "c")
    if len(_chrome_cache) > 8:
        _chrome_cache.clear()
    _chrome_cache[key] = (img, lx1)
    return img, lx1


def paste_map(g, box, draw):
    """Draw the map with draw((w, h)) -> image and paste it into grid box (x0, y0, x1, y1), corners rounded and
    blended with the page. Returns the map's top-left window px (None = too small to draw)."""
    px0, py0 = g.P(box[0], box[1])
    px1, py1 = g.P(box[2], box[3])
    mw, mh = px1 - px0, py1 - py0
    if mw <= 20 or mh <= 20:
        return None
    m = draw((mw, mh))
    r = max(1, min(int(14 * g.u), mw // 2, mh // 2))
    mask = _rmask(mw, mh, r)
    roi = g.img[py0:py1, px0:px1]
    for ys, xs in ((slice(0, r), slice(0, r)), (slice(0, r), slice(mw - r, mw)), (slice(mh - r, mh), slice(0, r)),
                   (slice(mh - r, mh), slice(mw - r, mw))):
        a = mask[ys, xs, None]
        m[ys, xs] = (m[ys, xs] * a + roi[ys, xs] * (1 - a)).astype(np.uint8)
    roi[:] = m
    return px0, py0


# ------------------------------------------------------------------ kiosk overlays (UI only)
def display_name(name, maxlen=22):
    """Player name for the Hershey font (ASCII only): accents dropped, other letters -> '', cut to maxlen."""
    if not name:
        return ""
    t = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    t = " ".join(t.split())
    return t if len(t) <= maxlen else t[:maxlen - 1].rstrip() + "."


def _theme(key, fallback):
    return C.THEME.get(key, fallback) if isinstance(getattr(C, "THEME", None), dict) else fallback


def draw_countdown(img, countdown=None, go=False, driver=None, attempt=None):
    """Kiosk countdown over any screen image (in place, also returned): dimmed screen, 'GET READY, <NAME>',
    a huge number (countdown s left, rounded up, popping in each second) with a ring for the second, and
    'ATTEMPT 2 OF 3'; go=True shows 'GO!' instead. Colours from C.THEME."""
    if countdown is None and not go:
        return img
    g = _Grid(img)
    u = g.u
    img[:] = (img.astype(np.float32) * 0.28).astype(np.uint8)
    white, accent = _theme("card", (255, 255, 255)), _theme("accent", BLUE)
    label, ok, warn = _theme("label", LABEL), _theme("ok", GREEN), _theme("warn", AMBER)
    cx, cy = GW / 2, GH / 2 + 10
    name = display_name(driver, 28).upper() or "DRIVER"
    g.T("GET READY,", cx, 150, 1.0, label, 2, "c")
    g.T(name, cx, 222, 1.9, white, 5, "c")
    if go:
        g.T("GO!", cx, cy + 105, 8.5, ok, 26, "c")
    else:
        n = max(1, int(math.ceil(countdown - 1e-9)))
        frac = countdown - (n - 1)                       # 1 -> 0 during this second
        t = 1.0 - frac                                   # 0 -> 1
        pop = 1.0 + 0.45 * max(0.0, 1.0 - t / 0.18) ** 2  # big at the start of the second, then settles
        col = warn if n <= 3 else white
        R = 180
        cv2.circle(img, g.P(cx, cy), int(R * u), (70, 60, 55), max(2, int(10 * u)), AA)
        cv2.ellipse(img, g.P(cx, cy), (int(R * u), int(R * u)), -90, 0, 360 * frac, accent, max(2, int(10 * u)), AA)
        s = 9.0 * pop
        h = cv2.getTextSize(str(n), FONT, s * u, g.th(26 * pop))[0][1] / u
        g.T(str(n), cx, cy + h / 2, s, col, 26 * pop, "c")
    a, m = attempt if attempt else (None, None)
    if a:
        g.T(f"ATTEMPT {a} OF {m}" if m else f"ATTEMPT {a}", cx, 745, 1.2, white, 3, "c")
    return img


def _driver_chip(g, xr, driver, attempt, title_end):
    """Header pill 'DRIVER <name> . 2/3' ending at grid x `xr` (name shortened so it never hits the title)."""
    a, m = attempt if attempt else (None, None)
    tail = f" . {a}/{m}" if a and m else (f" . {a}" if a else "")
    name = display_name(driver, 18).upper() or "DRIVER"
    s, th = 0.55, 2
    while True:
        text = f"DRIVER {name}{tail}"
        w = _rich_w(text, s * g.u, g.th(th)) / g.u
        x0 = xr - w - 34
        if x0 >= title_end + 16 or len(name) <= 3:
            break
        name = name[:-2].rstrip() + "."
    g.rrect(x0, 25, xr, 61, 18, (60, 34, 20), edge=CYAN, th=max(1, int(2 * g.u)))
    _rich(g.img, text, (g.X(x0 + 17), g.Y(51)), s * g.u, TEXT, g.th(th))
    return x0


def _register_banner(g):
    """Idle with the backend on: subtle banner on the map, bottom left."""
    text = "Register at the kiosk to drive"
    x0, y1 = MAP_BOX[0] + 14, MAP_BOX[3] - 14
    w = g.tw(text, 0.6, 2) + 52
    g.rrect(x0, y1 - 40, x0 + w, y1, 20, (40, 26, 16), edge=CYAN)
    cv2.circle(g.img, g.P(x0 + 22, y1 - 20), max(2, int(6 * g.u)), CYAN, -1, AA)
    g.T(text, x0 + 38, y1 - 12, 0.6, TEXT, 2)


_END_LABEL = {"finish": "FINISH", "button": "ENDED", "time": "TIME UP"}


def summary_columns(summary):
    """[(attempt number, row or None = not played)] for the results popup: 1 .. max(max_attempts, played), max 6."""
    rows = {r["attempt"]: r for r in summary.get("attempts") or []}
    n = max([summary.get("max_attempts") or 0, 1] + list(rows))
    return [(i, rows.get(i)) for i in range(1, min(n, 6) + 1)]


def _score_col(score, available):
    if score is None:
        return DIM
    f = score / available if available else score / 100.0
    return GREEN if f >= 0.9 else (AMBER if f >= 0.5 else RED)


def _num(v):
    return "--" if v is None else f"{v:.0f}"


SUMMARY_CLOSE_BTN = (0, 0, 0, 0)   # results popup CLOSE button (image px, like dashboard.GAME_BTN); 0 = not shown


def draw_summary(img, summary):
    """Kiosk results popup over any screen image (in place, also returned): dimmed screen, '<NAME> - RESULTS',
    the BEST SCORE of all attempts big at the top, then one column per attempt (total, time, how it ended, each
    score category kept/available with its detail; unplayed attempts 'not played'; the best one marked BEST) and
    a CLOSE button (sets SUMMARY_CLOSE_BTN for monitor.py's click). summary: dict from
    monitor.summary_from_command (None = nothing drawn)."""
    global SUMMARY_CLOSE_BTN
    if not summary:
        return img
    g = _Grid(img)
    u = g.u
    img[:] = (img.astype(np.float32) * 0.28).astype(np.uint8)
    x0, y0, x1, y1 = 150, 40, 1450, 865
    g.rrect(x0, y0, x1, y1, 22, CARD, edge=CARD_EDGE, th=max(1, int(2 * u)))
    cx = GW / 2
    name = display_name(summary.get("player_name"), 24).upper() or "DRIVER"
    g.T(f"{name} - RESULTS", cx, 100, 1.2, TEXT, 4, "c")
    rows = summary.get("attempts") or []
    mx = summary.get("max_attempts")
    sub = f"{len(rows)} of {mx} attempts played" if mx else f"{len(rows)} attempts played"
    if summary.get("reason") == "done":
        sub = "Finished early - " + sub
    g.T(sub, cx, 134, 0.55, LABEL, 1, "c")

    # ---- best score of all attempts, big at the top
    b = next((r for r in rows if r["attempt"] == summary.get("best")), None)
    g.label("BEST SCORE", cx - g.tw("BEST SCORE", 0.55, 1) / 2 - 10, 178, 0.55, LABEL, 1)
    if b is None:
        g.T("No score", cx, 238, 1.6, DIM, 4, "c")
        g.T("the sensor is needed for points", cx, 270, 0.5, DIM, 1, "c")
    else:
        big, av = _num(b["score"]), (f" / {b['available']:.0f}" if b["available"] else "")
        wb, wa = g.tw(big, 2.0, 6), g.tw(av, 1.0, 3)
        bx = cx - (wb + wa) / 2
        g.T(big, bx, 242, 2.0, CYAN, 6)
        if av:
            g.T(av, bx + wb, 242, 1.0, LABEL, 3)
        g.T(f"attempt {b['attempt']}", cx, 274, 0.5, LABEL, 1, "c")

    # ---- one column per attempt
    cols = summary_columns(summary)
    gap, left, right = 22, x0 + 36, x1 - 36
    cw = (right - left - gap * (len(cols) - 1)) / len(cols)
    small = cw < 280
    top, bot = 305, 728
    for i, (n, r) in enumerate(cols):
        a0 = left + i * (cw + gap)
        a1, mid = a0 + cw, a0 + cw / 2
        best = r is not None and n == summary.get("best")
        g.rrect(a0, top, a1, bot, 16, INSET, edge=CYAN if best else CARD_EDGE, th=max(1, int((3 if best else 1) * u)))
        if best:
            bw = g.tw("BEST", 0.5, 2) + 30
            g.rrect(mid - bw / 2, top - 13, mid + bw / 2, top + 13, 13, CYAN)
            g.T("BEST", mid, top + 6, 0.5, (40, 25, 10), 2, "c")
        g.T(f"ATTEMPT {n}", mid, top + 42, 0.6, LABEL, 2, "c")
        if r is None:
            g.T("not played", mid, (top + bot) / 2, 0.7, DIM, 2, "c")
            continue
        total, av = _num(r["score"]), (f"/ {r['available']:.0f}" if r["available"] else "")
        wt, wa = g.tw(total, 1.7, 5), (g.tw(av, 0.6, 2) + 10 if av else 0)
        sx = mid - (wt + wa) / 2
        g.T(total, sx, top + 102, 1.7, _score_col(r["score"], r["available"]), 5)
        if av:
            g.T(av, sx + wt + 10, top + 102, 0.6, LABEL, 2)
        how = " . ".join(t for t in (display_name(r["clock"], 10),
                                     _END_LABEL.get(r["end_reason"], display_name(r["end_reason"], 12).upper()))
                         if t)
        g.T(how, mid, top + 138, 0.52, TEXT, 1, "c")
        cv2.line(img, g.P(a0 + 16, top + 160), g.P(a1 - 16, top + 160), CARD_EDGE, max(1, int(u)))
        if not r["categories"]:
            g.T("no details", mid, top + 220, 0.5, DIM, 1, "c")
        sn, sv = (0.45, 0.5) if small else (0.52, 0.58)
        for j, c in enumerate(r["categories"][:4]):
            y = top + 192 + j * 58
            g.T(display_name(c["name"], 14) or "?", a0 + 18, y, sn, LABEL, 1)
            val = _num(c["kept"]) + (f"/{c['available']:.0f}" if c["available"] else "")
            g.T(val, a1 - 18, y, sv, TEXT, 2, "r")
            g.rrect(a0 + 18, y + 9, a1 - 18, y + 15, 3, CARD_EDGE)
            if c["kept"] is not None and c["available"]:
                g.bar(a0 + 18, a1 - 18, y + 9, y + 15, max(0.0, c["kept"] / c["available"]),
                      _score_col(c["kept"], c["available"]))
            if c["detail"]:
                g.T(display_name(c["detail"], int(cw / 9)), a0 + 18, y + 32, 0.42, DIM, 1)

    # ---- CLOSE button
    bw2, by0, by1 = 280, 762, 830
    g.rrect(cx - bw2 / 2, by0, cx + bw2 / 2, by1, 16, BLUE)
    g.T("CLOSE", cx, by1 - 22, 0.85, TEXT, 2, "c")
    SUMMARY_CLOSE_BTN = (int(g.X(cx - bw2 / 2)), int(g.Y(by0)), int(g.X(cx + bw2 / 2) - g.X(cx - bw2 / 2)),
                         int(g.Y(by1) - g.Y(by0)))
    g.T("space = next driver", x1 - 30, y1 - 18, 0.42, DIM, 1, "r")
    return img


def render_combined(kin, track=None, info=None, trail_px=(), frame_size=(1280, 720), size=None, events=None,
                    game=None, now=None, popup=None, download_pressed=False, toast=None, countdown=None, go=False,
                    driver=None, attempt=None, server=None, register_hint=False, starting=False, summary=None):
    """Map + dashboard in one image of `size` (default DASHBOARD_SIZE). events: EventDetector (None = no event
    data), game: GameTimer (None = no game yet), now: time.perf_counter(), popup: FINISH! card dict or None,
    toast: (text, ok) message at the bottom (DOWNLOAD CSV result). Sets dashboard.GAME_BTN / DOWNLOAD_BTN.
    Kiosk (all optional): countdown = seconds left (overlay), go = show GO!, driver / attempt = (n, max) for the
    header chip and overlay, server = True / False backend dot (None = hidden), register_hint = idle banner,
    starting = "Starting next attempt..." header chip, summary = results popup dict (draw_summary)."""
    now = time.perf_counter() if now is None else now
    W, H = tuple(size or C.DASHBOARD_SIZE)
    g_state = game.state(now) if game is not None else G.READY
    n_game = game.number if game is not None else 0
    imu = kin.imu if kin.sensor_ok else None
    seen = kin.pos_px is not None
    vmax = _nice_max(max(kin.max_speed, kin.speed, 1.0) * 1.15)
    base, lx1 = _chrome(W, H, vmax, g_state)
    img = base.copy()
    g = _Grid(img)
    u, T, P = g.u, g.T, g.P

    # ---- header pills: FOLLOW LINE switch (off), game state, lap (= game number)
    blink = int(now * 2) % 2 == 0
    px = _pill(g, f"LAP {n_game}", lx1 - 22, DIM)
    st = {G.READY: ("READY", DIM, None), G.ARMED: ("ARMED", BLUE, BLUE),
          G.RUNNING: ("LIVE", RED, RED if blink else (40, 40, 120)), G.OVERTIME: ("OVERTIME", RED, RED),
          G.FINISHED: ("FINISHED", GREEN, GREEN)}[g_state]
    fx0 = follow_switch(g, _pill(g, st[0], px - 16, st[1], st[2]) - 16, False)
    if driver is not None:   # kiosk session: who is driving, which attempt
        _driver_chip(g, fx0 - 16, driver, attempt, 95 + g.tw(C.UI_TITLE, 1.45, 4, FONT | cv2.FONT_ITALIC))
    elif starting:           # kiosk START sent to the backend, waiting for the player's session
        _pill(g, "Starting next attempt...", fx0 - 16, AMBER, AMBER if blink else (40, 90, 120))
    if server is not None:   # kiosk backend: green connected, orange offline
        cv2.circle(img, P(lx1 - 11, 43), max(2, int(5 * u)), GREEN if server else AMBER, -1, AA)

    # ---- map (rounded corners blended with the page)
    paste_map(g, MAP_BOX, lambda size: _map_card(kin, track, info, trail_px, frame_size, size, events, game, now,
                                                 popup, u))

    # ---- time remaining
    over = g_state == G.OVERTIME
    if g_state in (G.READY, G.ARMED) or game is None:
        rem, frac = C.GAME_TIME_S, 1.0
    else:
        rem = game.remaining(now)
        frac = max(0.0, rem) / game.duration if game.duration else 0.0
    cap = {G.ARMED: "TIME REMAINING  -  ARMED, LEAVE START TO BEGIN", G.OVERTIME: "OVERTIME",
           G.FINISHED: "FINAL TIME" + ("  -  REACHED FINISH" if game is not None and game.end_reason == G.BY_FINISH
                                       else "")}.get(g_state, "TIME REMAINING")
    g.label(cap, 968, 140, 0.5, RED if over else LABEL)
    whole, frac_txt = _fmt_remaining(rem)
    c_whole = RED if rem < 0 else (TEXT if g_state != G.FINISHED else LABEL)
    c_frac = RED if rem < 0 else (AMBER if g_state == G.RUNNING and rem <= C.GAME_WARN_S else BLUE)
    wpx = T(whole, 968, 228, 3.0, c_whole, 9)
    T(frac_txt, 968 + wpx, 228, 3.0, c_frac, 9)
    g.bar(968, 1545, 249, 257, 1.0 if over else frac, RED if over else (AMBER if c_frac == AMBER else BLUE))

    # ---- speedometer value (cm/s)
    cx, cy, R, a0, a1 = GAUGE
    live_spd = seen or kin.source == IMU
    spd = kin.speed if live_spd else 0.0
    va = a0 + (a1 - a0) * max(0.0, min(1.0, spd / vmax))
    ring, axes = max(2, int(13 * u)), (int(R * u), int(R * u))
    steps = max(1, int((va - a0) / 6))
    for i in range(steps):   # value arc: deep blue -> cyan
        t0, t1 = a0 + (va - a0) * i / steps, a0 + (va - a0) * (i + 1) / steps
        col = tuple(int(BLUE_DEEP[j] + (CYAN[j] - BLUE_DEEP[j]) * (i / steps)) for j in range(3))
        cv2.ellipse(img, P(cx, cy), axes, 0, t0, t1 + 0.5, col, ring, AA)
    a = math.radians(va)
    cv2.line(img, P(cx, cy), P(cx + math.cos(a) * (R - 22), cy + math.sin(a) * (R - 22)), RED, max(2, int(3 * u)), AA)
    cv2.circle(img, P(cx, cy), max(3, int(10 * u)), (250, 250, 250), -1, AA)
    T(f"{spd:.0f}" if live_spd else "--", cx, 492, 1.55, TEXT, 5, "c")

    # ---- odometer (m)
    digits = f"{min(kin.distance / 100.0, 9999.99):07.2f}".replace(".", "")    # 4 + 2 digits
    for i, d in enumerate(digits):
        T(d, 1303 + i * 43 + 18, 375, 0.95, DIGIT_HOT if i >= 4 else TEXT, 3, "c")
    elapsed = kin.elapsed
    avg = kin.distance / elapsed if elapsed and elapsed > 0 else 0.0
    side = abs(imu.side) / G_CM_S2 if imu is not None else None
    for i, val in enumerate((f"{avg:.1f} cm/s", f"{kin.max_speed:.1f} cm/s", "--" if side is None else f"{side:.2f} g")):
        T(val, 1552, 418 + i * 40, 0.72, TEXT, 2, "r")

    # ---- HARD event cards
    for (kind, _, full), x0 in zip(CARDS, EVENT_X):
        if events is None:
            n, last = 0, None
        else:
            n = events.corner_count(HARD) if kind == CORNER else events.count(kind, HARD)
            last = next((e for e in events.events if e.kind == kind and e.level == HARD), None)
        T(str(n), x0 + 19, 662, 2.1, TEXT if n else DIM, 6)
        T("--" if last is None else f"{last.peak / G_CM_S2:.2f} g", x0 + 19 + g.tw("Last ", 0.6), 707, 0.62,
          TEXT if last else DIM, 2)
        g.bar(x0 + 19, x0 + 180, 715, 722, 0.0 if last is None else last.peak / full, KIND_COL[kind])

    # ---- driver score
    sc = S.for_game(game, events, now)
    total = None if sc is None else sc.total
    if total is not None:
        col = GREEN if total >= 90 else (AMBER if total >= 50 else RED)
        rr = int(41 * u)
        cv2.ellipse(img, P(93, 808), (rr, rr), -90, 0, 360 * total / max(1, sc.available), col, max(2, int(9 * u)), AA)
    T("--" if total is None else str(total), 93, 819, 0.95, TEXT, 3, "c")
    if sc is None:
        lines = (f"Starts at {sum(C.SCORE_POINTS.values())}", "points off per", "event and overtime")
    elif total is None:
        lines = ("sensor needed", "for the event", "points")
    else:
        lines = (f"Game {n_game} - " + ("final" if g_state == G.FINISHED else "live"),
                 f"lost {sc.available - total} of {sc.available}", "points")
    for i, ln in enumerate(lines):
        T(ln, 160, 808 + i * 21, 0.47, LABEL)

    # ---- event log (this game, newest first), DOWNLOAD CSV
    can_export = events is not None and bool(events.run_events)
    dl = "CSV (d)"
    dx1 = 900
    dx0 = dx1 - g.tw(dl, 0.45, 1) - 24
    g.rrect(dx0, 756, dx1, 780, 12, ((190, 70, 12) if download_pressed else BLUE) if can_export else (60, 40, 26))
    T(dl, dx0 + 12, 773, 0.45, TEXT if can_export else DIM, 1)
    D.DOWNLOAD_BTN = ((int(g.X(dx0)), int(g.Y(756)), int(g.X(dx1) - g.X(dx0)), int(g.Y(780) - g.Y(756)))
                      if can_export else (0, 0, 0, 0))
    rows = log_rows(events, 3) if events is not None else []
    if not rows:
        if g_state in (G.READY, G.FINISHED):
            msg = f"Press START or the space bar to begin the {C.GAME_TIME_S:g}-second test"
        elif imu is None:
            msg = "no sensor data - events need the MPU-6050"
        else:
            msg = "no events yet"
        T("--:--", 335, 803, 0.55, LABEL)
        T(msg, 438, 803, 0.55, TEXT)
    for i, r in enumerate(rows):
        y = 803 + i * 27
        if i:
            cv2.line(img, P(335, y - 19), P(900, y - 19), (70, 45, 30), 1)
        T(r.start, 335, y, 0.55, LABEL)
        cv2.circle(img, P(445, y - 6), max(2, int(5 * u)), KIND_COL.get(r.kind, BLUE), -1, AA)
        txt = f"{r.label} {r.level.lower()} . {r.peak / G_CM_S2:.2f} g . {r.duration:.1f} s"
        if r.ongoing:
            txt += " . in progress"
        _rich(img, txt, (g.X(460), g.Y(y)), 0.55 * u, TEXT if not r.ongoing else LABEL, max(1, int(u)))

    # ---- START / STOP (drawn in the chrome; only its click area here)
    bx0, by0, bx1, by1 = BUTTON
    D.GAME_BTN = (int(g.X(bx0)), int(g.Y(by0)), int(g.X(bx1) - g.X(bx0)), int(g.Y(by1) - g.Y(by0)))
    D.RESET_BTN = (0, 0, 0, 0)   # RESET: key r only on this screen
    if register_hint and countdown is None and not go:
        _register_banner(g)
    if toast:
        D._draw_toast(img, toast)
    if countdown is not None or go:
        draw_countdown(img, countdown, go, driver, attempt)
    elif summary is not None:
        draw_summary(img, summary)
    return img


def write_preview(path="combined_preview.png"):
    """A fake game in progress (no camera / sensor), using track.json if there is one; also a kiosk countdown
    frame next to it (<name>_countdown.png)."""
    from collections import deque
    from os.path import splitext as _os_path_splitext
    from events import EventDetector
    from imu_state import ImuState
    from kinematics import Kinematics
    from track import Track

    track = Track.load() or Track([(200, 150), (1000, 150), (1000, 550), (200, 550)], closed=True,
                                  frame_size=(1280, 720))
    kin, trail, info = Kinematics(), deque(maxlen=C.TRAIL_MAX), None
    imu, ev, game = ImuState(), EventDetector(), G.GameTimer()
    game.start(1000.0)
    game.sensor = True
    ev.start_game()
    pts = track.points
    seq = pts + [pts[0]]
    path_px = []
    for a, b in zip(seq[:-1], seq[1:]):
        nn = max(2, int(math.dist(a, b) / 6))
        path_px += [(a[0] + (b[0] - a[0]) * i / nn, a[1] + (b[1] - a[1]) * i / nn) for i in range(nn)]
    path_px = path_px[:int(len(path_px) * 0.7)]
    profile = [(0.6, 0.0, 0, 0.0), (0.8, 1.2, 0, 0.0), (0.6, 0.0, 0, 0.0), (1.2, 0.0, 75, 1.4),
               (0.6, 0.0, 0, 0.0), (0.8, -1.8, 0, 0.0), (0.6, 0.0, 0, 0.0), (0.8, 1.2, 0, 0.0), (0.6, 0.0, 0, 0.0)]
    steps = sum(int(s * 50) for s, *_ in profile)
    ti, j, wall0 = 0.0, 0, time.time() - 20
    for secs, a, yaw, sd in profile:
        for _ in range(int(secs * 50)):
            imu.update(ti, a, yaw, sd)
            ev.update(ti, imu.accel, imu.raw, wall0 + ti, yaw_rate=imu.yaw_rate, side=imu.side, side_raw=imu.side_raw)
            x, y = path_px[min(len(path_px) - 1, j * len(path_px) // steps)]
            kin.update(ti, x, y, 80.0)
            trail.append((x, y))
            info = track.project((x, y), kin.scale)
            update_marks(ev, (x, y), wall0 + ti)   # records where the events began (same clock as the events)
            ti += 0.02
            j += 1
    kin.imu, kin.sensor_ok, kin.source = imu, True, IMU
    img = render_combined(kin, track, info, trail, tuple(track.frame_size or (1280, 720)), (1920, 1080), ev, game,
                          1000.0 + 23.1)
    cv2.imwrite(path, img)
    root, ext = _os_path_splitext(path)   # kiosk countdown frame: "GET READY", 4 s left, attempt 2 of 3
    cd = render_combined(kin, track, info, trail, tuple(track.frame_size or (1280, 720)), (1920, 1080), ev, game,
                         1000.0 + 23.1, countdown=3.9, driver="Aisha K.", attempt=(2, 3), server=True)
    cv2.imwrite(f"{root}_countdown{ext or '.png'}", cd)
    return img


if __name__ == "__main__":
    write_preview()
    print("wrote combined_preview.png")
