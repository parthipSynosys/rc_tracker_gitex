"""Full-screen Dubai map dashboard.

The camera frame is mapped onto a Dubai map area (see dubai_map.py / config MAP_*): the
tracked marker is drawn as a car that drives and turns on the map, and a small telemetry
panel sits in the bottom-right corner. render() and render_map() are pure functions
(state in -> image out), so they work without a camera.
"""
import math
import time

import cv2
import numpy as np

if __name__ == "__main__":   # run directly (python ui/dashboard.py): make the project modules importable
    import os as _os
    import sys as _sys
    _r = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor"):
        _sys.path.insert(0, _os.path.join(_r, _sub))

import config as C
import city_map
import dubai_map
import os
from datetime import datetime

import game as G
import score as S
from track import game_points
from events import CORNER, HARD, LEFT, MEDIUM, NORMAL, PAUSE_DISCONNECTED, is_stationary, log_rows
from kinematics import ACCELERATING, BRAKING, CRUISING, IMU, LEFT, RIGHT, STRAIGHT

FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA
THM = C.THEME                  # colours of the data view / panel (config THEME_NAME)
BG = THM["bg"]
PANEL_BG = THM["card"]
TEXT = THM["text"]
DIM = THM["label"]             # labels and dimmed live values
FAINT = THM["dim"]             # zero counts and the like
ACCENT = THM["accent"]
ROUTE = (255, 210, 90)

PW, PH = 360, 414              # telemetry panel size at 1080p (scaled with the window)
RESET_BTN = (0, 0, 0, 0)       # x, y, w, h in screen px - updated by render(), clicked in monitor.py (0 = none)
GAME_BTN = (0, 0, 0, 0)        # START GAME / END GAME on the GAME TIMER card (window px, wide data view only)
DOWNLOAD_BTN = (0, 0, 0, 0)    # DOWNLOAD CSV on the EVENT LOG (window px, wide data view only; 0 = not clickable)
FOLLOW_BTN = (0, 0, 0, 0)      # FOLLOW LINE switch in the combined / follow screen header (window px; 0 = not shown)

_base_cache = {}
_last_heading = -math.pi / 2   # car points up until it has moved


def put(img, text, org, scale=0.6, color=TEXT, thick=1, anchor="l"):
    (w, h), _ = cv2.getTextSize(text, FONT, scale, thick)
    x, y = org
    if anchor == "c":
        x -= w // 2
    elif anchor == "r":
        x -= w
    cv2.putText(img, text, (int(x), int(y)), FONT, scale, color, thick, AA)


def _poly(img, pts, color, outline=None):
    a = np.round(np.asarray(pts, np.float64) * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(img, [a], color, AA, shift=4)
    if outline is not None:
        cv2.polylines(img, [a], True, outline, 1, AA, shift=4)


# ------------------------------------------------------------------ map + coordinates
def _base(size):
    """Map image scaled to cover `size` (cropped to fill, no black bars). Cached per size."""
    if size not in _base_cache:
        img = cv2.convertScaleAbs(dubai_map.load(), alpha=C.MAP_BRIGHTNESS)
        mh, mw = img.shape[:2]
        w, h = size
        s = max(w / mw, h / mh)
        nw, nh = max(w, math.ceil(mw * s)), max(h, math.ceil(mh * s))
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        ox, oy = (nw - w) // 2, (nh - h) // 2
        _base_cache.clear()
        _base_cache[size] = (r[oy:oy + h, ox:ox + w].copy(), s, ox, oy, mw, mh)
    return _base_cache[size]


def _city_mode():
    return C.MAP_STYLE == "city"


def _projector(frame_size, size):
    """camera px -> screen px. The camera frame is fitted into the map image, which covers the screen
    (city mode: the generated city is the screen itself)."""
    if _city_mode():
        s, ox, oy, (mw, mh) = 1.0, 0, 0, size
    else:
        _, s, ox, oy, mw, mh = _base(size)
    fw, fh = frame_size
    k = min(mw / fw, mh / fh)
    mx0, my0 = (mw - fw * k) / 2, (mh - fh * k) / 2
    f = k * s  # screen px per camera px

    def to_screen(p):
        return ((mx0 + p[0] * k) * s - ox, (my0 + p[1] * k) * s - oy)

    return to_screen, f


def _ipt(p):
    return int(round(p[0])), int(round(p[1]))


# ------------------------------------------------------------------ car
def _draw_car(img, c, heading, color, braking, ui, layer="body", turn=STRAIGHT):
    """layer: "glow" (halo/beam/brake glow, drawn on the translucent overlay), "body" or "ghost".
    turn: LEFT / RIGHT makes the blinkers on that side flash."""
    ghost = layer == "ghost"
    L, Wd = 46 * ui, 23 * ui
    ca, sa = math.cos(heading), math.sin(heading)

    def P(fx, fy):  # car coords (forward, right) -> screen
        return (c[0] + fx * ca - fy * sa, c[1] + fx * sa + fy * ca)

    h2, w2, ch = L / 2, Wd / 2, 3 * ui
    if layer == "glow":
        pulse = 1 + 0.12 * math.sin(time.perf_counter() * 5)
        cv2.circle(img, _ipt(c), int(30 * ui * pulse), color, -1, AA)
        _poly(img, [P(h2, -Wd / 3), P(h2 + 110 * ui, -46 * ui),  # headlight beam
                    P(h2 + 110 * ui, 46 * ui), P(h2, Wd / 3)], (170, 235, 255))
        if braking:
            for side in (-1, 1):
                cv2.circle(img, _ipt(P(-h2 - 4 * ui, side * (w2 - 4 * ui))), int(9 * ui), (40, 40, 255), -1, AA)
        return

    body = [(h2, -w2 + ch), (h2 - ch, -w2), (-h2 + ch * 0.7, -w2), (-h2, -w2 + ch * 0.7),
            (-h2, w2 - ch * 0.7), (-h2 + ch * 0.7, w2), (h2 - ch, w2), (h2, w2 - ch)]
    sh = 3 * ui
    _poly(img, [(P(fx, fy)[0] + sh, P(fx, fy)[1] + sh) for fx, fy in body], (8, 8, 8))
    body_col = (110, 110, 110) if ghost else color
    _poly(img, [P(*q) for q in body], body_col, (255, 255, 255))
    roof = tuple(int(v * 0.7) for v in body_col)
    _poly(img, [P(L * 0.08, -w2 + 2.5 * ui), P(-L * 0.24, -w2 + 2.5 * ui),
                P(-L * 0.24, w2 - 2.5 * ui), P(L * 0.08, w2 - 2.5 * ui)], roof)
    glass = (40, 30, 25)
    _poly(img, [P(L * 0.26, -w2 + 3 * ui), P(L * 0.08, -w2 + 2.5 * ui),
                P(L * 0.08, w2 - 2.5 * ui), P(L * 0.26, w2 - 3 * ui)], glass)
    _poly(img, [P(-L * 0.24, -w2 + 2.5 * ui), P(-L * 0.36, -w2 + 3.2 * ui),
                P(-L * 0.36, w2 - 3.2 * ui), P(-L * 0.24, w2 - 2.5 * ui)], glass)
    if not ghost and turn in (LEFT, RIGHT) and int(time.perf_counter() * 3) % 2 == 0:  # blinkers
        side = -1 if turn == LEFT else 1  # car coords: negative = left side
        for fx in (h2 - 2 * ui, -h2 + 2 * ui):
            cv2.circle(img, _ipt(P(fx, side * (w2 + 1 * ui))), max(2, int(4 * ui)), C.TURN_COLOR, -1, AA)
    if not ghost:
        for side in (-1, 1):
            cv2.circle(img, _ipt(P(h2 - 1.5 * ui, side * (w2 - 3.5 * ui))), max(1, int(2.2 * ui)), (210, 255, 255), -1, AA)
            tail = (40, 40, 255) if braking else (30, 30, 140)
            _poly(img, [P(-h2 + 0.5 * ui, side * (w2 - 1.5 * ui)), P(-h2 + 2.5 * ui, side * (w2 - 1.5 * ui)),
                        P(-h2 + 2.5 * ui, side * (w2 - 6 * ui)), P(-h2 + 0.5 * ui, side * (w2 - 6 * ui))], tail)


# ------------------------------------------------------------------ full-screen map
def render_map(kin, track=None, info=None, trail_px=(), frame_size=(1280, 720), size=None, popup=None):
    """Full-screen Dubai map with route, trail, game START / FINISH flags and the moving car (no telemetry panel).
    popup: FINISH! card dict (time, over, score, available) shown on top, None = none."""
    global _last_heading
    size = tuple(size or C.DASHBOARD_SIZE)
    W, H = size
    ui = max(0.6, min(2.0, H / 1080))
    to_screen, f = _projector(frame_size, size)
    city = _city_mode()
    has_route = track is not None and bool(track.points)
    if has_route:
        pts_f = [to_screen(p) for p in track.points]
        pts = np.array([_ipt(p) for p in pts_f], np.int32).reshape(-1, 1, 2)
        closed = track.closed and len(track.points) >= 3

    if city:  # generated city: the route is already a highway in the cached base
        cm = city_map.get(size, pts.reshape(-1, 2).tolist() if has_route else None, has_route and closed, ui)
        img = cm.base.copy()
        city_map.animate(img, cm, time.perf_counter(), ui)
    else:
        img = _base(size)[0].copy()
    overlay = img.copy()

    # route: wide glow + corridor (overlay), bright line on top
    if has_route and not city:
        if kin.scale:  # off-track corridor: very faint band
            r = max(2, int(C.OFF_TRACK_CM / kin.scale * f))
            band = img.copy()
            cv2.polylines(band, [pts], closed, C.CORRIDOR_COLOR, 2 * r, AA)
            img = cv2.addWeighted(band, 0.12, img, 0.88, 0)
            overlay = img.copy()
        cv2.polylines(overlay, [pts], closed, ROUTE, int(14 * ui), AA)
    trail = [_ipt(to_screen(p)) for p in trail_px]
    if city and len(trail) >= 2:  # the driven path is paved as a road
        a = np.array(trail, np.int32).reshape(-1, 1, 2)
        w = max(2, int(C.TRAIL_WIDTH * ui))
        T = city_map.theme()
        cv2.polylines(overlay, [a], False, C.TRAIL_COLOR, w + int(6 * ui), AA)  # glow
        layer = img.copy()
        cv2.polylines(layer, [a], False, T["edge"], w + 2, AA)
        cv2.polylines(layer, [a], False, T["asphalt"], w, AA)
        img = cv2.addWeighted(layer, C.TRAIL_OPACITY, img, 1 - C.TRAIL_OPACITY, 0)
        overlay = cv2.addWeighted(layer, C.TRAIL_OPACITY, overlay, 1 - C.TRAIL_OPACITY, 0)

    # car position / heading
    color = C.STATE_COLORS.get(kin.state, DIM)
    car = ghost = None
    if kin.pos_px is not None:
        car = to_screen(kin.pos_px)
        if kin.heading is not None and kin.speed > C.STOP_SPEED:
            _last_heading = kin.heading
    elif kin.last_px is not None:
        ghost = to_screen(kin.last_px)

    if car is not None:  # translucent parts of the car (halo, beam) go into the overlay
        _draw_car(overlay, car, _last_heading, color, False, ui, "glow")
    img = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)

    if has_route:
        if len(track.points) >= 2 and not city:
            cv2.polylines(img, [pts], closed, ROUTE, max(2, int(3 * ui)), AA)

    n = len(trail)
    if n >= 2:
        layer = img.copy()
        for i in range(1, n):  # older = dimmer
            k = 0.2 + 0.8 * i / n
            cv2.line(layer, trail[i - 1], trail[i], tuple(int(v * k) for v in C.TRAIL_COLOR),
                     max(1, int((2 if city else 3) * ui)), AA)
        img = cv2.addWeighted(layer, C.TRAIL_OPACITY, img, 1 - C.TRAIL_OPACITY, 0)

    _game_flags(img, track, to_screen, f, kin, ui)   # START / FINISH (one of each), under the car

    if car is not None:
        if info is not None and not info["on_track"]:
            cv2.line(img, _ipt(car), _ipt(to_screen(info["nearest_px"])), (60, 60, 255), max(2, int(2 * ui)), AA)
        _draw_car(img, car, _last_heading, color, False, ui, turn=kin.turn)
    elif ghost is not None:
        _draw_car(img, ghost, _last_heading, DIM, False, ui, "ghost")
        put(img, f"signal lost {kin.lost_for:.1f}s", (ghost[0] + 28 * ui, ghost[1] + 5 * ui), 0.55 * ui, (80, 170, 255),
            max(1, int(2 * ui)))

    _title(img, kin, ui)
    if popup:
        _finish_popup(img, popup, ui)
    if not city:
        put(img, dubai_map.attribution(), (10 * ui, H - 10 * ui), 0.38 * ui, (170, 170, 170), 1)
    return img


def _flag(img, base, kind, ui, side=1):
    """A flag on a pole standing at `base` (screen px): START = green flag, FINISH = chequered. side -1 = flies left."""
    bx, by = base
    ph, fw, fh = 38 * ui, 24 * ui, 15 * ui          # pole height, flag width / height
    top = by - ph
    pole = THM["text"] if C.THEME_NAME == "light" else (255, 255, 255)
    cv2.circle(img, _ipt((bx, by)), max(3, int(4 * ui)), pole, -1, AA)
    cv2.line(img, _ipt((bx, by)), _ipt((bx, top)), pole, max(2, int(2.5 * ui)), AA)
    x0, x1 = (bx, bx + side * fw) if side > 0 else (bx + side * fw, bx)
    if kind == "START":
        col = THM["start_flag"]
        _poly(img, [(bx, top), (bx + side * fw, top + fh / 2), (bx, top + fh)], col, (255, 255, 255))
    else:
        col = THM["finish_flag"]
        n, m = 4, 3                                   # chequers: n x m
        for i in range(n):
            for j in range(m):
                c = col if (i + j) % 2 == 0 else (255, 255, 255)
                cv2.rectangle(img, _ipt((x0 + i * fw / n, top + j * fh / m)),
                              _ipt((x0 + (i + 1) * fw / n, top + (j + 1) * fh / m)), c, -1)
        cv2.rectangle(img, _ipt((x0, top)), _ipt((x1, top + fh)), col, 1, AA)
    org = (x1 + 6 * ui, top + fh * 0.8) if side > 0 else (x0 - 6 * ui, top + fh * 0.8)
    anchor = "l" if side > 0 else "r"
    put(img, kind, org, 0.55 * ui, (255, 255, 255), max(3, int(5 * ui)), anchor)   # outline for any background
    put(img, kind, org, 0.55 * ui, col, max(1, int(2 * ui)), anchor)


def _game_flags(img, track, to_screen, f, kin, ui):
    """The game's START (green flag) and FINISH (chequered flag + faint circle of the finish radius)."""
    start, finish, radius = game_points(track)
    if finish is not None and kin.scale:
        c, r = _ipt(to_screen(finish)), max(3, int(radius / kin.scale * f))
        layer = img.copy()
        cv2.circle(layer, c, r, THM["finish_ring"], -1, AA)
        img[:] = cv2.addWeighted(layer, 0.15, img, 0.85, 0)
        cv2.circle(img, c, r, THM["finish_ring"], max(1, int(2 * ui)), AA)
    same = start is not None and finish is not None and math.dist(start, finish) < 1
    if start is not None:
        _flag(img, to_screen(start), "START", ui, -1 if same else 1)   # same spot: START flies left, FINISH right
    if finish is not None:
        _flag(img, to_screen(finish), "FINISH", ui, 1)


def _finish_popup(img, popup, ui):
    """FINISH! card at the top of the map: 'FINISH!  Time 0:27  -  Score 82 / 100' (overtime time in red)."""
    H, W = img.shape[:2]
    parts = [("FINISH!", 1.1, ACCENT, 3), ("    Time ", 0.75, DIM, 2),
             (popup["time"], 0.85, THM["over"] if popup["over"] else TEXT, 3), ("   -   Score ", 0.75, DIM, 2),
             (f"{popup['score']} / {popup['available']}", 0.85, ACCENT, 3)]
    sizes = [cv2.getTextSize(t, FONT, s * ui, max(1, int(th * ui)))[0] for t, s, _, th in parts]
    tw_ = sum(w for w, _ in sizes)
    pad, ch = int(28 * ui), int(80 * ui)
    x0, y0 = max(0, (W - tw_) // 2 - pad), int(110 * ui)
    x1, y1 = min(W - 1, x0 + tw_ + 2 * pad), y0 + ch
    if THM["shadow"] is not None:
        cv2.rectangle(img, (x0 + 3, y0 + 5), (x1 + 3, y1 + 5), THM["shadow"], -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), CARD, -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), CARD_EDGE, 1)
    cv2.rectangle(img, (x0, y0), (x1, y0 + max(3, int(5 * ui))), ACCENT, -1)
    x, base = x0 + pad, y0 + ch // 2 + int(14 * ui)
    for (t, sc, col, th), (w, _) in zip(parts, sizes):
        put(img, t, (x, base), sc * ui, col, max(1, int(th * ui)))
        x += w


def _title(img, kin, ui):
    x, y, w, h = int(20 * ui), int(20 * ui), int(300 * ui), int(70 * ui)
    roi = img[y:y + h, x:x + w]
    roi[:] = cv2.addWeighted(np.full_like(roi, PANEL_BG), 0.8, roi, 0.2, 0)
    put(img, "DUBAI", (x + 16 * ui, y + 32 * ui), 0.9 * ui, TEXT, max(1, int(2 * ui)))
    put(img, C.MAP_LABEL, (x + 16 * ui, y + 56 * ui), 0.45 * ui, DIM, 1)
    live = kin.pos_px is not None  # camera sees the marker
    blink = live and int(time.perf_counter() * 2) % 2 == 0
    cv2.circle(img, (int(x + w - 70 * ui), int(y + 26 * ui)), int(6 * ui),
               (60, 60, 255) if blink else ((40, 40, 140) if live else (90, 90, 90)), -1, AA)
    put(img, "LIVE" if live else "NO SIGNAL", (x + w - 58 * ui, y + 31 * ui), 0.45 * ui, TEXT if live else DIM, 1)


# ------------------------------------------------------------------ telemetry panel
def _fmt_time(s):
    return f"{int(s) // 60:02d}:{int(s) % 60:02d}"


def _panel(kin, info, pressed):
    """Telemetry panel at its 1080p size (PW x PH); scaled by render()."""
    p = np.full((PH, PW, 3), PANEL_BG, np.uint8)
    state = display_state(kin.state, kin.accel)
    col = C.STATE_COLORS.get(state, DIM)
    cv2.rectangle(p, (0, 0), (PW, 4), col, -1)

    cv2.circle(p, (22, 29), 7, col, -1, AA)
    put(p, state, (36, 35), 0.6, TEXT, 2)
    seen = kin.pos_px is not None  # camera-only values are unknown while the marker is lost
    if info is not None and seen:
        ok = info["on_track"]
        put(p, "ON TRACK" if ok else "OFF TRACK", (PW - 16, 35), 0.5, THM["ok"] if ok else THM["brake"], 2, "r")
    else:
        put(p, "NO TRACK" if seen else "MARKER LOST", (PW - 16, 35), 0.5, DIM, 1, "r")

    spd = f"{kin.speed:.1f}" if seen else "--"
    put(p, spd, (16, 96), 1.8, TEXT, 3)
    (tw, _), _ = cv2.getTextSize(spd, FONT, 1.8, 3)
    put(p, "cm/s", (24 + tw, 96), 0.6, DIM, 1)
    turning = kin.turn in (LEFT, RIGHT)
    lamps = (("THROTTLE", state == ACCELERATING, THM["accel"], _mix(THM["accel"], 0.25, PANEL_BG)),
             (kin.turn if turning else "TURN", turning, C.TURN_COLOR, _mix(C.TURN_COLOR, 0.25, PANEL_BG)))
    for i, (lab, on, con, coff) in enumerate(lamps):
        cy = 56 + i * 24
        cv2.circle(p, (PW - 104, cy), 8, con if on else coff, -1, AA)
        cv2.circle(p, (PW - 104, cy), 8, DIM, 1, AA)
        put(p, lab, (PW - 88, cy + 5), 0.42, TEXT if on else DIM, 1)

    if kin.source != IMU:
        src, src_col = "camera", DIM
    elif kin.sensor_ok:
        src, src_col = "sensor", THM["ok"]
    else:
        src, src_col = "no sensor", THM["bad"]
    sensor_gone = kin.source == IMU and not kin.sensor_ok
    accel = None if sensor_gone or (kin.source != IMU and not seen) else kin.accel
    side = live_accel(accel)[0]
    lab, lab_col, val = live_label(accel, not is_stationary(kin, kin.imu if kin.sensor_ok else None))
    lab = f"{lab} cm/s2" if val else lab            # braking: the word only
    put(p, lab, (16, 120), 0.45, lab_col, 1 if lab_col == DIM else 2)
    (lw, _), _ = cv2.getTextSize(lab, FONT, 0.45, 2)
    put(p, f"({src})", (26 + lw, 120), 0.45, src_col)
    bx, by, bw, bh = 16, 127, PW - 32, 10
    cv2.rectangle(p, (bx, by), (bx + bw, by + bh), THM["bar_bg"], -1)
    frac = max(-1.0, min(1.0, accel / _bar_end(side))) if side else 0.0  # deadband: empty bar
    mid = bx + bw // 2
    if frac >= 0:
        cv2.rectangle(p, (mid, by), (mid + int(frac * bw / 2), by + bh), THM["accel"], -1)
    else:
        cv2.rectangle(p, (mid + int(frac * bw / 2), by), (mid, by + bh), THM["brake"], -1)
    cv2.line(p, (mid, by - 3), (mid, by + bh + 3), TEXT, 1)

    # speed sparkline (last GRAPH_SECONDS)
    gx0, gy0, gx1, gy1 = 16, 150, PW - 16, 190
    cv2.rectangle(p, (gx0, gy0), (gx1, gy1), THM["bar_bg"], -1)
    hist = list(kin.history)
    if hist:
        t_end = kin.t_last if kin.t_last is not None else hist[-1][0]
        t_start = t_end - C.GRAPH_SECONDS
        hi = max([r[1] for r in hist] + [20.0]) * 1.15
        pts = [(int(gx0 + (r[0] - t_start) / C.GRAPH_SECONDS * (gx1 - gx0)),
                int(gy1 - r[1] / hi * (gy1 - gy0))) for r in hist if r[0] >= t_start]
        if len(pts) >= 2:
            fill = np.array(pts + [(pts[-1][0], gy1), (pts[0][0], gy1)], np.int32)
            cv2.fillPoly(p, [fill], _mix(ACCENT, 0.35, THM["bar_bg"]), AA)
            cv2.polylines(p, [np.array(pts, np.int32)], False, ACCENT, 2, AA)
    put(p, f"speed {C.GRAPH_SECONDS:.0f}s", (gx0 + 5, gy0 + 13), 0.35, DIM)

    on = info is not None and seen
    stats = (
        ("DISTANCE", f"{kin.distance / 100:.2f} m"),
        ("MAX SPEED", f"{kin.max_speed:.1f}"),
        ("TIME", _fmt_time(kin.elapsed)),
        ("DEVIATION", f"{info['dist_cm']:.1f} cm" if on else "--"),
        ("PROGRESS", f"{info['progress_pct']:.0f}%" if on else "--"),
    )
    for i, (k, v) in enumerate(stats):
        x = 16 + (i % 3) * 112
        y = 212 + (i // 3) * 36
        put(p, k, (x, y), 0.35, DIM)
        put(p, v, (x, y + 18), 0.55, TEXT, 1)

    _sensor_section(p, kin, 278)

    bx, by, bw, bh = 16, 380, PW - 32, 24
    cv2.rectangle(p, (bx, by), (bx + bw, by + bh), THM["accent_dark"] if pressed else ACCENT, -1)
    put(p, "RESET STATS  (r)", (bx + bw // 2, by + 17), 0.45, THM["button_text"], 1, "c")
    return p, (bx, by, bw, bh)


def _sensor_section(p, kin, y0):
    """MPU-6050 values: moving, turning, turning angle, acceleration, speed and distance.
    Speed / distance / angle are added up from the sensor over time, so they drift: marked "est."."""
    cv2.line(p, (16, y0), (PW - 16, y0), THM["card_edge"], 1)
    imu = kin.imu if kin.sensor_ok else None
    ok_col, bad_col = THM["ok"], THM["bad"]
    put(p, "SENSOR (MPU-6050)", (16, y0 + 17), 0.4, ok_col if imu else bad_col, 1)
    put(p, "est. = estimate" if imu else "NOT CONNECTED", (PW - 16, y0 + 17), 0.35, DIM if imu else bad_col, 1, "r")
    if imu:
        lab, _, val = live_label(imu.accel, not is_stationary(kin, imu))
        stats = (
            ("MOVING", "YES" if imu.moving else "NO"),
            ("TURNING", imu.turn if imu.turn != STRAIGHT else "NO"),
            ("ANGLE (est.)", f"{imu.heading:+.0f} deg"),
            ("ACCEL", f"{lab} cm/s2" if val else lab),   # braking: the word only
            ("SPEED (est.)", f"{imu.speed:.1f} cm/s"),
            ("DIST. (est.)", f"{imu.distance / 100:.2f} m"),
        )
    else:
        stats = tuple((k, "--") for k in ("MOVING", "TURNING", "ANGLE (est.)", "ACCEL", "SPEED (est.)", "DIST. (est.)"))
    for i, (k, v) in enumerate(stats):
        x = 16 + (i % 3) * 112
        y = y0 + 36 + (i // 3) * 36
        put(p, k, (x, y), 0.35, DIM)
        put(p, v, (x, y + 18), 0.5, TEXT, 1)


CARD = THM["card"]
CARD_EDGE = THM["card_edge"]


def _type_color(kind):
    return C.EVENT_COLORS[kind if kind in ("ACCEL", "CORNER") else "BRAKE"]


def live_accel(a):
    """Signed live accel -> (side, text): +1 "ACCEL 72", -1 "BRAKE 86" (no minus signs on screen), 0 "0"
    inside LIVE_DEADBAND_CM_S2 (idle noise: no ACCEL / BRAKE word, no flicker). None -> (0, "--").
    Display only - event detection uses the real value."""
    if a is None:
        return 0, "--"
    if abs(a) < C.LIVE_DEADBAND_CM_S2:
        return 0, "0"
    return (1, f"ACCEL {abs(a):.0f}") if a > 0 else (-1, f"BRAKE {abs(a):.0f}")


def live_label(a, moving=True):
    """Live accel card -> (text, colour, value shown). Acceleration keeps its value: "ACCEL 72" green.
    Braking shows only the word: "BRAKING" red (braking numbers are in the EVENT LOG only). Inside
    LIVE_DEADBAND_CM_S2: "CRUISING" while moving, "STOPPED" standing still (dimmed). None -> "--"."""
    side, txt = live_accel(a)
    if a is None:
        return "--", DIM, False
    if side > 0:
        return txt, _side_color(1), True
    if side < 0:
        return "BRAKING", _side_color(-1), False
    return ("CRUISING" if moving else "STOPPED"), DIM, False


def display_state(state, accel):
    """The state to show: never ACCELERATING / BRAKING while the live accel is inside the deadband."""
    if state in (ACCELERATING, BRAKING) and accel is not None and live_accel(accel)[0] == 0:
        return CRUISING
    return state


def _side_color(side):
    return _type_color("ACCEL") if side > 0 else (_type_color("BRAKE") if side < 0 else DIM)


def _mix(col, k, base=CARD):
    """col blended into the card background (k = 0..1)."""
    return tuple(int(c * k + b * (1 - k)) for c, b in zip(col, base))


def _bar_end(side):
    """cm/s^2 at the end of one side of the live bar: braking ends at BRAKE_PEAK_MAX (peaks never go above)."""
    return C.BRAKE_PEAK_MAX if side < 0 else max(C.ACCEL_BAR_MAX, C.ACCEL_HARD_MIN * 1.5)


def _levels(kind):
    """(normal, medium, hard) start thresholds of one event type, from config."""
    if kind == "ACCEL":
        return C.ACCEL_NORMAL_MIN, C.ACCEL_MEDIUM_MIN, C.ACCEL_HARD_MIN
    return C.BRAKE_NORMAL_MIN, C.BRAKE_MEDIUM_MIN, C.BRAKE_HARD_MIN


_logo_src = None               # cropped logo (BGRA, LOGO_SRC_H px high); False = file missing
_logo_cache = {}
LOGO_SRC_H = 400


def _num(v):
    """20.0 -> '20', 0.3 -> '0.3'."""
    return f"{v:.0f}" if float(v).is_integer() else f"{v:g}"


def threshold_rows():
    """THRESHOLDS box content, read from config.py. Returns (table, notes):
    table = [(level, accel, brake, corner)] for NORMAL / MEDIUM / HARD ('-' = no such level),
    notes = [(label, value text)]."""
    table = [(NORMAL, _num(C.ACCEL_NORMAL_MIN), _num(C.BRAKE_NORMAL_MIN), "-"),
             (MEDIUM, _num(C.ACCEL_MEDIUM_MIN), _num(C.BRAKE_MEDIUM_MIN), _num(C.CORNER_MEDIUM_MIN)),
             (HARD, _num(C.ACCEL_HARD_MIN), _num(C.BRAKE_HARD_MIN), _num(C.CORNER_HARD_MIN))]
    notes = [("Brake capped at", _num(C.BRAKE_PEAK_MAX)),
             ("Turning above", f"{_num(C.TURN_THRESHOLD_DPS)} deg/s"),
             ("Min. duration", f"{_num(C.EVENT_MIN_DURATION_S)} s"),
             ("Live deadband", _num(C.LIVE_DEADBAND_CM_S2))]
    return table, notes


def _load_logo():
    """Locator logo cropped to its drawing, BGRA, LOGO_SRC_H px high. The PNG is huge (12915 x 8000), so the
    small copy is kept in LOGO_CACHE (remade when the PNG is newer). None if the file is missing."""
    global _logo_src
    if _logo_src is None:
        _logo_src = False
        src, cache = C.LOGO_FILE, C.LOGO_CACHE
        if os.path.isfile(cache) and (not os.path.isfile(src) or os.path.getmtime(cache) >= os.path.getmtime(src)):
            img = cv2.imread(cache, cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3 and img.shape[2] == 4:
                _logo_src = img
        if _logo_src is False and os.path.isfile(src):
            img = cv2.imread(src, cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3 and img.shape[2] == 4:
                ys, xs = np.where(img[:, :, 3] > 10)
                if len(xs):
                    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                    h, w = img.shape[:2]
                    img = cv2.resize(img, (max(1, round(w * LOGO_SRC_H / h)), LOGO_SRC_H), interpolation=cv2.INTER_AREA)
                    _logo_src = img
                    try:
                        os.makedirs(os.path.dirname(cache), exist_ok=True)
                        cv2.imwrite(cache, img)
                    except (OSError, cv2.error):
                        pass
            del img
    return _logo_src if _logo_src is not False else None


def _logo(h, bg):
    """The logo composited onto `bg`, h px high (BGR, cached per size). None without the logo file."""
    key = (h, bg)
    if key not in _logo_cache:
        src = _load_logo()
        if src is None:
            _logo_cache[key] = None
        else:
            sh, sw = src.shape[:2]
            r = cv2.resize(src, (max(1, round(sw * h / sh)), h), interpolation=cv2.INTER_AREA)
            a = r[:, :, 3:4].astype(np.float32) / 255
            out = r[:, :, :3] * a + np.array(bg, np.float32) * (1 - a)
            _logo_cache.clear()
            _logo_cache[key] = out.astype(np.uint8)
    return _logo_cache[key]


def _render_data_wide(kin, info, pressed, W, H, events=None, download_pressed=False, game=None, now=None):
    """Full-screen data view: the driving game (header, state / speed / GAME TIMER, live accel, events this game,
    cornering, event log, SCORE). Drawn directly at the window size on a 1920x1080 grid, scaled to fit.
    Sets GAME_BTN and DOWNLOAD_BTN (window px); RESET is key r only here (RESET_BTN = none)."""
    global RESET_BTN, DOWNLOAD_BTN, GAME_BTN
    now = time.perf_counter() if now is None else now
    img = np.full((H, W, 3), BG, np.uint8)
    u = min(W / 1920, H / 1080)
    ox, oy = (W - 1920 * u) / 2, (H - 1080 * u) / 2

    def X(x):
        return int(round(ox + x * u))

    def Y(y):
        return int(round(oy + y * u))

    def T(text, x, y, s, col=TEXT, th=1, anchor="l"):
        put(img, text, (X(x), Y(y)), s * u, col, max(1, int(round(th * u))), anchor)

    def tw(text, s, th=1):  # text width in 1080p-grid units
        return cv2.getTextSize(text, FONT, s * u, max(1, int(round(th * u))))[0][0] / u

    def rect(x0, y0, x1, y1, col, fill=-1):
        cv2.rectangle(img, (X(x0), Y(y0)), (X(x1), Y(y1)), col, fill)

    def card(x, y, w, h, col=CARD, top=ACCENT):  # white card: soft shadow, light border, coloured top edge
        if THM["shadow"] is not None:
            rect(x + 2, y + 4, x + w + 2, y + h + 4, _mix(THM["shadow"], 0.5, BG))
            rect(x + 1, y + 2, x + w + 1, y + h + 2, THM["shadow"])
        rect(x, y, x + w, y + h, col)
        rect(x, y, x + w, y + h, CARD_EDGE, max(1, int(u)))
        if top is not None:
            rect(x, y, x + w, y + 4, top)

    def chip(text, x, y, col, s=0.6, anchor="l", w=None):  # filled label, y = text baseline; returns its width
        w = w or tw(text, s, 2) + 24
        x0 = x - w if anchor == "r" else x
        rect(x0, y - 34 * s - 6, x0 + w, y + 12 * s + 4, col)
        T(text, x0 + 12, y, s, THM["chip_text"].get(text, (20, 20, 20)), 2)
        return w

    def button(x0, y0, x1, y1, text, col, tcol=THM["button_text"], s=0.6):
        rect(x0, y0, x1, y1, col)
        T(text, (x0 + x1) / 2, (y0 + y1) / 2 + 11 * s / 0.55, s, tcol, 2, "c")
        return X(x0), Y(y0), X(x1) - X(x0), Y(y1) - Y(y0)

    def dot(x, y, r, col):
        cv2.circle(img, (X(x), Y(y)), max(2, int(r * u)), col, -1, AA)

    def hline(x0, x1, y):
        cv2.line(img, (X(x0), Y(y)), (X(x1), Y(y)), CARD_EDGE, max(1, int(u)))

    def bar(x0, x1, y0, y1, frac, col):
        rect(x0, y0, x1, y1, THM["bar_bg"])
        if frac > 0:
            rect(x0, y0, x0 + (x1 - x0) * min(1.0, frac), y1, col)

    imu = kin.imu if kin.sensor_ok else None
    live = imu is not None and events is not None
    seen = kin.pos_px is not None
    lvl_col = C.EVENT_COLORS
    acc_col, brk_col, cor_col = _type_color("ACCEL"), _type_color("BRAKE"), _type_color(CORNER)
    ongoing = events.ongoing if live else None
    corner = events.corner if live else None
    if live:
        accel, a_src = events.accel, "sensor"
    elif kin.source != IMU and seen:
        accel, a_src = kin.accel, "camera"
    else:
        accel, a_src = None, None
    a_side = live_accel(accel)[0]
    g_state = game.state(now) if game is not None else G.READY

    # ---- header: logo | DRIVING TEST, board, date; blue line below
    cv2.rectangle(img, (0, 0), (W, Y(90)), THM["header_bg"], -1)
    cv2.rectangle(img, (0, Y(90)), (W, Y(93)), ACCENT, -1)
    logo = _logo(max(8, int(54 * u)), THM["header_bg"])
    if logo is not None:
        lh, lw = logo.shape[:2]
        x0, y0 = X(40), Y(45) - lh // 2
        if x0 + lw <= W and y0 >= 0:
            img[y0:y0 + lh, x0:x0 + lw] = logo
    else:
        T("LOCATOR", 40, 62, 1.2, ACCENT, 3)
    T("DRIVING TEST", 1880, 48, 0.85, TEXT, 2, "r")
    T(f"{C.BOARD_NAME}   |   {datetime.now():%d %b %Y}", 1880, 76, 0.55, DIM, 1, "r")

    # ---- row 1: state (+ sensor / camera status) | speed (camera) | game timer
    r1, r1h = 110, 130
    if corner:
        state = "CORNERING"
    elif ongoing:
        state = "ACCELERATING" if ongoing.kind == "ACCEL" else "BRAKING"
    else:
        state = display_state(kin.state, accel)
    state_col = {"ACCELERATING": acc_col, "BRAKING": brk_col, "CORNERING": cor_col}.get(
        state, C.STATE_COLORS.get(state, DIM))
    card(40, r1, 660, r1h)
    dot(78, r1 + 52, 14, state_col)
    T(state, 104, r1 + 66, 1.2, TEXT, 3)
    if corner:
        w = chip(corner.level, 680, r1 + 64, lvl_col[corner.level], 0.7, "r")
        T(corner.direction, 665 - w, r1 + 64, 0.7, TEXT, 2, "r")
    elif ongoing:
        chip(ongoing.level, 680, r1 + 64, lvl_col[ongoing.level], 0.7, "r")
    if imu and events is not None and events.offset_warning:   # standing still but reading motion
        s_txt, s_col = "SENSOR OFFSET - re-zeroing", THM["bad"]
    elif imu:
        s_txt, s_col = f"SENSOR CONNECTED - {imu.rate:.0f}/s", THM["ok"]
    elif kin.source != IMU:
        s_txt, s_col = "CAMERA MODE - events need the sensor", DIM
    elif events is not None and events.disconnected:   # was connected: the reader keeps retrying
        s_txt, s_col = "RECONNECTING", THM["bad"]
    else:
        s_txt, s_col = "NOT CONNECTED", THM["bad"]
    dot(70, r1 + 103, 7, s_col)
    T(s_txt, 86, r1 + 110, 0.55, s_col, 2)
    T("camera: tracking" if seen else "marker lost", 680, r1 + 110, 0.55, DIM if seen else THM["bad"],
      1 if seen else 2, "r")

    card(720, r1, 380, r1h)
    T("SPEED  (camera)", 745, r1 + 42, 0.65, DIM)
    spd = f"{kin.speed:.1f}" if seen else "--"
    T(spd, 745, r1 + 104, 1.5, TEXT, 3)
    T("cm/s", 760 + tw(spd, 1.5, 3), r1 + 104, 0.7, DIM)

    over_now = g_state == G.OVERTIME
    card(1120, r1, 760, r1h, THM["over_bg"] if over_now else CARD, THM["over"] if over_now else ACCENT)
    n = game.number if game is not None else 0
    if g_state in (G.READY, G.ARMED):
        lab, lab_col, clock, c_col = "GAME TIMER", DIM, G.GameTimer(C.GAME_TIME_S).clock(0.0), TEXT
        if g_state == G.ARMED:
            lab, lab_col = f"ARMED - leave START to begin  |  Game #{n}", ACCENT
    else:
        clock, rem = game.clock(now), game.remaining(now)
        if g_state == G.RUNNING:
            lab, lab_col = f"GAME TIMER  -  Game #{n}", DIM
            c_col = THM["warn"] if rem <= C.GAME_WARN_S else ACCENT
        elif over_now:
            lab, lab_col, c_col = f"OVERTIME  -  Game #{n}", THM["over"], THM["over"]
        else:
            how = {G.BY_FINISH: "FINISHED - reached FINISH", G.BY_TIME: "TIME UP - overtime limit"}.get(
                game.end_reason, "ENDED - button")
            lab, lab_col = f"{how}  |  Game #{n}", THM["ok"] if game.end_reason == G.BY_FINISH else DIM
            c_col = THM["over"] if rem < 0 else TEXT
    T(lab, 1145, r1 + 42, 0.65, lab_col, 2 if over_now else 1)
    T(clock, 1145, r1 + 100, 1.6, c_col, 4)
    note = {G.READY: "press START GAME", G.ARMED: "waiting", G.RUNNING: "left", G.OVERTIME: "over time",
            G.FINISHED: f"final - {game.elapsed(now):.1f} s" if game is not None else ""}[g_state]
    T(note, 1165 + tw(clock, 1.6, 4), r1 + 100, 0.6, DIM)
    if g_state in (G.READY, G.ARMED):
        frac, b_col = 1.0, ACCENT
    elif over_now or (g_state == G.FINISHED and game.remaining(now) < 0):
        frac, b_col = 1.0, THM["over"]
    else:
        frac, b_col = game.remaining(now) / game.duration, c_col if g_state == G.RUNNING else DIM
    bar(1145, 1600, r1 + 112, r1 + 120, frac, b_col)
    active = g_state in (G.RUNNING, G.OVERTIME)
    b_txt = "END GAME  (g)" if active else ("CANCEL  (g)" if g_state == G.ARMED else "START GAME  (g)")
    GAME_BTN = button(1630, r1 + 26, 1855, r1 + 106, b_txt,
                      THM["over"] if active else (DIM if g_state == G.ARMED else ACCENT), s=0.62)

    # ---- row 2 left: live value (acceleration only; braking = the word, deadband = CRUISING / STOPPED),
    # level chip, peak / duration (acceleration only), two-sided bar
    r2, r2h = 260, 320
    card(40, r2, 660, r2h)
    T("ACCELERATION / BRAKING" + (f"  ({a_src})" if a_src else ""), 70, r2 + 40, 0.7, DIM)
    lab, lab_col, show_val = live_label(accel, not is_stationary(kin, imu))
    if accel is None:
        T("--", 70, r2 + 125, 2.6, DIM, 6)
    else:
        T(lab, 70, r2 + 125, 2.2, lab_col, 6)
        if show_val:
            T("cm/s2", 85 + tw(lab, 2.2, 6), r2 + 125, 0.8, DIM)
    if ongoing:
        w = chip(ongoing.level, 70, r2 + 175, lvl_col[ongoing.level], 0.6)
        if ongoing.kind == "ACCEL":   # braking: no live numbers (see the EVENT LOG)
            T(f"peak this event {ongoing.peak:.0f}   /   {ongoing.elapsed:.1f} s so far", 90 + w, r2 + 175, 0.6, TEXT)
    elif accel is not None:
        T("no event", 70, r2 + 175, 0.6, DIM)
    bx0, bx1, by0, by1 = 70, 670, r2 + 238, r2 + 266
    mid, half = (bx0 + bx1) / 2, (bx1 - bx0) / 2
    rect(bx0, by0, bx1, by1, THM["bar_bg"])
    for kind, side in (("BRAKE", -1), ("ACCEL", 1)):  # faint level zones from config; each side its own scale
        nn, m, h = _levels(kind)
        bm = _bar_end(side)
        hard_lo = min(h, bm * 0.95)   # braking HARD up to the cap: keep a visible end zone
        for lo, hi, lv in ((nn, m, "NORMAL"), (m, hard_lo, "MEDIUM"), (hard_lo, bm, "HARD")):
            xa, xb = mid + side * min(lo, bm) / bm * half, mid + side * min(hi, bm) / bm * half
            rect(min(xa, xb), by0, max(xa, xb), by1, _mix(lvl_col[lv], 0.22))
        for v in (nn, m, h):
            x = mid + side * min(v, bm) / bm * half
            cv2.line(img, (X(x), Y(by1)), (X(x), Y(by1 + 8)), DIM, max(1, int(u)))
            T(f"{v:g}", x, by1 + 28, 0.5, DIM, 1, "c")
    if a_side:   # (empty inside the deadband)
        end = mid + max(-1.0, min(1.0, accel / _bar_end(a_side))) * half
        rect(min(mid, end), by0 + 7, max(mid, end), by1 - 7, _side_color(a_side))
    cv2.line(img, (X(mid), Y(by0 - 10)), (X(mid), Y(by1 + 10)), TEXT, max(1, int(2 * u)))
    T("BRAKE", bx0, by0 - 14, 0.65, brk_col, 2)
    T("0", mid, by0 - 16, 0.65, DIM, 1, "c")
    T("ACCEL", bx1, by0 - 14, 0.65, acc_col, 2, "r")

    # ---- row 2 middle: events this game (ACCEL | BRAKE x Normal / Medium / Hard, Total)
    card(720, r2, 380, r2h)
    T("EVENTS THIS GAME", 745, r2 + 40, 0.7, DIM)
    T("ACCEL", 960, r2 + 82, 0.6, acc_col, 2, "r")
    T("BRAKE", 1075, r2 + 82, 0.6, brk_col, 2, "r")
    hline(745, 1075, r2 + 96)
    cnt = (lambda k, lv=None: events.count(k, lv)) if events is not None else (lambda k, lv=None: 0)
    for i, lv in enumerate(("NORMAL", "MEDIUM", "HARD")):
        y = r2 + 138 + i * 42
        dot(757, y - 10, 9, lvl_col[lv])
        T(lv.capitalize(), 778, y, 0.7, TEXT)
        for kind, x in (("ACCEL", 960), ("BRAKE", 1075)):
            nv = cnt(kind, lv)
            T(str(nv), x, y + 2, 1.0, _type_color(kind) if nv else FAINT, 2, "r")
    hline(745, 1075, r2 + 240)
    T("Total", 778, r2 + 288, 0.75, TEXT, 2)
    for kind, x in (("ACCEL", 960), ("BRAKE", 1075)):
        nv = cnt(kind)
        T(str(nv), x, r2 + 291, 1.3, _type_color(kind) if nv else FAINT, 3, "r")

    # ---- row 2 right: cornering (live arrow | counts LEFT / RIGHT | last corner)
    card(1120, r2, 760, r2h)
    T("CORNERING", 1145, r2 + 40, 0.7, DIM)
    off = _mix(FAINT, 0.6)
    ay = r2 + 112
    for side, cx in ((-1, 1215), (1, 1385)):  # big arrows, the one of the ongoing corner lit
        on = corner is not None and (corner.direction == LEFT) == (side < 0)
        col = lvl_col[corner.level] if on else off
        L, sh, hh, hl = 70, 17, 48, 60  # half length, half shaft, half head height, head length
        tip, base = cx + side * L, cx + side * (L - hl)
        pts = [(cx - side * L, ay - sh), (base, ay - sh), (base, ay - hh), (tip, ay),
               (base, ay + hh), (base, ay + sh), (cx - side * L, ay + sh)]
        cv2.fillPoly(img, [np.array([(X(x), Y(y)) for x, y in pts], np.int32)], col, AA)
    if corner:
        txt = f"{corner.direction} {corner.angle:.0f} deg"
        T(txt, 1145, r2 + 200, 0.95, TEXT, 2)
        chip(corner.level, 1160 + tw(txt, 0.95, 2), r2 + 198, lvl_col[corner.level], 0.6)
        T(f"peak {corner.peak:.0f} cm/s2   /   {corner.elapsed:.1f} s", 1145, r2 + 236, 0.62, TEXT)
    else:
        T("not cornering" if live else "needs the MPU-6050", 1145, r2 + 200, 0.85, DIM, 2)
    cx0, cl, cr = 1505, 1735, 1855
    T("LEFT", cl, r2 + 82, 0.6, cor_col, 2, "r")
    T("RIGHT", cr, r2 + 82, 0.6, cor_col, 2, "r")
    hline(cx0, cr, r2 + 96)
    ccnt = (lambda lv=None, d=None: events.corner_count(lv, d)) if events is not None else (lambda lv=None, d=None: 0)
    for i, lv in enumerate(("MEDIUM", "HARD")):
        y = r2 + 136 + i * 40
        dot(cx0 + 12, y - 10, 9, lvl_col[lv])
        T(lv.capitalize(), cx0 + 33, y, 0.7, TEXT)
        for d, x in (("LEFT", cl), ("RIGHT", cr)):
            nv = ccnt(lv, d)
            T(str(nv), x, y + 2, 1.0, cor_col if nv else FAINT, 2, "r")
    hline(cx0, cr, r2 + 192)
    T("Total", cx0 + 33, r2 + 228, 0.75, TEXT, 2)
    for d, x in (("LEFT", cl), ("RIGHT", cr)):
        nv = ccnt(None, d)
        T(str(nv), x, r2 + 231, 1.2, cor_col if nv else FAINT, 3, "r")
    hline(1145, 1855, r2 + 258)
    T("LAST CORNER", 1145, r2 + 298, 0.6, DIM)
    lc = events.last_corner if events is not None else None
    if lc:
        T(f"{lc.start}     {lc.direction} {lc.angle:.0f} deg     {lc.duration:.1f} s", 1320, r2 + 298, 0.7, TEXT, 2)
        chip(lc.level, 1855, r2 + 296, lvl_col[lc.level], 0.6, "r")
    else:
        T("none yet", 1320, r2 + 298, 0.7, DIM)

    # ---- row 3: this game's event log, newest first; DOWNLOAD CSV top right
    r3 = 600
    lx0, lx1 = 40, 940
    card(lx0, r3, lx1 - lx0, 460)
    title = "EVENT LOG  -  this game"
    T(title, 70, r3 + 45, 0.7, DIM)
    dl_lab = "DOWNLOAD CSV  (d)"
    dw = tw(dl_lab, 0.55, 2) + 40
    dx0, dx1, dy0, dy1 = lx1 - 20 - dw, lx1 - 20, r3 + 17, r3 + 61
    can_export = events is not None and bool(events.run_events)
    if can_export:
        DOWNLOAD_BTN = button(dx0, dy0, dx1, dy1, dl_lab, THM["accent_dark"] if download_pressed else ACCENT, s=0.55)
    else:   # no events yet: dimmed, not clickable
        button(dx0, dy0, dx1, dy1, dl_lab, THM["disabled_bg"], THM["disabled_text"], s=0.55)
        DOWNLOAD_BTN = (0, 0, 0, 0)
    reason = events.pause_reason if events is not None else None
    room = dx0 - 20 - (70 + tw(title, 0.7) + 25)   # space between the title and the button
    if reason:   # why no new rows come
        txt = f"paused - {reason}"
        T(txt, dx0 - 20, r3 + 45, min(0.62, 0.62 * room / tw(txt, 0.62, 2)), THM["bad"], 2, "r")
    else:
        T("newest first", dx0 - 20, r3 + 45, 0.55, DIM, 1, "r")
    cx_time, cx_event, cx_level, cx_peak, cx_dur = 70, 225, 545, 690, 815
    for x, lab in ((cx_time, "TIME"), (cx_event, "EVENT"), (cx_level, "LEVEL"), (cx_peak, "PEAK"),
                   (cx_dur, "DURATION")):
        T(lab, x, r3 + 90, 0.55, DIM)
    hline(lx0 + 20, lx1 - 20, r3 + 106)
    row0, step, bottom = r3 + 146, 40, r3 + 440
    rows = int((bottom - row0) / step) + 1  # as many as fit
    log = log_rows(events, rows) if live or events is not None and events.events else []
    if not log:
        if g_state == G.READY:
            empty = "press START GAME (g) - events count from the start"
        elif live:
            empty = "no events in this game" if g_state == G.FINISHED else "no events yet"
        else:
            empty = "no sensor data - events need the MPU-6050"
        T(empty, 70, row0 + 8, 0.75, DIM)
    newest = next((i for i, r in enumerate(log) if not r.ongoing), None)
    for i, r in enumerate(log):
        y = row0 + i * step
        k = 0.55 if r.ongoing else 1.0      # in progress: dimmed
        type_col = _mix(_type_color(r.kind), k)
        if r.ongoing:
            rect(lx0 + 10, y - 28, lx1 - 10, y + 12, THM["row_ongoing"])
            rect(lx0 + 10, y - 28, lx0 + 16, y + 12, type_col)
        elif i == newest:  # newest finished: highlighted
            rect(lx0 + 10, y - 28, lx1 - 10, y + 12, THM["row_new"])
            rect(lx0 + 10, y - 28, lx0 + 16, y + 12, type_col)
        elif i % 2:
            rect(lx0 + 10, y - 28, lx1 - 10, y + 12, THM["row_alt"])
        bold = 2 if i == newest else 1
        txt_col = _mix(TEXT, k)
        T(r.start, cx_time, y, 0.7, txt_col, bold)
        T(r.label, cx_event, y, 0.7, type_col, 2)
        if r.ongoing:
            T("in progress", cx_event + tw(r.label, 0.7, 2) + 15, y, 0.55, DIM)
        chip(r.level, cx_level, y, _mix(lvl_col[r.level], k), 0.55, w=tw("MEDIUM", 0.55, 2) + 24)
        T(f"{r.peak:.0f}", cx_peak, y, 0.7, txt_col, 2)
        T(f"{r.duration:.1f} s" + ("..." if r.ongoing else ""), cx_dur, y, 0.7, txt_col, bold)

    # ---- row 3 middle: THRESHOLDS (read-only, from config.py)
    tx0, tx1 = 960, 1290
    card(tx0, r3, tx1 - tx0, 460)
    T("THRESHOLDS", tx0 + 25, r3 + 45, 0.7, DIM)
    T("level starts at (cm/s2)", tx0 + 25, r3 + 78, 0.5, DIM)
    table, notes = threshold_rows()
    cols = ((tx0 + 150, "ACCEL", acc_col), (tx0 + 222, "BRAKE", brk_col), (tx0 + 305, "CORNER", cor_col))
    for x, lab, col in cols:
        T(lab, x, r3 + 122, 0.46, col, 2, "r")
    hline(tx0 + 20, tx1 - 20, r3 + 136)
    for i, (lv, *vals) in enumerate(table):
        y = r3 + 176 + i * 42
        dot(tx0 + 33, y - 8, 7, lvl_col[lv])
        T(lv.capitalize(), tx0 + 48, y, 0.52, TEXT)
        for (x, _, _), v in zip(cols, vals):
            T(v, x, y, 0.62, DIM if v == "-" else TEXT, 2, "r")
    hline(tx0 + 20, tx1 - 20, r3 + 290)
    for i, (lab, v) in enumerate(notes):
        y = r3 + 328 + i * 34
        T(lab, tx0 + 25, y, 0.52, DIM)
        T(v, tx1 - 25, y, 0.55, TEXT, 2, "r")

    # ---- row 3 right: SCORE out of 100 (live during the game, frozen after END GAME)
    sx0, sx1 = 1310, 1880
    card(sx0, r3, sx1 - sx0, 460)
    T("SCORE", sx0 + 25, r3 + 45, 0.7, DIM)
    sc = S.for_game(game, events, now)
    if n:
        T(f"Game #{n}  -  " + ("final" if g_state == G.FINISHED else "live"), sx1 - 25, r3 + 45, 0.6,
          TEXT if g_state == G.FINISHED else ACCENT, 2, "r")
    total = "--" if sc is None or sc.total is None else str(sc.total)
    T(total, sx0 + 25, r3 + 135, 2.4, ACCENT if total != "--" else FAINT, 6)
    T(f"/ {sum(C.SCORE_POINTS.values())}", sx0 + 45 + tw(total, 2.4, 6), r3 + 135, 0.95, DIM, 2)
    if sc is None:
        T("start a game (g)", sx1 - 25, r3 + 135, 0.6, DIM, 1, "r")
    elif sc.total is None:
        T("sensor needed", sx1 - 25, r3 + 135, 0.6, THM["bad"], 2, "r")
    cat_col = {"braking": brk_col, "acceleration": acc_col, "cornering": cor_col, "time": ACCENT}
    cats = sc.categories if sc is not None else [S.Category(k, nm, None, C.SCORE_POINTS[k], None, "")
                                                 for k, nm, _ in S.CATEGORIES]
    for i, c in enumerate(cats):
        y = r3 + 182 + i * 70
        T(c.name, sx0 + 25, y, 0.62, TEXT, 2)
        T(f"{'--' if c.kept is None else c.kept} / {c.available}", sx1 - 25, y, 0.62, TEXT, 2, "r")
        bar(sx0 + 25, sx1 - 25, y + 10, y + 22, 0 if c.kept is None else c.kept / c.available, cat_col[c.key])
        T(S.detail_text(c) if sc is not None else "", sx0 + 25, y + 42, 0.5, THM["bad"] if c.lost else DIM)

    RESET_BTN = (0, 0, 0, 0)   # RESET: key r only on this view
    return img


def _draw_toast(img, toast):
    """Message bar at the bottom of the data view (DOWNLOAD CSV result). toast = (text, ok):
    ok True = green, False = red, None = neutral."""
    if not toast:
        return
    text, ok = toast
    H, W = img.shape[:2]
    col = {True: _type_color("ACCEL"), False: _type_color("BRAKE")}.get(ok, TEXT)
    s = max(0.45, 0.8 * min(W / 1920, H / 1080))
    th = 2 if s >= 0.6 else 1
    (tw_, th_), _ = cv2.getTextSize(text, FONT, s, th)
    if tw_ > W - 60:   # long path: shrink to fit
        s *= (W - 60) / tw_
        (tw_, th_), _ = cv2.getTextSize(text, FONT, s, th)
    pad = max(8, int(th_ * 0.8))
    x0, x1 = (W - tw_) // 2 - pad, (W + tw_) // 2 + pad
    y1 = H - max(10, H // 40)
    y0 = y1 - th_ - 2 * pad
    roi = img[max(0, y0):y1, max(0, x0):x1]
    roi[:] = cv2.addWeighted(np.full_like(roi, CARD), 0.95, roi, 0.05, 0)
    cv2.rectangle(img, (x0, y0), (x1, y1), col, max(1, th), AA)
    put(img, text, ((W - tw_) // 2, y1 - pad), s, col, th)


def render_data(kin, info=None, reset_pressed=False, size=None, events=None, download_pressed=False, toast=None,
                game=None, now=None):
    """The telemetry on its own (full-screen data view / separate Data window). Wide windows get the
    full-screen events layout (with DOWNLOAD CSV); narrow ones get the compact panel scaled to fit.
    Sets RESET_BTN / DOWNLOAD_BTN (window px). events: fusion/events.EventDetector (None = no event data).
    toast: (text, ok) shown at the bottom (DOWNLOAD CSV result), None = nothing.
    game: fusion/game.GameTimer (None = no game yet), now: time.perf_counter() (default: now)."""
    global RESET_BTN, DOWNLOAD_BTN, GAME_BTN
    W, H = tuple(size or (int(PW * 1.5), int(PH * 1.5)))
    if W >= 1.25 * H and W >= 800:
        img = _render_data_wide(kin, info, reset_pressed, W, H, events, download_pressed, game, now)
        _draw_toast(img, toast)
        return img
    DOWNLOAD_BTN = GAME_BTN = (0, 0, 0, 0)   # compact panel: keys d / g only
    panel, (bx, by, bw, bh) = _panel(kin, info, reset_pressed)
    s = min(W / PW, H / PH)
    pw, ph = max(1, int(PW * s)), max(1, int(PH * s))
    img = np.full((H, W, 3), PANEL_BG, np.uint8)
    x0, y0 = (W - pw) // 2, (H - ph) // 2
    img[y0:y0 + ph, x0:x0 + pw] = cv2.resize(panel, (pw, ph),
                                             interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    RESET_BTN = (x0 + int(bx * s), y0 + int(by * s), int(bw * s), int(bh * s))
    _draw_toast(img, toast)
    return img


def render(kin, track=None, info=None, trail_px=(), frame_size=(1280, 720), reset_pressed=False, size=None,
           popup=None):
    """Full-screen map + small telemetry panel bottom-right. Sets RESET_BTN (screen px)."""
    global RESET_BTN, DOWNLOAD_BTN, GAME_BTN
    DOWNLOAD_BTN = GAME_BTN = (0, 0, 0, 0)   # no event log / game timer here
    size = tuple(size or C.DASHBOARD_SIZE)
    img = render_map(kin, track, info, trail_px, frame_size, size, popup)
    W, H = size
    ui = max(0.6, min(2.0, H / 1080))
    panel, (bx, by, bw, bh) = _panel(kin, info, reset_pressed)
    pw, ph = int(PW * ui), int(PH * ui)
    if (pw, ph) != (PW, PH):
        panel = cv2.resize(panel, (pw, ph), interpolation=cv2.INTER_AREA if ui < 1 else cv2.INTER_LINEAR)
    m = int(20 * ui)
    x0, y0 = W - pw - m, H - ph - m
    if x0 >= 0 and y0 >= 0:
        roi = img[y0:y0 + ph, x0:x0 + pw]
        roi[:] = cv2.addWeighted(panel, 0.9, roi, 0.1, 0)
        cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (80, 80, 80), 1)
        RESET_BTN = (x0 + int(bx * ui), y0 + int(by * ui), int(bw * ui), int(bh * ui))
    return img


def write_previews(out_dir=".", docs=True):
    """Synthetic frames, no camera / sensor: dashboard_preview.png, map_preview.png and data_preview.png (a game in
    OVERTIME at -0:04 with 2 normal + 1 medium braking, 2 normal + 1 medium acceleration, 2 hard corners -> 57 / 100,
    and an acceleration in progress). docs=True also refreshes docs/ui_mockup_events.png. Returns the data view."""
    from collections import deque
    from events import EventDetector
    from imu_state import ImuState
    from kinematics import Kinematics
    from track import Track

    C.MARKER_SIZE_CM = 8.0
    track = Track([(200, 150), (1000, 150), (1000, 550), (200, 550)], closed=True, frame_size=(1280, 720))
    kin = Kinematics()
    trail = deque(maxlen=C.TRAIL_MAX)
    t, x, v = 0.0, 200.0, 0.0
    side = 80.0  # 8 cm -> 0.1 cm/px
    info = None
    while t < 2.3:
        a = 400 if t < 1.0 else (0 if t < 1.9 else -400)  # px/s^2: accelerate, cruise, brake
        v = max(0.0, v + a * 1 / 30)
        x = min(x + v / 30, 1000)
        y = 150 + (130 if t > 1.5 else 0)  # drift ~13 cm off the line
        kin.update(t, x, y, side)
        trail.append((x, y))
        info = track.project((x, y), kin.scale)
        t += 1 / 30
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, "dashboard_preview.png"), render(kin, track, info, trail))
    cv2.imwrite(os.path.join(out_dir, "map_preview.png"), render_map(kin, track, info, trail))

    imu, ev, game = ImuState(), EventDetector(), G.GameTimer()
    game.start(1000.0)   # fake perf_counter clock
    game.sensor = True
    ev.start_game()
    # (s, forward m/s^2, turn rate deg/s (+ = left), sideways m/s^2)
    profile = [(0.4, 0.0, 0, 0.0), (0.8, -0.6, 0, 0.0), (0.6, 0.0, 0, 0.0), (0.8, 0.3, 0, 0.0),
               (0.6, 0.0, 0, 0.0), (1.2, 0.0, 70, 1.3), (0.6, 0.0, 0, 0.0), (0.8, -1.2, 0, 0.0),
               (0.6, 0.0, 0, 0.0), (0.8, 0.7, 0, 0.0), (0.6, 0.0, 0, 0.0), (0.04, 5.0, 0, 0.0),
               (0.6, 0.0, 0, 0.0), (0.8, -0.6, 0, 0.0), (0.6, 0.0, 0, 0.0), (1.2, 0.0, -75, -1.35),
               (0.6, 0.0, 0, 0.0), (0.8, 0.3, 0, 0.0), (0.6, 0.0, 0, 0.0), (0.6, 0.65, 0, 0.0)]
    ti, wall0 = 0.0, time.time() - 20
    for secs, a, yaw, sd in profile:
        for _ in range(int(secs * 50)):  # 50 readings/s
            imu.update(ti, a, yaw, sd)
            ev.update(ti, imu.accel, imu.raw, wall0 + ti, yaw_rate=imu.yaw_rate, side=imu.side,
                      side_raw=imu.side_raw)
            ti += 0.02
    kin.imu, kin.sensor_ok, kin.source = imu, True, IMU
    data = render_data(kin, info, False, (1920, 1080), ev, game=game, now=1034.3)
    cv2.imwrite(os.path.join(out_dir, "data_preview.png"), data)
    if docs:
        d = os.path.join(C._ROOT, "docs")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, "ui_mockup_events.png"), data)
    return data


if __name__ == "__main__":
    write_previews()
    print("wrote dashboard_preview.png, map_preview.png, data_preview.png, docs/ui_mockup_events.png")
