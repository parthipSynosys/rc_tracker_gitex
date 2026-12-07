"""FOLLOW LINE screen (header switch / key l): the car follows the line on its own - a demo while no customer is
driving, so there is no acceleration / braking / cornering and no sensor data here (camera only).

Left: the map with the route and the car; the checkpoints are hidden - when the car reaches one, a bubble pops up
there and a toast at the bottom. Right: a vehicle card (driver, status, geozone, last update, address, odometer,
trip figures). Drawn on the same 1600 x 900 grid as ui/combined.py; sets dashboard.FOLLOW_BTN.

    python ui/follow.py        writes follow_preview.png from fake data (no camera)
"""
import math
import time
from datetime import datetime

import cv2
import numpy as np

if __name__ == "__main__":   # run directly: make the project modules importable
    import os as _os
    import sys as _sys
    _r = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor"):
        _sys.path.insert(0, _os.path.join(_r, _sub))

import config as C
import combined as CB
import dashboard as D
from combined import AA, AMBER, BG, CARD, CARD_EDGE, DIM, FONT, GREEN, INSET, LABEL, RED, TEXT, _Grid

MAP_BOX = (27, 107, 1125, 870)
VCARD = (1145, 107, 1574, 870)      # vehicle card (whole right column)
TX0, TX1 = 1169, 1550               # text column inside the card
ACT_Y0, ACT_ROW, ACT_ROWS = 580, 70, 4   # activity list: first row top, row pitch, rows shown
SKIN, HAIR, SHIRT, TIE, AVATAR_BG = (160, 195, 240), (30, 45, 80), (245, 245, 245), (50, 50, 220), (235, 150, 50)
_chrome_cache = {}


# ------------------------------------------------------------------ small helpers
def _fit(g, text, s, th, maxw):
    """Font scale <= s so that `text` fits in maxw grid units."""
    w = g.tw(text, s, th)
    return s if w <= maxw else s * maxw / w


def _wrap(g, text, s, maxw):
    lines, cur = [], ""
    for word in text.split():
        t = (cur + " " + word).strip()
        if cur and g.tw(t, s) > maxw:
            lines.append(cur)
            cur = word
        else:
            cur = t
    return lines + ([cur] if cur else [])


def _ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def _check(img, c, r, col, th):
    """Tick mark inside a circle of radius r at c (px)."""
    pts = np.array([(c[0] - r * 0.42, c[1] + r * 0.02), (c[0] - r * 0.1, c[1] + r * 0.34),
                    (c[0] + r * 0.45, c[1] - r * 0.3)], np.int32)
    cv2.polylines(img, [pts], False, col, th, AA)


# ------------------------------------------------------------------ icons (grid coords)
def _engine_icon(g, cx, cy, col):
    img = g.img
    cv2.rectangle(img, g.P(cx - 9, cy - 5), g.P(cx + 7, cy + 8), col, -1)
    cv2.rectangle(img, g.P(cx - 5, cy - 10), g.P(cx + 3, cy - 5), col, -1)
    cv2.rectangle(img, g.P(cx - 8, cy - 13), g.P(cx + 6, cy - 10), col, -1)
    cv2.rectangle(img, g.P(cx - 14, cy - 1), g.P(cx - 9, cy + 4), col, -1)
    D._poly(img, [g.P(cx + 7, cy - 2), g.P(cx + 13, cy - 7), g.P(cx + 13, cy + 9), g.P(cx + 7, cy + 4)], col)


def _gps_icon(g, cx, cy, col):
    img, u = g.img, g.u
    cv2.circle(img, g.P(cx, cy), int(10 * u), col, max(1, int(2.5 * u)), AA)
    cv2.circle(img, g.P(cx, cy), max(2, int(4 * u)), col, -1, AA)
    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        cv2.line(img, g.P(cx + dx * 10, cy + dy * 10), g.P(cx + dx * 15, cy + dy * 15), col, max(1, int(2.5 * u)), AA)


def _gauge_icon(g, cx, cy, col):
    img, u = g.img, g.u
    r = int(12 * u)
    cv2.ellipse(img, g.P(cx, cy + 5), (r, r), 0, 180, 360, col, max(1, int(2.5 * u)), AA)
    a = math.radians(-55)
    cv2.line(img, g.P(cx, cy + 5), g.P(cx + math.cos(a) * 9, cy + 5 + math.sin(a) * 9), col, max(1, int(2.5 * u)), AA)
    cv2.circle(img, g.P(cx, cy + 5), max(1, int(2.5 * u)), col, -1, AA)


def _avatar(g, cx, cy, r):
    """Driver avatar (head, hair, white shirt, red tie) in a blue disc of radius r (grid units)."""
    n = max(8, int(2 * r * g.u))
    x0, y0 = g.P(cx - r, cy - r)
    H, W = g.img.shape[:2]
    if x0 < 0 or y0 < 0 or x0 + n > W or y0 + n > H:
        return
    k = n / 76.0
    t = np.full((n, n, 3), AVATAR_BG, np.uint8)

    def p(x, y):
        return int(x * k), int(y * k)
    cv2.ellipse(t, p(38, 86), (int(31 * k), int(26 * k)), 0, 0, 360, SHIRT, -1, AA)
    cv2.rectangle(t, p(33, 46), p(43, 62), SKIN, -1)
    D._poly(t, [p(32, 60), p(38, 66), p(44, 60), p(38, 63)], SKIN)
    D._poly(t, [p(36, 64), p(40, 64), p(42, 78), p(38, 84), p(34, 78)], TIE)
    cv2.circle(t, p(38, 36), int(13 * k), SKIN, -1, AA)
    cv2.ellipse(t, p(38, 31), (int(14 * k), int(10 * k)), 0, 180, 360, HAIR, -1, AA)
    cv2.ellipse(t, p(31, 29), (int(7 * k), int(4 * k)), 20, 0, 360, HAIR, -1, AA)
    m = np.zeros((n, n), np.uint8)
    cv2.circle(m, (n // 2, n // 2), n // 2 - 1, 255, -1, AA)
    a = (m.astype(np.float32) / 255)[:, :, None]
    roi = g.img[y0:y0 + n, x0:x0 + n]
    roi[:] = (roi * (1 - a) + t * a).astype(np.uint8)


# ------------------------------------------------------------------ static parts
def _chrome(W, H):
    """Background, header, cards and their captions, avatar (cached per size). Returns (image, header pill end x)."""
    key = (W, H)
    if key in _chrome_cache:
        return _chrome_cache[key]
    img = np.full((H, W, 3), BG, np.uint8)
    g = _Grid(img)
    lx1 = CB._header(img, g, C.FOLLOW_TITLE, C.FOLLOW_SUBTITLE)
    g.card(*VCARD)
    title = f"{C.FOLLOW_DRIVER} | {C.FOLLOW_VEHICLE}"
    g.T(title, TX0, 154, _fit(g, title, 0.8, 2, TX1 - TX0), TEXT, 2)
    for i, lab in enumerate(("Status", "Geozone", "Last Update")):
        y = 200 + i * 38
        g.T(lab, TX0, y, 0.56, LABEL)
        g.T(":", 1292, y, 0.56, LABEL)
    cv2.line(img, g.P(TX0, 300), g.P(TX1, 300), CARD_EDGE, max(1, int(g.u)), AA)
    for i, line in enumerate(_wrap(g, C.FOLLOW_ADDRESS, 0.52, TX1 - TX0)[:2]):
        g.T(line, TX0, 332 + i * 26, 0.52, LABEL)
    g.rrect(TX0, 406, 1432, 462, 10, INSET, edge=(70, 50, 36))       # engine | gps | odometer
    for x in (1225, 1281):
        cv2.line(img, g.P(x, 418), g.P(x, 450), (80, 58, 42), max(1, int(g.u)), AA)
    g.rrect(1446, 384, TX1, 486, 12, (245, 240, 236), edge=CARD_EDGE)  # avatar box
    _avatar(g, 1498, 435, 42)
    cv2.line(img, g.P(TX0, 508), g.P(TX1, 508), CARD_EDGE, max(1, int(g.u)), AA)
    g.label("ACTIVITY", TX0, 556, 0.5)
    if len(_chrome_cache) > 8:
        _chrome_cache.clear()
    _chrome_cache[key] = (img, lx1)
    return img, lx1


# ------------------------------------------------------------------ map: bubble at the reached checkpoint
def _bubble(m, c, cp, n, age, u):
    """Info bubble over the reached checkpoint (map px), pops in and fades out."""
    life = C.FOLLOW_POPUP_S
    if age < 0 or age > life:
        return
    sc = 0.75 + 0.25 * _ease(age / 0.25)
    alpha = min(1.0, (life - age) / 0.4)
    H, W = m.shape[:2]
    s1, s2, th1, th2 = 0.62 * u * sc, 0.44 * u * sc, max(1, int(2 * u)), max(1, int(u))
    sub = f"{C.FOLLOW_VEHICLE} . {cp.reached_at:%H:%M:%S} . stop {cp.index + 1}/{n}"
    w1 = cv2.getTextSize(cp.message, FONT, s1, th1)[0][0]
    w2 = CB._rich_w(sub, s2, th2)
    ic = 30 * u * sc
    bw, bh = max(w1, w2) + ic + 40 * u * sc, 70 * u * sc
    x0 = min(max(8 * u, c[0] - bw / 2), W - bw - 8 * u)
    above = c[1] - 34 * u - bh > 8 * u
    y0 = c[1] - 34 * u - bh if above else c[1] + 50 * u
    over = m.copy()
    tip = [(c[0] - 10 * u, y0 + bh - 1), (c[0] + 10 * u, y0 + bh - 1), (c[0], y0 + bh + 12 * u)] if above else \
          [(c[0] - 10 * u, y0 + 1), (c[0] + 10 * u, y0 + 1), (c[0], y0 - 12 * u)]
    CB._rrect(over, x0 + 3 * u, y0 + 5 * u, x0 + bw + 3 * u, y0 + bh + 5 * u, 12 * u, (15, 10, 6))
    CB._rrect(over, x0, y0, x0 + bw, y0 + bh, 12 * u, CARD, edge=GREEN, th=max(1, int(2 * u)))
    D._poly(over, tip, GREEN)
    cc = (x0 + 18 * u * sc + ic / 2, y0 + bh / 2)
    cv2.circle(over, D._ipt(cc), int(ic / 2), GREEN, -1, AA)
    _check(over, cc, ic / 2, (255, 255, 255), max(2, int(3 * u)))
    tx = x0 + 28 * u * sc + ic
    D.put(over, cp.message, (tx, y0 + bh * 0.47), s1, TEXT, th1)
    CB._rich(over, sub, (tx, y0 + bh * 0.8), s2, LABEL, th2)
    m[:] = cv2.addWeighted(over, alpha, m, 1 - alpha, 0)


def _toast(g, cp, n, age):
    """Toast at the bottom of the map: slides up, then fades out."""
    life = C.FOLLOW_TOAST_S
    if age < 0 or age > life:
        return
    img, u = g.img, g.u
    alpha = min(1.0, (life - age) / 0.4)
    dy = (1 - _ease(age / 0.3)) * 40
    head = f"CHECKPOINT {cp.index + 1} OF {n} REACHED"
    head_w = sum(g.tw(ch, 0.42, 1) + 1.2 for ch in head)   # letter-spaced, like g.label()
    w = max(g.tw(cp.message, 0.66, 2), head_w) + 110
    cx = (MAP_BOX[0] + MAP_BOX[2]) / 2
    x0, x1, y1 = cx - w / 2, cx + w / 2, MAP_BOX[3] - 24 + dy
    y0 = y1 - 72
    over = img.copy()
    og = _Grid(over)
    og.rrect(x0 + 3, y0 + 6, x1 + 3, y1 + 6, 14, (15, 10, 6))
    og.rrect(x0, y0, x1, y1, 14, CARD, edge=CARD_EDGE)
    og.rrect(x0, y0, x0 + 8, y1, 4, GREEN)
    cv2.circle(over, og.P(x0 + 46, (y0 + y1) / 2), int(19 * u), GREEN, -1, AA)
    _check(over, og.P(x0 + 46, (y0 + y1) / 2), 19 * u, (255, 255, 255), max(2, int(3 * u)))
    og.label(head, x0 + 80, y0 + 28, 0.42, GREEN, 1, 1.2)
    og.T(cp.message, x0 + 80, y0 + 57, 0.66, TEXT, 2)
    img[:] = cv2.addWeighted(over, alpha, img, 1 - alpha, 0)


# ------------------------------------------------------------------ the whole screen
def render_follow(kin, track=None, info=None, frame_size=(1280, 720), size=None, follow=None, now=None, event=None):
    """FOLLOW LINE screen at `size` (default DASHBOARD_SIZE). follow: FollowLine, now: time.perf_counter(),
    event: (Checkpoint, perf_counter() when it was reached) of the latest checkpoint, or None.
    Sets dashboard.FOLLOW_BTN; START / RESET / CSV are not on this screen."""
    from followline import FollowLine
    now = time.perf_counter() if now is None else now
    follow = follow if follow is not None else FollowLine(track)
    W, H = tuple(size or C.DASHBOARD_SIZE)
    base, lx1 = _chrome(W, H)
    img = base.copy()
    g = _Grid(img)
    u, T = g.u, g.T
    D.GAME_BTN = D.DOWNLOAD_BTN = D.RESET_BTN = (0, 0, 0, 0)
    seen = kin.pos_px is not None
    moving = seen and kin.speed > C.STOP_SPEED + C.STOP_HYST
    n = len(follow.points)

    # ---- header: the switch (on) only
    CB.follow_switch(g, lx1 - 22, True)

    # ---- map: checkpoints hidden, a bubble pops up where the car reached one
    def draw_map(msize):
        m = CB._map_card(kin, track, info, (), frame_size, msize, None, None, now, None, u, status="autopilot")
        if event is not None and event[0].reached_at is not None:
            to_screen, _ = D._projector(frame_size, msize)
            _bubble(m, to_screen(event[0].px), event[0], n, now - event[1], u)
        return m
    CB.paste_map(g, MAP_BOX, draw_map)

    # ---- vehicle card
    if not seen:
        stat, scol = "Signal lost", RED
    elif moving:
        stat, scol = f"Moving . {kin.speed:.0f} cm/s", GREEN
    else:
        since = follow.idle_since or datetime.now()
        stat, scol = f"Idling from {since:%H:%M:%S}", AMBER
    zone = follow.zone(kin.pos_px, kin.scale)
    rows = ((stat, scol), (f"{zone.label.title()} zone" if zone else "Not in Geozone", TEXT if zone else LABEL),
            (f"{follow.last_seen:%d/%m/%Y %H:%M:%S}" if follow.last_seen else "--", TEXT))
    for i, (val, col) in enumerate(rows):
        s = _fit(g, val.replace(" . ", "  "), 0.56, 1, TX1 - 1306)
        CB._rich(img, val, (g.X(1306), g.Y(200 + i * 38)), s * u, col, max(1, int(u)))
    _engine_icon(g, 1197, 436, AMBER if moving else DIM)
    _gps_icon(g, 1253, 435, GREEN if seen else DIM)
    _gauge_icon(g, 1302, 432, LABEL)
    odo = f"{kin.distance / 100.0:.1f} m"
    T(odo, 1422, 446, _fit(g, odo, 0.68, 2, 100), TEXT, 2, "r")

    # ---- activity: one row per checkpoint reached, newest on top (the newest glows green while its toast shows)
    entries = list(follow.log)[::-1][:ACT_ROWS]
    if not entries:
        T("Checkpoint updates appear here", TX0, ACT_Y0 + 30, 0.52, DIM)
    fresh = event is not None and 0 <= now - event[1] <= C.FOLLOW_TOAST_S
    for i, (when, cp) in enumerate(entries):
        y0 = ACT_Y0 + i * ACT_ROW
        y1 = y0 + ACT_ROW - 12
        g.rrect(TX0, y0, TX1, y1, 12, INSET, edge=GREEN if i == 0 and fresh else (70, 50, 36),
                th=max(1, int((2 if i == 0 and fresh else 1) * u)))
        c = g.P(TX0 + 30, (y0 + y1) / 2)
        cv2.circle(img, c, int(15 * u), GREEN, -1, AA)
        _check(img, c, 15 * u, (255, 255, 255), max(2, int(3 * u)))
        T(cp.message, TX0 + 58, y0 + 26, _fit(g, cp.message, 0.56, 2, TX1 - TX0 - 74), TEXT, 2)
        CB._rich(img, f"{C.FOLLOW_VEHICLE} . {when:%H:%M:%S} . stop {cp.index + 1}/{n}",
                 (g.X(TX0 + 58), g.Y(y0 + 48)), 0.44 * u, LABEL, max(1, int(u)))

    # ---- toast for the latest checkpoint
    if event is not None and event[0].reached_at is not None:
        _toast(g, event[0], n, now - event[1])
    return img


def write_preview(path="follow_preview.png"):
    """Fake run (no camera): the car past the second checkpoint, its bubble and toast showing."""
    from followline import FollowLine
    from kinematics import Kinematics
    from track import Track

    track = Track.load() or Track([(200, 150), (1000, 150), (1000, 550), (200, 550)], closed=True,
                                  frame_size=(1280, 720))
    fl, kin = FollowLine(track), Kinematics()
    pts = track.points + ([track.points[0]] if track.closed else [])
    path_px = []
    for a, b in zip(pts[:-1], pts[1:]):
        nn = max(2, int(math.dist(a, b) / 4))
        path_px += [(a[0] + (b[0] - a[0]) * i / nn, a[1] + (b[1] - a[1]) * i / nn) for i in range(nn)]
    path_px = path_px[:int(len(path_px) * 0.56)]
    t, event = 0.0, None
    for x, y in path_px:
        kin.update(t, x, y, 80.0)
        fl.observe(True, True)
        cp = fl.update((x, y), kin.scale)
        if cp is not None:
            event = (cp, 1000.0 + t)
        t += 0.05
    info = track.project(path_px[-1], kin.scale)
    now = event[1] + 0.9 if event else 1000.0 + t
    img = render_follow(kin, track, info, tuple(track.frame_size or (1280, 720)), (1920, 1080), fl, now, event)
    cv2.imwrite(path, img)
    return img


if __name__ == "__main__":
    write_preview()
    print("wrote follow_preview.png")
