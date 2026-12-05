"""'Board' look for the generated map: a top-down model board like docs/board_render.png.

The road is drawn along the route (the track trace in screen px), so it lines up with the trace exactly:
grey asphalt, thin white edge lines, a dark centre line on the trace and light kerbs on both sides.
Inside the loop is a park (trees, ponds, parking, mosque, stadium, Museum of the Future, sail sculpture,
exhibit pads); outside is paved ground with trees, exhibit pads and the Burj Khalifa on its round
platform. Scenery is only put where it fits inside / outside the loop, so it never covers the road.
The sun is top-right: raised things cast long soft shadows to the bottom-left.
Used by city_map.build() when the theme has board=True (config MAP_THEME = "board"); cached there per size.
"""
import math
from functools import partial

import cv2
import numpy as np

AA = cv2.LINE_AA
SH = 4                               # fixed-point bits for sub-pixel drawing
SUN = np.array([-0.78, 0.63])        # direction shadows fall in (screen px): bottom-left
SHADE = np.array([0.66, 0.58, 0.54], np.float32)  # B, G, R kept at full shadow (shadows look slightly blue)

# colours (BGR)
GROUND, TILE = (182, 179, 178), (171, 168, 167)
GRASS = (58, 158, 88)
ASPHALT, KERB, EDGE_LINE, CENTRE_LINE = (120, 112, 110), (218, 215, 213), (245, 245, 245), (42, 36, 36)
TREE = [(38, 104, 40), (50, 140, 64), (84, 186, 120)]            # shadow side, canopy, lit side
WATER, WATER_RIM, WATER_LIGHT = (188, 112, 28), (150, 84, 20), (232, 178, 96)
PAD, PAD_EDGE = (234, 234, 236), (205, 205, 210)
WHITE, SILVER = (244, 244, 246), (206, 205, 210)
BLUE_TILE, BLUE_DARK = (214, 176, 132), (168, 112, 60)
TRACK_RED, PITCH = (44, 46, 186), [(62, 152, 70), (72, 166, 80)]
GOLD = [(58, 150, 196), (44, 118, 160), (80, 176, 214)]
CARS = [(40, 40, 44), (235, 235, 238), (40, 40, 190), (170, 110, 40), (180, 180, 186), (60, 60, 70)]


# ------------------------------------------------------------------ drawing helpers
def _q(p):
    return int(round(p[0] * 16)), int(round(p[1] * 16))


def _p(pts):
    return np.round(np.asarray(pts, np.float64).reshape(-1, 2) * 16).astype(np.int32).reshape(-1, 1, 2)


def _fill(img, pts, col, line=AA):
    cv2.fillPoly(img, [_p(pts)], col, line, SH)


def _circle(img, c, r, col, th=-1):
    cv2.circle(img, _q(c), max(1, int(round(r * 16))), col, th, AA, SH)


def _ellipse(img, c, ax, ay, col, th=-1, ang=0.0):
    cv2.ellipse(img, _q(c), (max(1, int(round(ax * 16))), max(1, int(round(ay * 16)))), ang, 0, 360, col, th, AA, SH)


def _rect(img, c, hw, hh, col, th=-1):
    x, y = c
    pts = [(x - hw, y - hh), (x + hw, y - hh), (x + hw, y + hh), (x - hw, y + hh)]
    if th < 0:
        _fill(img, pts, col)
    else:
        cv2.polylines(img, [_p(pts)], True, col, th, AA, SH)


def _ell_pts(c, ax, ay, n=40):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([c[0] + np.cos(a) * ax, c[1] + np.sin(a) * ay], 1)


def _rect_pts(c, hw, hh):
    x, y = c
    return np.array([(x - hw, y - hh), (x + hw, y - hh), (x + hw, y + hh), (x - hw, y + hh)], np.float64)


def _cast(sh, pts, h):
    """Shadow of a raised convex shape of height h: hull of its outline and the outline moved along SUN."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    hull = cv2.convexHull(np.vstack([pts, pts + SUN * h]).astype(np.float32)).reshape(-1, 2)
    _fill(sh, hull, 255, cv2.LINE_8)


def _mix(a, b, k):
    return tuple(int(a[i] + (b[i] - a[i]) * k) for i in range(3))


def _paint(img, alpha, col):
    """img = img * (1 - alpha) + col * alpha; col is a colour or an image."""
    a = np.ascontiguousarray(alpha, dtype=np.float32)
    src = col if isinstance(col, np.ndarray) else np.full(img.shape, col, np.uint8)
    img[:] = cv2.blendLinear(src, np.ascontiguousarray(img), a, 1 - a)


def _soft(d, edge):
    """1 where d <= edge, anti-aliased over one pixel."""
    return np.clip(edge - d + 0.5, 0, 1)


def _noise(rng, W, H, cell, amp):
    """Smooth random field (blob size ~cell px), values about -amp..amp."""
    g = rng.normal(0, 1, (H // cell + 3, W // cell + 3)).astype(np.float32)
    return cv2.resize(g, (W + 2 * cell, H + 2 * cell), interpolation=cv2.INTER_CUBIC)[cell:cell + H, cell:cell + W] * amp


def _hatch(img, c, hw, hh, col, step, diag=True):
    """Parallel lines clipped to a rectangle (diagonal or horizontal + vertical grid)."""
    x0, y0, x1, y1 = int(c[0] - hw), int(c[1] - hh), int(c[0] + hw), int(c[1] + hh)
    box = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
    step = max(2, int(step))
    if diag:
        for k in range(-(y1 - y0), x1 - x0, step):
            ok, a, b = cv2.clipLine(box, (x0 + k, y1), (x0 + k + (y1 - y0), y0))
            if ok:
                cv2.line(img, a, b, col, 1, AA)
    else:
        for x in range(x0 + step, x1, step):
            cv2.line(img, (x, y0), (x, y1), col, 1, AA)
        for y in range(y0 + step, y1, step):
            cv2.line(img, (x0, y), (x1, y), col, 1, AA)


# ------------------------------------------------------------------ placement
def _spot(avail, want, hw, hh, ellipse=False, f=4):
    """Point nearest to `want` where an hw x hh (half sizes) footprint fits completely in `avail` (uint8, 255 = free)."""
    H, W = avail.shape
    small = cv2.resize(avail, (W // f, H // f), interpolation=cv2.INTER_AREA) == 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE if ellipse else cv2.MORPH_RECT,
                                  (2 * math.ceil(hw / f) + 1, 2 * math.ceil(hh / f) + 1))
    ok = cv2.erode(small.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    ys, xs = np.nonzero(ok)
    if not len(xs):
        return None
    cx, cy = xs * f + f / 2 - 0.5, ys * f + f / 2 - 0.5
    i = int(np.argmin((cx - want[0]) ** 2 + (cy - want[1]) ** 2))
    return float(cx[i]), float(cy[i])


def _place(avail, want, hw, hh, ellipse=False, gap=0.0, scales=(1.0, 0.85, 0.7)):
    """Find a spot (shrinking the item if needed) and mark it as taken. Returns (centre, scale) or (None, 0)."""
    for k in scales:
        c = _spot(avail, want, hw * k, hh * k, ellipse)
        if c is not None:
            if ellipse:
                _ellipse(avail, c, hw * k + gap, hh * k + gap, 0)
            else:
                _rect(avail, c, hw * k + gap, hh * k + gap, 0)
            return c, k
    return None, 0.0


def _resample(pts, loop, step):
    """Points every `step` px along the polyline, with unit normals."""
    seq = np.vstack([pts, pts[:1]]) if loop else pts
    seg = np.diff(seq, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(L)])
    if cum[-1] < 1:
        return np.zeros((0, 2)), np.zeros((0, 2))
    s = np.arange(0, cum[-1], step)
    i = np.clip(np.searchsorted(cum, s, "right") - 1, 0, len(L) - 1)
    Li = np.maximum(L[i], 1e-9)[:, None]
    p = seq[i] + seg[i] * ((s - cum[i])[:, None] / Li)
    n = np.stack([-seg[i, 1], seg[i, 0]], 1) / Li
    return p, n


# ------------------------------------------------------------------ scenery (flat parts drawn before the shadows,
# raised parts returned as callables and drawn after, so they are not darkened by their own shadow)
def _tree(img, c, r, seed):
    rng = np.random.default_rng(seed)
    blobs = []
    for a in rng.uniform(0, 2 * math.pi, int(rng.integers(4, 7))):
        o = r * rng.uniform(0.25, 0.42)
        blobs.append((c[0] + math.cos(a) * o, c[1] + math.sin(a) * o, r * rng.uniform(0.5, 0.62)))
    for x, y, br in blobs:
        _circle(img, (x, y), br, TREE[0])
    for x, y, br in blobs:  # lit from the top-right
        _circle(img, (x + br * 0.18, y - br * 0.18), br * 0.78, TREE[1])
    for x, y, br in blobs[:3]:
        _circle(img, (x + br * 0.35, y - br * 0.35), br * 0.32, TREE[2])


def _pad(img, sh, c, hw, hh, kind, s):
    """Small white exhibit plinth with a model on it."""
    _cast(sh, _rect_pts(c, hw, hh), 5 * s)

    def top():
        _rect(img, c, hw, hh, PAD)
        _rect(img, c, hw, hh, PAD_EDGE, 1)
        m = min(hw, hh)
        if kind == "tile":
            _rect(img, c, m * 0.34, m * 0.28, BLUE_TILE)
            _rect(img, c, m * 0.34, m * 0.28, BLUE_DARK, 1)
        elif kind == "grid":
            _rect(img, c, m * 0.62, m * 0.62, WHITE)
            _hatch(img, c, m * 0.55, m * 0.55, (120, 120, 126), m * 0.14, diag=False)
            _rect(img, c, m * 0.62, m * 0.62, (70, 70, 76), max(1, int(2 * s)))
        elif kind == "pyramid":
            for i in range(5):
                _rect(img, c, m * 0.6 * (1 - i * 0.18), m * 0.6 * (1 - i * 0.18), GOLD[i % 2])
            _rect(img, c, m * 0.6, m * 0.6, (36, 90, 120), 1)
        elif kind == "hatch":
            _rect(img, c, m * 0.56, m * 0.56, BLUE_TILE)
            _hatch(img, c, m * 0.56, m * 0.56, BLUE_DARK, m * 0.13)
            _rect(img, c, m * 0.56, m * 0.56, BLUE_DARK, 1)
        elif kind == "oval":
            _ellipse(img, c, m * 0.62 * hw / hh, m * 0.48, BLUE_TILE)
            _ellipse(img, c, m * 0.62 * hw / hh, m * 0.48, BLUE_DARK, max(1, int(2 * s)))
        elif kind == "wide":  # three models side by side
            for j, sub in enumerate(("oval", "hatch", "disc")):
                cc = (c[0] + (j - 1) * hw * 0.62, c[1])
                if sub == "oval":
                    _ellipse(img, cc, hh * 0.5, hh * 0.42, BLUE_TILE)
                    _ellipse(img, cc, hh * 0.5, hh * 0.42, BLUE_DARK, 1)
                elif sub == "hatch":
                    _rect(img, cc, hh * 0.42, hh * 0.42, BLUE_TILE)
                    _hatch(img, cc, hh * 0.42, hh * 0.42, BLUE_DARK, hh * 0.12)
                else:
                    _circle(img, cc, hh * 0.44, BLUE_TILE)
                    _hatch(img, cc, hh * 0.3, hh * 0.3, BLUE_DARK, hh * 0.12)
                    _circle(img, cc, hh * 0.44, BLUE_DARK, 1)
    return [top]


def _pond(img, water, c, ax, ay):
    _ellipse(img, c, ax + 1.5, ay + 1.5, WATER_RIM)
    _ellipse(img, c, ax, ay, WATER)
    _ellipse(img, (c[0] + ax * 0.12, c[1] - ay * 0.18), ax * 0.7, ay * 0.55, _mix(WATER, WATER_LIGHT, 0.25))
    _ellipse(water, c, ax, ay, 255)
    return []


def _stadium(img, sh, c, ax, ay, s):
    """Football pitch inside a red running track and white stands."""
    ring = ax * 0.14
    for t in np.linspace(0, 1, 7):  # stands' shadow (a ring, so it also falls onto the pitch)
        _ellipse(sh, c + SUN * 16 * s * t, ax - ring / 2, ay - ring / 2, 255, max(1, int(ring)))
    tx, ty = ax - ring, ay - ring
    _ellipse(img, c, tx, ty, TRACK_RED)
    for k in (0.33, 0.66):  # lane lines
        _ellipse(img, c, tx - ring * 0.9 * k, ty - ring * 0.9 * k, (90, 90, 210), 1)
    gx, gy = tx - ring * 0.9, ty - ring * 0.9
    _ellipse(img, c, gx, gy, PITCH[0])
    pw, ph = gx * 0.72, gy * 0.70
    n = 10
    for i in range(n):  # mowing stripes
        x0 = c[0] - pw + 2 * pw * i / n
        _fill(img, [(x0, c[1] - ph), (x0 + 2 * pw / n, c[1] - ph), (x0 + 2 * pw / n, c[1] + ph), (x0, c[1] + ph)],
              PITCH[i % 2])
    lw = 1
    _rect(img, c, pw, ph, WHITE, lw)
    cv2.line(img, _q((c[0], c[1] - ph)), _q((c[0], c[1] + ph)), WHITE, lw, AA, SH)
    _circle(img, c, ph * 0.28, WHITE, lw)
    for sgn in (-1, 1):
        _rect(img, (c[0] + sgn * (pw - pw * 0.13), c[1]), pw * 0.13, ph * 0.5, WHITE, lw)
        _rect(img, (c[0] + sgn * (pw - pw * 0.05), c[1]), pw * 0.05, ph * 0.24, WHITE, lw)

    def top():
        _ellipse(img, c, ax - ring / 2, ay - ring / 2, (226, 226, 230), max(1, int(ring)))
        _ellipse(img, c, ax, ay, (196, 196, 202), 1)
        _ellipse(img, c, ax - ring * 0.5, ay - ring * 0.5, (238, 238, 242), 1)
        _ellipse(img, c, tx, ty, (170, 170, 176), 1)
    return [top]


def _mosque(img, sh, c, half, s):
    """White mosque on a square pad: main dome, four small domes, one tall minaret."""
    b = half * 0.62
    mn = (c[0] - half * 0.78, c[1] + half * 0.78)  # minaret, bottom-left corner of the pad
    _cast(sh, _rect_pts(c, half, half), 3 * s)
    _cast(sh, _rect_pts(c, b, b), 16 * s)
    _cast(sh, _ell_pts(mn, 4 * s, 4 * s, 12), 75 * s)

    def dome(cc, r):
        n = 8
        for i in range(n):  # shaded sphere, highlight to the top-right
            k = i / (n - 1)
            _circle(img, (cc[0] + r * 0.3 * k, cc[1] - r * 0.3 * k), r * (1 - 0.8 * k),
                    _mix((196, 196, 204), (252, 252, 254), k))

    def top():
        _rect(img, c, half, half, (226, 226, 229))
        _rect(img, c, half, half, (200, 200, 206), 1)
        _rect(img, c, b, b, WHITE)
        _rect(img, c, b, b, (205, 205, 212), 1)
        for sx in (-1, 1):
            for sy in (-1, 1):
                dome((c[0] + sx * b * 0.66, c[1] + sy * b * 0.66), b * 0.2)
        dome(c, b * 0.55)
        _circle(img, mn, 4.5 * s, (232, 232, 236))
        _circle(img, mn, 4.5 * s, (180, 180, 188), 1)
        _circle(img, mn, 1.8 * s, (210, 210, 216))
    return [top]


def _museum(img, sh, c, ax, ay, s, seed):
    """Museum of the Future: silver ring with a long slit, on a small grassy mound."""
    _ellipse(img, (c[0] - 4 * s, c[1] + 4 * s), ax * 1.32, ay * 1.75, _mix(GRASS, (0, 0, 0), 0.12))
    _ellipse(img, c, ax * 1.3, ay * 1.7, _mix(GRASS, (150, 230, 170), 0.3))
    _cast(sh, _ell_pts(c, ax, ay), 10 * s)

    def top():
        rng = np.random.default_rng(seed)
        _ellipse(img, c, ax, ay, (150, 150, 158))
        n = 7
        for i in range(n):  # metallic shading, brighter to the top-right
            k = i / (n - 1)
            _ellipse(img, (c[0] + ax * 0.12 * k, c[1] - ay * 0.18 * k), ax * (1 - 0.35 * k), ay * (1 - 0.45 * k),
                     _mix(SILVER, (250, 250, 252), k * 0.8))
        hx, hy = ax * 0.58, ay * 0.3
        for _ in range(26):  # calligraphy on the facade
            a = rng.uniform(0, 2 * math.pi)
            f = rng.uniform(0.25, 0.75)
            px = c[0] + math.cos(a) * (hx + (ax - hx) * f)
            py = c[1] + math.sin(a) * (hy + (ay - hy) * f)
            cv2.ellipse(img, _q((px, py)), _q((rng.uniform(1.5, 3.5) * s, rng.uniform(1, 2.5) * s)),
                        rng.uniform(0, 180), 0, rng.uniform(150, 300), (90, 92, 104), 1, AA, SH)
        _ellipse(img, c, hx, hy, (78, 96, 80))  # the slit (ground seen through it, in shadow)
        _ellipse(img, c, hx, hy, (120, 120, 128), 1)
        _ellipse(img, c, ax, ay, (128, 128, 136), 1)
    return [top]


def _sail(img, sh, c, s):
    """White folded 'sail' sculpture: two folded triangles."""
    def P(x, y):
        return c[0] + x * s, c[1] + y * s
    up_lit = [P(-40, -52), P(10, -6), P(-14, -2)]
    up_dark = [P(-40, -52), P(-14, -2), P(-30, 4)]
    lo_lit = [P(-2, -10), P(44, 52), P(20, 24)]
    lo_dark = [P(20, 24), P(44, 52), P(10, 30)]
    for poly in (up_lit + up_dark, lo_lit + lo_dark):
        _cast(sh, poly, 30 * s)

    def top():
        _fill(img, up_dark, (206, 210, 220))
        _fill(img, up_lit, (250, 250, 252))
        _fill(img, lo_dark, (200, 204, 214))
        _fill(img, lo_lit, (246, 246, 250))
        for poly in (up_lit, up_dark, lo_lit, lo_dark):
            cv2.polylines(img, [_p(poly)], True, (176, 180, 192), 1, AA, SH)
    return [top]


def _parking(img, sh, c, hw, hh, s, seed):
    """Car park with parked cars, plus a small white building with three round tanks on its left."""
    rng = np.random.default_rng(seed)
    bc = (c[0] - hw + 25 * s, c[1] - 8 * s)   # building
    lc = (c[0] + 22 * s, c[1])                # lot centre
    lw, lh = hw - 22 * s, hh
    _rect(img, lc, lw, lh, (62, 60, 60))
    _rect(img, lc, lw, lh, (120, 120, 124), 1)
    stall = 20 * s
    nst = max(1, int(2 * lw / stall))
    stall = 2 * lw / nst
    cars = []
    for row, sy in ((0, -1), (1, 1)):
        y0, y1 = lc[1] + sy * lh, lc[1] + sy * lh * 0.22
        for i in range(nst + 1):
            x = lc[0] - lw + i * stall
            cv2.line(img, _q((x, y0)), _q((x, y1)), (230, 230, 232), 1, AA, SH)
        for i in range(nst):
            if rng.random() < 0.72:
                cars.append(((lc[0] - lw + (i + 0.5) * stall, (y0 + y1) / 2), CARS[int(rng.integers(len(CARS)))]))
    _rect(img, (lc[0] - lw + stall * 0.5, lc[1]), 4 * s, 4 * s, (210, 120, 30))  # accessible-parking sign
    bw, bh = 23 * s, 17 * s
    _cast(sh, _rect_pts(bc, bw, bh), 12 * s)
    tanks = [(bc[0] + (j - 1) * 14 * s, bc[1] + bh + 9 * s) for j in range(3)]
    for t in tanks:
        _cast(sh, _ell_pts(t, 6.5 * s, 6.5 * s, 16), 8 * s)
    cw, ch = stall * 0.3, min(lh * 0.36, stall * 0.75)
    for cc, _ in cars:
        _cast(sh, _rect_pts(cc, cw, ch), 2 * s)

    def top():
        for cc, col in cars:
            _rect(img, cc, cw, ch, col)
            _rect(img, cc, cw, ch, _mix(col, (0, 0, 0), 0.4), 1)
            _rect(img, (cc[0], cc[1] - ch * 0.15), cw * 0.75, ch * 0.32, (60, 50, 46))
        _rect(img, bc, bw, bh, WHITE)
        _rect(img, bc, bw, bh, (200, 200, 206), 1)
        _rect(img, bc, bw * 0.8, bh * 0.7, (232, 232, 236), 1)
        for t in tanks:
            _circle(img, t, 6.5 * s, (236, 236, 240))
            _circle(img, t, 6.5 * s, (190, 190, 198), 1)
            _circle(img, (t[0] + 1.5 * s, t[1] - 1.5 * s), 2.5 * s, (252, 252, 254))
    return [top]


def _burj(img, sh, water, c, s):
    """Burj Khalifa from above: Y-shaped stepped tower on a round white platform, pool beside it."""
    R = 62 * s
    pc, pax, pay = (c[0] - 10 * s, c[1] + 90 * s), 85 * s, 40 * s
    _pond(img, water, pc, pax, pay)
    _cast(sh, _ell_pts(c, R, R), 5 * s)
    angles = [math.radians(a) for a in (-75, 165, 45)]

    def wing(a, L, w):
        u = np.array([math.cos(a), math.sin(a)])
        n = np.array([-u[1], u[0]])
        cc = np.asarray(c, np.float64)
        return [cc + n * w, cc + u * L + n * w * 0.8, cc + u * (L + w * 0.6), cc + u * L - n * w * 0.8, cc - n * w]
    tiers = [(1.0, 1.0, (196, 170, 150)), (0.78, 0.86, (214, 192, 172)), (0.55, 0.74, (230, 212, 196)),
             (0.32, 0.62, (244, 234, 224))]
    for a in angles:
        _cast(sh, wing(a, 50 * s, 13 * s), 120 * s)

    def top():
        _circle(img, c, R, (238, 238, 240))
        _circle(img, c, R, (205, 205, 212), max(1, int(1.5 * s)))
        _circle(img, c, R * 0.82, (228, 228, 232), 1)
        for kl, kw, col in tiers:
            for a in angles:
                poly = wing(a, 50 * s * kl, 13 * s * kw)
                _fill(img, poly, col)
                cv2.polylines(img, [_p(poly)], True, BLUE_DARK, 1, AA, SH)
            if kl == 1.0:  # window bands across the lowest wings
                for a in angles:
                    u, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
                    for t in np.arange(16 * s, 48 * s, max(2.5, 3.5 * s)):
                        p = np.asarray(c) + u * t
                        cv2.line(img, _q(p + n * 9 * s), _q(p - n * 9 * s), (176, 140, 110), 1, AA, SH)
        _circle(img, c, 9 * s, (248, 242, 236))
        _circle(img, c, 9 * s, BLUE_DARK, 1)
    return [top]


# ------------------------------------------------------------------ the board
def _grain(H, W, std):
    """Fine random noise, float32 (cv2's RNG, seeded in build())."""
    n = np.empty((H, W), np.float32)
    cv2.randn(n, 0, std)
    return n


def _shaded(col, H, W, add=None, mul=None):
    """Colour image with a per-pixel offset (add, grey levels) and / or brightness factor (mul)."""
    img = np.empty((H, W, 3), np.uint8)
    img[:] = col
    if mul is not None:
        img = cv2.multiply(img, cv2.merge([mul, mul, mul]), dtype=cv2.CV_8U)
    if add is not None:
        img = cv2.add(img, cv2.merge([add, add, add]), dtype=cv2.CV_8U)
    return img


def _ground(W, H, ui, rng):
    """Light grey paving with a faint brick-tile pattern."""
    t = max(5, int(round(16 * ui)))
    yy, xx = np.ogrid[0:H, 0:W]
    row = yy // t
    line = (yy % t == 0) | (((xx + (row % 2) * t) % (2 * t)) == 0)
    img = np.empty((H, W, 3), np.uint8)
    img[:] = GROUND
    img[line] = TILE
    off = _noise(rng, W, H, max(8, int(90 * ui)), 2.5) + _grain(H, W, 1.6)
    return cv2.add(img, cv2.merge([off, off, off]), dtype=cv2.CV_8U)


def build(size, route, closed, ui, rng):
    """Draw the board. Returns dict: base (BGR image), water (uint8 mask of ponds / pool), beacon (Burj top,
    screen px or None), road_w (asphalt width px), landmarks {name: screen px}."""
    W, H = size
    cv2.setRNGSeed(int(rng.integers(1 << 30)))
    img = _ground(W, H, ui, rng)
    sh = np.zeros((H, W), np.uint8)       # shadow footprints (blurred and applied once)
    water = np.zeros((H, W), np.uint8)
    tops = []                             # raised parts, drawn after the shadows
    rw = max(8, int(round(32 * ui)))      # asphalt width
    kerb = max(3.0, 7 * ui)
    outer_edge = rw / 2 + kerb
    clear_d = outer_edge + 3 * ui         # scenery keeps at least this far from the trace

    pts = np.asarray(route, np.float64).reshape(-1, 2) if route is not None and len(route) >= 2 else None
    poly = np.zeros((H, W), np.uint8)
    if pts is not None:
        loop = bool(closed) or (len(pts) >= 3 and math.dist(pts[0], pts[-1]) <= 3 * rw)  # nearly closed: join it
        ipts = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        line = np.full((H, W), 255, np.uint8)
        cv2.polylines(line, [ipts], loop, 0, 1)
        d = cv2.distanceTransform(line, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)   # distance to the trace
        if len(pts) >= 3:
            cv2.fillPoly(poly, [ipts], 255)
        far = d > clear_d
        inner = ((poly > 0) & far).astype(np.uint8) * 255
        outer = ((poly == 0) & far).astype(np.uint8) * 255
    else:
        loop, d = False, None
        inner = np.zeros((H, W), np.uint8)
        outer = np.full((H, W), 255, np.uint8)

    if pts is not None:  # the road and the grass only change pixels in this box around the trace
        m_ = outer_edge + 4
        x0, y0 = max(0, int(pts[:, 0].min() - m_)), max(0, int(pts[:, 1].min() - m_))
        x1, y1 = min(W, int(pts[:, 0].max() + m_) + 1), min(H, int(pts[:, 1].max() + m_) + 1)
        roi = (slice(y0, y1), slice(x0, x1))
        rh, rwid = y1 - y0, x1 - x0

    # grass inside the loop (it ends under the road)
    if pts is not None and rh > 0 and rwid > 0 and poly[roi].any():
        mul = (1 + _noise(rng, rwid, rh, max(8, int(120 * ui)), 0.035)
               + _noise(rng, rwid, rh, max(4, int(22 * ui)), 0.02)).astype(np.float32)
        g = _shaded(GRASS, rh, rwid, add=_grain(rh, rwid, 1.5), mul=mul)
        _paint(img[roi], (poly[roi] > 0).astype(np.float32), g)

    # road: kerbs, asphalt, white edge lines, dark centre line on the trace
    if d is not None and rh > 0 and rwid > 0:
        dr, ir = d[roi], img[roi]
        _paint(ir, _soft(dr, outer_edge), KERB)
        _paint(ir, _soft(dr, rw / 2), _shaded(ASPHALT, rh, rwid, add=_grain(rh, rwid, 2.2)))
        lw, inset = max(1.2, 1.8 * ui), max(2.0, 3.5 * ui)
        _paint(ir, _soft(np.abs(dr - (rw / 2 - inset)), lw / 2), EDGE_LINE)
        cv2.polylines(img, [_p(pts)], loop, CENTRE_LINE, max(2, int(round(3 * ui))), AA, SH)
        band = (d <= outer_edge).astype(np.uint8) * 255  # raised kerbs: soft drop shadow
        M = np.float32([[1, 0, SUN[0] * 3 * ui], [0, 1, SUN[1] * 3 * ui]])
        drop = cv2.warpAffine(band, M, (W, H))
        sh = np.maximum(sh, cv2.bitwise_and(drop, cv2.bitwise_not(band)))

    # inside the loop: scale the park items to the room there is
    landmarks = {}
    n_in = cv2.countNonZero(inner)
    if n_in > 0:
        k = float(np.clip(math.sqrt(n_in / 450000.0), 0.4, 1.4))
        bx0, by0, bw_, bh_ = cv2.boundingRect(inner)
        bx1, by1 = bx0 + bw_ - 1, by0 + bh_ - 1

        def at(fx, fy):
            return bx0 + (bx1 - bx0) * fx, by0 + (by1 - by0) * fy
        gap = 10 * k
        items = [  # (name, want, half w, half h, ellipse?, draw(c, scale) -> tops)
            ("stadium", at(0.86, 0.42), 100, 68, True, lambda c, s: _stadium(img, sh, c, 100 * s, 68 * s, s)),
            ("mosque", at(0.40, 0.18), 46, 46, False, lambda c, s: _mosque(img, sh, c, 46 * s, s)),
            ("Museum of the Future", at(0.52, 0.90), 72, 56, True,
             lambda c, s: _museum(img, sh, c, 55 * s, 32 * s, s, int(rng.integers(1 << 30)))),
            ("parking", at(0.17, 0.40), 112, 50, False,
             lambda c, s: _parking(img, sh, c, 112 * s, 46 * s, s, int(rng.integers(1 << 30)))),
            ("pond", at(0.47, 0.44), 52, 30, True, lambda c, s: _pond(img, water, c, 50 * s, 28 * s)),
            ("sail", at(0.64, 0.78), 46, 54, False, lambda c, s: _sail(img, sh, c, s)),
            ("pond2", at(0.24, 0.68), 34, 21, True, lambda c, s: _pond(img, water, c, 32 * s, 19 * s)),
        ]
        for i, (fx, fy, kind) in enumerate([(0.79, 0.14, "tile"), (0.70, 0.55, "tile"), (0.35, 0.68, "tile"),
                                             (0.14, 0.85, "grid"), (0.79, 0.94, "pyramid"), (0.94, 0.90, "hatch")]):
            items.append((f"pad{i}", at(fx, fy), 30, 30, False,
                          partial(lambda c, s, kind: _pad(img, sh, c, 30 * s, 30 * s, kind, s), kind=kind)))
        for name, want, hw, hh, ell, draw in items:
            c, f = _place(inner, want, hw * k, hh * k, ell, gap)
            if c is not None:
                tops += draw(c, k * f)
                landmarks[name] = c

    # outside the loop: Burj Khalifa to the right of the road, exhibit pads along the bottom and right edges
    s = ui
    if pts is not None and cv2.countNonZero(outer):
        right = float(pts[:, 0].max()) + outer_edge
        want = ((right + W) / 2, H * 0.42)
    else:
        want = (W * 0.75, H * 0.42)
    c, f = _place(outer, want, 96 * s, 100 * s, False, 12 * s)
    beacon = None
    if c is not None:
        bc = (c[0], c[1] - 38 * s * f)
        tops += _burj(img, sh, water, bc, s * f)
        beacon = landmarks["Burj Khalifa"] = bc
    for i, (fx, fy, hw, kind) in enumerate([(0.05, 0.93, 26, "tile"), (0.26, 0.97, 26, "oval"),
                                             (0.46, 0.97, 24, "hatch"), (0.66, 0.97, 24, "tile"),
                                             (0.93, 0.56, 60, "wide")]):
        c, f = _place(outer, (W * fx, H * fy), hw * s, 26 * s, False, 8 * s, scales=(1.0, 0.8))
        if c is not None:
            tops += _pad(img, sh, c, hw * s * f, 26 * s * f, kind, s * f)

    # trees: a ring along both kerbs, then scattered (never on the road or on the items)
    trees = []

    def plant(avail_dt, p, r):
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x < W and 0 <= y < H) or avail_dt[y, x] < r:
            return False
        if trees:
            t = np.asarray([(q[0], q[1], q[2]) for q in trees[-400:]])
            if (np.hypot(t[:, 0] - p[0], t[:, 1] - p[1]) < (t[:, 2] + r) * 0.62).any():
                return False
        trees.append((p[0], p[1], r))
        return True

    dt_in = cv2.distanceTransform(inner, cv2.DIST_L2, 3)
    dt_out = cv2.distanceTransform(outer, cv2.DIST_L2, 3)
    if pts is not None:
        for p, n in zip(*_resample(pts, loop, 19 * ui)):
            for sgn in (1, -1):
                r = rng.uniform(11, 15) * ui
                q = p + n * sgn * (clear_d + r + rng.uniform(0, 3) * ui)
                qi = (int(round(q[0])), int(round(q[1])))
                if not (0 <= qi[0] < W and 0 <= qi[1] < H):
                    continue
                if poly[qi[1], qi[0]]:
                    if rng.random() < 0.8:
                        plant(dt_in, q, r)
                elif rng.random() < 0.5:
                    plant(dt_out, q + n * sgn * rng.uniform(0, 30) * ui, r)
    spacing = 80 * ui
    for _ in range(int(W * H / spacing ** 2 * 1.6)):
        p = (rng.uniform(0, W), rng.uniform(0, H))
        x, y = int(p[0]), int(p[1])
        r = rng.uniform(11, 16) * ui
        if poly[y, x]:
            if rng.random() < 0.55:
                plant(dt_in, p, r)
        else:
            near = 1.0 if d is None else math.exp(-max(0.0, d[y, x] - outer_edge) / (160 * ui))
            if rng.random() < 0.12 + 0.5 * near:
                plant(dt_out, p, r)
    for i, (x, y, r) in enumerate(trees):
        cv2.line(sh, _q((x, y)), _q((x + SUN[0] * r * 2.8, y + SUN[1] * r * 2.8)), 255, max(1, int(1.7 * r)),
                 cv2.LINE_8, SH)

    # lamp posts along the outer kerb
    lamps = []
    if pts is not None:
        for p, n in zip(*_resample(pts, loop, 120 * ui)):
            for sgn in (1, -1):
                q = p + n * sgn * (outer_edge + 2 * ui)
                qi = (int(round(q[0])), int(round(q[1])))
                if 0 <= qi[0] < W and 0 <= qi[1] < H and not poly[qi[1], qi[0]] and outer[
                        min(H - 1, max(0, qi[1] + int(n[1] * sgn * 4 * ui))), min(W - 1, max(0, qi[0] + int(n[0] * sgn * 4 * ui)))]:
                    lamps.append(q)

    # shadows, then everything raised on top
    m = cv2.GaussianBlur(sh, (0, 0), max(1.0, 3.2 * ui)).astype(np.float32) * (1 / 255)
    k = cv2.merge([1 - m * float(1 - v) for v in SHADE])
    img[:] = cv2.multiply(img, k, dtype=cv2.CV_8U)  # in place: the raised parts below draw into this same array
    for q in lamps:
        cv2.line(img, _q(q), _q(q + SUN * 26 * ui), (120, 116, 116), 1, AA, SH)
        _circle(img, q, max(1.2, 1.8 * ui), (90, 90, 96))
    for draw in tops:
        draw()
    for x, y, r in sorted(trees, key=lambda t: t[1]):
        _tree(img, (x, y), r, int(x * 7919 + y * 104729) & 0x7fffffff)
    return dict(base=img, water=water, beacon=beacon, road_w=rw,
                landmarks={k_: v for k_, v in landmarks.items() if k_ in ("Museum of the Future", "Burj Khalifa")})
