"""Suggest acceleration / braking event thresholds from recorded sensor logs. Offline; only prints.

    python tools/learn_thresholds.py                 # all logs/imu/imu_*.csv
    python tools/learn_thresholds.py logs/imu/imu_20261204_224849.csv ...

Each log is replayed through ImuState (same mounting settings and smoothing as the live app),
then through the event detector with low "probe" thresholds to collect every push / brake.
For each type (ACCEL = speeding up, BRAKE = slowing down):
- *_NORMAL_MIN = 2 x the noise at rest on that side (99th percentile, at least 5)
- *_MEDIUM_MIN = median event peak, *_HARD_MIN = 90th percentile event peak
Braking peaks are measured uncapped here; the output says how many are above BRAKE_PEAK_MAX (shown as that
value in the app) and warns if a suggested BRAKE_HARD_MIN is above the cap (HARD could never be reached).
Drive normally with gentle and hard starts and stops for a useful result. config.py is never changed.
"""
import csv
import glob
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("", "fusion"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))

import config as C
from events import ACCEL, BRAKE, NAMES, EventDetector, Thresholds
from imu_state import ImuState

_COLS = {"x": ("ax_ms2", "gx_dps"), "y": ("ay_ms2", "gy_dps"), "z": ("az_ms2", "gz_dps")}
MIN_EVENTS = 10  # fewer events than this per type = not enough data for a percentile


def percentile(vals, p):
    """p in 0..100, linear interpolation. None for an empty list."""
    if not vals:
        return None
    v = sorted(vals)
    k = (len(v) - 1) * p / 100
    i = int(k)
    return v[i] if i + 1 >= len(v) else v[i] + (v[i + 1] - v[i]) * (k - i)


def nice(v, step=5.0):
    return max(step, round(v / step) * step)


def replay(path):
    """One imu_*.csv -> list of (t, smoothed forward cm/s^2, raw forward cm/s^2, moving)."""
    fcol, _ = _COLS[C.IMU_FORWARD_AXIS]
    _, ycol = _COLS[C.IMU_YAW_AXIS]
    imu, out = ImuState(), []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                t = float(row["device_time_s"])
                fwd = float(row[fcol]) * C.IMU_FORWARD_SIGN
                yaw = float(row[ycol]) * C.IMU_YAW_SIGN
            except (KeyError, TypeError, ValueError):
                continue
            imu.update(t, fwd, yaw)
            if imu.ready:
                out.append((t, imu.accel, imu.raw, imu.moving))
    return out


def main(args):
    paths = []
    for a in args or [C.IMU_LOG_DIR]:
        if os.path.isdir(a):
            paths += sorted(glob.glob(os.path.join(a, "imu_*.csv")))
        elif os.path.isfile(a):
            paths.append(a)
        else:
            print("Not found, skipped:", a)
    runs = [(p, replay(p)) for p in paths]
    runs = [(p, r) for p, r in runs if r]
    if not runs:
        print("No usable sensor logs found (looked for imu_*.csv in", args or [C.IMU_LOG_DIR], ")")
        return 1

    glitch = C.EVENT_GLITCH_CM_S2
    rest = [a for _, r in runs for _, a, raw, moving in r if not moving and abs(raw) <= glitch]
    n_all = sum(len(r) for _, r in runs)
    n_glitch = sum(1 for _, r in runs for _, _, raw, _ in r if abs(raw) > glitch)
    noise = percentile([abs(a) for a in rest], 99) or 0.0
    side = {ACCEL: [a for a in rest if a > 0], BRAKE: [-a for a in rest if a < 0]}
    probe = {k: max(2 * (percentile(v, 99) or 0.0), 5.0) for k, v in side.items()}

    th = Thresholds(probe[ACCEL], 1e9, 1e9, probe[BRAKE], 1e9, 1e9,
                    C.EVENT_HYST, C.EVENT_MIN_DURATION_S, glitch, C.EVENT_GLITCH_HOLD_S,
                    brake_peak_max=float("inf"))   # real peaks, so the percentiles are not cut at the cap
    peaks = {ACCEL: [], BRAKE: []}
    for _, r in runs:
        det = EventDetector(thresholds=th)
        for t, a, raw, _ in r:
            for e in det.update(t, a, raw=raw):  # no turn rate given: acceleration / braking only
                peaks[e.kind].append(e.peak)

    print(f"Logs: {len(runs)} file(s), {n_all} readings, {len(rest)} at rest")
    for p, r in runs:
        print(f"  {os.path.relpath(p, _ROOT)}  {len(r)} readings, {r[-1][0] - r[0][0]:.0f} s")
    print(f"Mounting used: forward = {C.IMU_FORWARD_SIGN:+d} x {C.IMU_FORWARD_AXIS.upper()}  (config.py)")
    print(f"Noise at rest: 99% = {noise:.1f} cm/s^2  (speeding-up side {probe[ACCEL] / 2:.1f}, "
          f"slowing-down side {probe[BRAKE] / 2:.1f})")
    print(f"Spikes over {glitch:g} cm/s^2: {n_glitch} ({100 * n_glitch / n_all:.1f}% of readings, ignored)")
    for kind in (ACCEL, BRAKE):
        v = peaks[kind]
        pct = ", ".join(f"p{q}={percentile(v, q):.0f}" for q in (25, 50, 80, 90)) if v else "-"
        print(f"{NAMES[kind]} events above {probe[kind]:.0f} cm/s^2: {len(v)}   peaks {pct}")

    print("\nSuggested values (copy into config.py if they look right):")
    for kind in (ACCEL, BRAKE):
        v, enough = peaks[kind], len(peaks[kind]) >= MIN_EVENTS
        normal = nice(probe[kind])
        med = nice(percentile(v, 50)) if enough else None
        hard = nice(percentile(v, 90)) if enough else None
        if med is not None and med <= normal:
            med = nice(normal * 2)
        if hard is not None and hard <= med:
            hard = nice(med * 2)
        for lv, val in (("NORMAL", normal), ("MEDIUM", med), ("HARD", hard)):
            name = f"{kind}_{lv}_MIN"
            txt = f"{val:g}" if val is not None else f"keep (fewer than {MIN_EVENTS} events)"
            print(f"  {name:<17} = {txt:<32} # now {getattr(C, name):g}")
        if kind == BRAKE:
            cap = C.BRAKE_PEAK_MAX
            over = sum(1 for p in v if p > cap)
            print(f"  {'BRAKE_PEAK_MAX':<17} = {'keep':<32} # now {cap:g}  ({over} of {len(v)} braking peaks above it)")
            if (hard if hard is not None else C.BRAKE_HARD_MIN) > cap:
                print(f"WARNING: BRAKE_HARD_MIN above BRAKE_PEAK_MAX ({cap:g}): braking peaks are capped there, "
                      "so HARD could never be reached. Keep BRAKE_HARD_MIN <= BRAKE_PEAK_MAX.")

    if n_glitch > 0.02 * n_all:
        print("WARNING: many spikes: check the mounting (IMU_FORWARD_AXIS) and the cable / board fixing.")
    if noise > 30:
        print("WARNING: high noise at rest: the sensor may be loose, tilted, or the forward axis may be wrong.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
