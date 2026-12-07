"""Send ONE status (state IDLE) to the kiosk backend with the same config + env var as monitor.py, print the answer.
No camera or sensor needed.

    python tools/check_backend.py          expected: HTTP 200  {"ok": true}

401 = TRACKER_DEVICE_KEY (config DEVICE_KEY_ENV) missing or wrong. The key itself is never printed.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("", "aruco", "fusion", "maps", "ui", "sensor", "net"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))

import json
import time

import config as C
from backend_client import urllib_transport
from events import EventDetector
from game import GameTimer
from payload import status_payload


def main():
    key = os.environ.get(C.DEVICE_KEY_ENV, "").strip()
    url = C.BACKEND_URL.rstrip("/") + "/api/device/status"
    print(f"BACKEND_ENABLED = {C.BACKEND_ENABLED}   POST {url}   device {C.DEVICE_ID}")
    print(f"{C.DEVICE_KEY_ENV}: " + (f"set ({len(key)} characters)" if key else "NOT SET - expect 401"))
    body = status_payload(C.DEVICE_ID, None, GameTimer(), EventDetector(), time.perf_counter(),
                          sensor_connected=False, camera_ok=False)
    headers = {"X-Device-Key": key, "Content-Type": "application/json", "Accept": "application/json"}
    try:
        status, raw = urllib_transport("POST", url, headers, json.dumps(body, allow_nan=False).encode(), 5.0)
    except Exception as e:
        print(f"UNREACHABLE: {getattr(e, 'reason', None) or e}   (is the backend running at {C.BACKEND_URL}?)")
        return 2
    print(f"HTTP {status}  {raw.decode('utf-8', 'replace')}")
    if status == 401:
        print(f"-> wrong or missing key: set {C.DEVICE_KEY_ENV} to the device key from the backend.")
    return 0 if 200 <= status < 300 else 1


if __name__ == "__main__":
    raise SystemExit(main())
