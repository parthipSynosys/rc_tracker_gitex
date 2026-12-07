"""Fake kiosk backend for trying monitor.py without the web app (stdlib only, in memory).

    python tools/fake_backend.py [port]          default port 8000 (config BACKEND_URL)

Implements the 5 device endpoints and prints everything it receives. Type on stdin:
    start <name> [attempt] [max]    queue a start_session for the device (e.g. "start Aisha 2 3")
    wait <name> [attempt] [max]     a player waits on the result screen: the admin's START on the tracker
                                    (POST /api/device/start_request) then starts their attempt
    done <name>                     the player pressed Done: send the tracker their results popup now
After a player's last attempt (attempt == max) is stored, the results popup (player_summary) is sent by itself.
    results                         print the stored results
    quit
Then set BACKEND_ENABLED = True in config.py and run python monitor.py. Any X-Device-Key is accepted (only
whether one was sent is printed, never its value). Results are idempotent on session_id ({"duplicate": true}).
"""
import json
import queue
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

COMMANDS = queue.Queue()
WAITING = []            # start_session commands for players waiting for the admin's START (oldest first)
RESULTS = {}            # session_id -> result body
SESSIONS = {}           # session_id -> start_session command (player, attempt, max)
PLAYED = {}             # player name -> [result body] since their last summary
LOCK = threading.Lock()
_last_status = [None]


def _stamp():
    return time.strftime("%H:%M:%S")


def summary_for(name, reason):
    """player_summary for `name` from the results stored since their last summary (call with LOCK held)."""
    rows = []
    for r in PLAYED.pop(name, []):
        c = SESSIONS.get(r.get("session_id")) or {}
        sc = r.get("score") or {}
        rows.append({"attempt": c.get("attempt"), "score": sc.get("total"), "available": sc.get("available"),
                     "clock": r.get("clock"), "end_reason": r.get("end_reason"),
                     "categories": sc.get("categories") or []})
    rows.sort(key=lambda a: a["attempt"] or 0)
    scored = [a for a in rows if isinstance(a["score"], (int, float))]
    best = max(scored, key=lambda a: (a["score"], -(a["attempt"] or 0)))["attempt"] if scored else None
    mx = next((SESSIONS[k].get("max_attempts") for k in reversed(list(SESSIONS))
               if SESSIONS[k].get("player_name") == name), None)
    return {"type": "player_summary", "player_name": name, "max_attempts": mx, "reason": reason,
            "attempts": rows, "best_attempt": best}


def _queue_summary(name, reason):
    with LOCK:
        cmd = summary_for(name, reason)
    COMMANDS.put(cmd)
    print(f"[{_stamp()}] queued player_summary for {name}: {len(cmd['attempts'])} attempt(s), "
          f"best #{cmd['best_attempt']}")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):   # quiet: we print our own lines
        pass

    def _send(self, code, body=None):
        raw = b"" if body is None else json.dumps(body).encode("utf-8")
        self.send_response(code)
        if body is not None:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        if raw:
            self.wfile.write(raw)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n).decode("utf-8")) if n else None
        except ValueError:
            return None

    def do_GET(self):
        u = urlparse(self.path)
        if u.path != "/api/device/commands":
            return self._send(404, {"error": "not found"})
        q = parse_qs(u.query)
        wait = min(30.0, float((q.get("wait") or ["20"])[0]))
        try:
            cmd = COMMANDS.get(timeout=wait)
        except queue.Empty:
            return self._send(204)
        print(f"[{_stamp()}] -> command to {(q.get('device_id') or ['?'])[0]}: {json.dumps(cmd)}")
        self._send(200, {"command": cmd})

    def do_POST(self):
        path = urlparse(self.path).path
        body = self._body()
        key = "key sent" if self.headers.get("X-Device-Key") else "NO KEY"
        if body is None:
            return self._send(400, {"error": "JSON body expected"})
        if path == "/api/device/ack":
            print(f"[{_stamp()}] <- ack ({key}): {json.dumps(body)}")
            return self._send(200, {"ok": True})
        if path == "/api/device/start_request":
            with LOCK:
                cmd = WAITING.pop(0) if WAITING else None
            if cmd is None:
                print(f"[{_stamp()}] <- start_request ({key}): nobody waiting -> not queued")
                return self._send(200, {"queued": False, "reason": "no player waiting"})
            COMMANDS.put(cmd)
            print(f"[{_stamp()}] <- start_request ({key}): queued session {cmd['session_id']} for "
                  f"{cmd['player_name']}")
            return self._send(200, {"queued": True, "session_id": cmd["session_id"]})
        if path == "/api/device/status":
            short = {k: body.get(k) for k in ("session_id", "state", "countdown_left", "clock", "live_score",
                                              "events", "sensor_connected", "camera_ok")}
            if short != _last_status[0]:   # print only changes (the heartbeat is every 0.5 / 2 s)
                print(f"[{_stamp()}] <- status: {json.dumps(short)}")
                _last_status[0] = short
            return self._send(200, {"ok": True})
        if path == "/api/device/results":
            sid = body.get("session_id")
            with LOCK:
                if sid in RESULTS:
                    print(f"[{_stamp()}] <- result {sid} again -> duplicate")
                    return self._send(200, {"duplicate": True})
                RESULTS[sid] = body
                c = SESSIONS.get(sid)
                if c:
                    PLAYED.setdefault(c["player_name"], []).append(body)
            sc = body.get("score") or {}
            print(f"[{_stamp()}] <- RESULT ({key}) session {sid}: game {body.get('game_number')} "
                  f"{body.get('end_reason')} {body.get('clock')} score {sc.get('total')}/{sc.get('available')}")
            print(json.dumps(body, indent=2))
            self._send(200, {"ok": True})
            if c and isinstance(c.get("attempt"), int) and c["attempt"] >= (c.get("max_attempts") or 0):
                _queue_summary(c["player_name"], "all_attempts")   # last attempt played: results popup
            return
        self._send(404, {"error": "not found"})


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"Fake backend on http://127.0.0.1:{port}  -  type: start <name> [attempt] [max] | "
          "wait <name> [attempt] [max] | done <name> | results | quit")
    try:
        for line in sys.stdin:
            parts = line.split()
            if not parts:
                continue
            if parts[0] in ("start", "wait") and len(parts) >= 2:
                nums = [p for p in parts[2:] if p.isdigit()]
                name = " ".join(p for p in parts[1:] if not p.isdigit())
                cmd = {"type": "start_session", "session_id": str(uuid.uuid4()), "player_name": name,
                       "attempt": int(nums[0]) if nums else 1, "max_attempts": int(nums[1]) if len(nums) > 1 else 3,
                       "countdown_s": 6}
                with LOCK:
                    SESSIONS[cmd["session_id"]] = cmd
                if parts[0] == "start":
                    COMMANDS.put(cmd)
                    print(f"queued start_session {cmd['session_id']} for {name}")
                else:
                    with LOCK:
                        WAITING.append(cmd)
                    print(f"{name} is waiting - press START (g / space) on the tracker")
            elif parts[0] == "done" and len(parts) >= 2:
                _queue_summary(" ".join(parts[1:]), "done")
            elif parts[0] == "results":
                with LOCK:
                    for sid, r in RESULTS.items():
                        print(f"{sid}: game {r.get('game_number')} {r.get('end_reason')} "
                              f"score {(r.get('score') or {}).get('total')}")
                    if not RESULTS:
                        print("no results yet")
            elif parts[0] in ("quit", "exit"):
                break
            else:
                print("commands: start <name> [attempt] [max] | wait <name> [attempt] [max] | done <name> | results | "
                      "quit")
    except KeyboardInterrupt:
        pass
    srv.shutdown()


if __name__ == "__main__":
    main()
