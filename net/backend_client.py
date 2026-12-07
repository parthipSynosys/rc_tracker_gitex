"""Device side of the kiosk backend (stdlib only). Two daemon threads; every public method returns at once.

  poll thread:   GET /api/device/commands (long poll) -> command queue      (get_command())
  sender thread: POST /api/device/ack       ack(session_id, accepted, reason)   retried for ACK_DEADLINE_S
                 POST /api/device/results   post_result(payload)                retried until a 2xx
                 POST /api/device/status    send_status(payload)                only the newest, never retried
                 POST /api/device/start_request  request_start()               once; reply -> get_start_reply()

Results go to the outbox file first (one JSON per line, rewritten atomically: temp file + os.replace) and leave it
only after a 2xx answer (also {"duplicate": true}); the outbox is reloaded at start, so nothing is lost on a crash
or restart. Errors back off 1 -> 2 -> 4 ... 30 s, are printed once per change and never raised. No cv2, no Monitor.

transport(method, url, headers, body_bytes_or_None, timeout_s) -> (status, body_bytes) can be swapped in tests;
a network error is an exception. The device key goes only into the X-Device-Key header.

request_start() (admin pressed START with nobody playing) asks the backend to start the waiting player; the reply
is {"queued": true, "session_id": ".."} or {"queued": false, "reason": ".."}; a network error or no answer within
START_REQUEST_TIMEOUT_S is {"queued": false, "reason": "offline"}. A queued player then arrives as a normal
start_session command on the long poll.
"""
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

POLL_WAIT_S = 20            # long-poll wait the backend may hold the request
REQUEST_TIMEOUT_S = 5.0     # ack / status / results
ACK_DEADLINE_S = 5.0        # the backend waits at most 5 s for an ack: stop retrying after that
BACKOFF_MIN_S, BACKOFF_MAX_S = 1.0, 30.0
STATUS_BACKOFF_MAX_S = 4.0  # the backend counts the device online with a status at least every 6 s
START_REQUEST_TIMEOUT_S = 2.0   # request_start: no answer within this (from the call) = "offline"
OFFLINE = {"queued": False, "reason": "offline"}


def urllib_transport(method, url, headers, body, timeout):
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:   # 4xx / 5xx: an answer, not a network error
        try:
            return e.code, e.read()
        finally:
            e.close()


def _stamp():
    return time.strftime("%H:%M:%S")


class _Backoff:
    def __init__(self, max_s=BACKOFF_MAX_S):
        self.delay, self.next_try, self.max_s = 0.0, 0.0, max_s

    def ok(self):
        self.delay, self.next_try = 0.0, 0.0

    def fail(self, now):
        self.delay = BACKOFF_MIN_S if self.delay <= 0 else min(self.max_s, self.delay * 2)
        self.next_try = now + self.delay
        return self.delay


class BackendClient:
    def __init__(self, url, device_id, key=None, outbox_file=None, transport=None, poll_wait=POLL_WAIT_S,
                 log=print):
        self.url = url.rstrip("/")
        self.device_id = device_id
        self._key = key or ""
        self.outbox_file = outbox_file
        self.transport = transport or urllib_transport
        self.poll_wait = poll_wait
        self._log = log
        self.commands = queue.Queue()
        self.start_replies = queue.Queue()   # replies to request_start()
        self._start_reqs = []            # [deadline monotonic] of request_start() calls not sent yet
        self._acks = []                  # [(payload, deadline monotonic)]
        self._status = None              # newest status payload not sent yet
        self._outbox = self._load_outbox()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._threads = []
        self._connected = None           # None = no answer yet, True / False after the latest call
        self._last_msg = None            # last "backend: ..." line printed (printed again only when it changes)
        self._poll_backoff, self._result_backoff = _Backoff(), _Backoff()
        self._status_backoff = _Backoff(max_s=STATUS_BACKOFF_MAX_S)   # back "online" within seconds of a restart

    # ------------------------------------------------------------ public (main thread, never blocks or raises)
    def start(self):
        if self._threads:
            return
        if not self._key:
            self._log(f"[{_stamp()}] backend: no device key - calls will get 401.")
        if self._outbox:
            self._log(f"[{_stamp()}] Backend: {len(self._outbox)} result(s) waiting in the outbox - resending.")
        for name, fn in (("backend-poll", self._poll_loop), ("backend-send", self._send_loop)):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, timeout=1.0):
        """Ask the threads to end (a long poll in flight is abandoned; the outbox is already on disk)."""
        self._stop.set()
        self._wake.set()
        for t in self._threads:
            t.join(timeout)
        self._threads = []

    def get_command(self):
        """Next command dict from the backend, or None."""
        try:
            return self.commands.get_nowait()
        except queue.Empty:
            return None

    def ack(self, session_id, accepted, reason=None):
        p = {"device_id": self.device_id, "session_id": session_id, "accepted": bool(accepted)}
        if not accepted:
            p["reason"] = reason or "busy"
        with self._lock:
            self._acks.append((p, time.monotonic() + ACK_DEADLINE_S))
        self._wake.set()

    def request_start(self):
        """Ask the backend to start the waiting player's attempt; the reply comes later via get_start_reply()."""
        with self._lock:
            self._start_reqs.append(time.monotonic() + START_REQUEST_TIMEOUT_S)
        self._wake.set()

    def get_start_reply(self):
        """Next reply to request_start() ({"queued": ...} dict), or None."""
        try:
            return self.start_replies.get_nowait()
        except queue.Empty:
            return None

    def send_status(self, payload):
        """Replace any status not sent yet: only the newest one goes out."""
        with self._lock:
            self._status = payload
        self._wake.set()

    def post_result(self, payload):
        """Append to the outbox (on disk at once), then send in the background until the backend confirms."""
        try:
            with self._lock:
                self._outbox.append(payload)
                self._save_outbox()
        except Exception as e:   # never raise into the game loop
            self._log(f"[{_stamp()}] Backend: could not save the result to the outbox ({type(e).__name__}: {e}).")
        self._wake.set()

    @property
    def connected(self):
        """True / False after the latest call, None before the first answer."""
        return self._connected

    @property
    def pending_results(self):
        with self._lock:
            return len(self._outbox)

    # ------------------------------------------------------------ outbox file
    def _load_outbox(self):
        items = []
        if not self.outbox_file or not os.path.isfile(self.outbox_file):
            return items
        try:
            with open(self.outbox_file, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        items.append(json.loads(line))
                    except ValueError:
                        self._log(f"[{_stamp()}] Backend: skipped a damaged outbox line.")
        except OSError as e:
            self._log(f"[{_stamp()}] Backend: could not read the outbox ({e.strerror or e}).")
        return items

    def _save_outbox(self):
        """Rewrite the outbox atomically (call with the lock held)."""
        if not self.outbox_file:
            return
        d = os.path.dirname(self.outbox_file)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = self.outbox_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for p in self._outbox:
                f.write(json.dumps(p, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.outbox_file)

    # ------------------------------------------------------------ HTTP
    def _headers(self):
        return {"X-Device-Key": self._key, "Content-Type": "application/json", "Accept": "application/json"}

    def _call(self, method, path, payload=None, timeout=REQUEST_TIMEOUT_S):
        """(status, parsed JSON or None). Network errors raise; the caller handles them."""
        body = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
        status, raw = self.transport(method, self.url + path, self._headers(), body, timeout)
        data = None
        if raw:
            try:
                data = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                data = None
        return status, data

    def _note(self, status=None, error=None):
        """Record the outcome of a call; prints 'backend: ...' only when it differs from the last one.
        Returns True for a 2xx answer."""
        if error is not None:
            msg, ok = f"backend: unreachable ({self._why(error)})", False
        elif status == 401:
            msg, ok = "backend: 401 wrong key", False
        elif 200 <= status < 300:
            msg, ok = "backend: connected", True
        else:
            msg, ok = f"backend: HTTP {status}", False
        if msg != self._last_msg:
            self._log(f"[{_stamp()}] {msg}" + (f" ({self.url})" if ok else ""))
            self._last_msg = msg
        self._connected = ok
        return ok

    @staticmethod
    def _why(e):
        if isinstance(e, urllib.error.URLError):
            return str(getattr(e, "reason", e))
        return f"{type(e).__name__}: {e}" if str(e) else type(e).__name__

    # ------------------------------------------------------------ threads
    def _poll_loop(self):
        q = urllib.parse.urlencode({"device_id": self.device_id, "wait": self.poll_wait})
        while not self._stop.is_set():
            try:
                status, data = self._call("GET", f"/api/device/commands?{q}", timeout=self.poll_wait + 10)
                if self._note(status):
                    cmd = data.get("command") if status == 200 and isinstance(data, dict) else None
                    if isinstance(cmd, dict):
                        self.commands.put(cmd)
                    self._poll_backoff.ok()
                    continue
            except Exception as e:
                self._note(error=e)
            self._stop.wait(self._poll_backoff.fail(time.monotonic()))

    def _send_loop(self):
        while not self._stop.is_set():
            self._wake.clear()
            self._send_start_requests()   # first: the admin is waiting for it
            self._send_acks()
            self._send_result()
            self._send_status()
            with self._lock:
                waits = [0.5]
                if self._outbox:
                    waits.append(self._result_backoff.next_try - time.monotonic())
                if self._acks:
                    waits.append(0.2)
                if self._start_reqs:
                    waits.append(0.0)
            self._wake.wait(max(0.05, min(waits)))

    def _send_acks(self):
        while True:
            with self._lock:
                if not self._acks:
                    return
                p, deadline = self._acks[0]
            try:
                status, _ = self._call("POST", "/api/device/ack", p)
                ok, why = self._note(status), f"HTTP {status}"
            except Exception as e:
                ok, why = self._note(error=e), self._why(e)
            with self._lock:
                if ok or time.monotonic() >= deadline:
                    if not ok:
                        self._log(f"[{_stamp()}] Backend: ack for session {str(p['session_id'])[:8]} not delivered "
                                  f"within {ACK_DEADLINE_S:g} s ({why}).")
                    if self._acks and self._acks[0][0] is p:
                        self._acks.pop(0)
                    continue
            return   # retry on the next round (about 0.2 s)

    def _send_start_requests(self):
        while True:
            with self._lock:
                if not self._start_reqs:
                    return
                deadline = self._start_reqs.pop(0)
            self.start_replies.put(self._start_request(deadline))

    def _start_request(self, deadline):
        """One POST /api/device/start_request -> reply dict (never raises)."""
        left = deadline - time.monotonic()
        if left <= 0:   # the sender was busy too long: the caller has stopped waiting, so do not queue anyone now
            return dict(OFFLINE)
        try:
            status, data = self._call("POST", "/api/device/start_request", {"device_id": self.device_id},
                                      timeout=left)
        except Exception as e:   # network error / timeout
            self._note(error=e)
            return dict(OFFLINE)
        d = data if isinstance(data, dict) else {}
        reason = d.get("reason") if isinstance(d.get("reason"), str) and d.get("reason") else None
        if not self._note(status):
            return {"queued": False, "reason": reason or f"HTTP {status}"}
        if d.get("queued") is True:
            sid = d.get("session_id")
            return {"queued": True, "session_id": sid if isinstance(sid, str) else None}
        return {"queued": False, "reason": reason or "not queued"}

    def _send_result(self):
        now = time.monotonic()
        with self._lock:
            if not self._outbox or now < self._result_backoff.next_try:
                return
            p = self._outbox[0]
        try:
            status, data = self._call("POST", "/api/device/results", p)
        except Exception as e:
            self._note(error=e)
            self._result_backoff.fail(time.monotonic())
            return
        if self._note(status):
            self._result_backoff.ok()
            dup = isinstance(data, dict) and data.get("duplicate") is True
            with self._lock:
                if self._outbox and self._outbox[0] is p:
                    self._outbox.pop(0)
                try:
                    self._save_outbox()
                except Exception as e:
                    self._log(f"[{_stamp()}] Backend: could not rewrite the outbox ({type(e).__name__}: {e}).")
            self._log(f"[{_stamp()}] Backend: result for session {str(p.get('session_id'))[:8]} "
                      + ("was already stored (duplicate)." if dup else "sent."))
            self._wake.set()   # more waiting? send the next one now
        else:
            delay = self._result_backoff.fail(time.monotonic())
            self._log(f"[{_stamp()}] Backend: result for session {str(p.get('session_id'))[:8]} refused "
                      f"(HTTP {status}) - retrying in {delay:g} s.")

    def _send_status(self):
        now = time.monotonic()
        with self._lock:
            p, self._status = self._status, None
        if p is None or now < self._status_backoff.next_try:
            return   # while offline a status is simply dropped; the next one is newer anyway
        try:
            status, _ = self._call("POST", "/api/device/status", p)
            if self._note(status):
                self._status_backoff.ok()
                return
        except Exception as e:
            self._note(error=e)
        self._status_backoff.fail(time.monotonic())


def from_config(C, transport=None, log=print):
    """BackendClient from config.py values (key from the C.DEVICE_KEY_ENV environment variable)."""
    return BackendClient(C.BACKEND_URL, C.DEVICE_ID, os.environ.get(C.DEVICE_KEY_ENV, "").strip(), C.OUTBOX_FILE,
                         transport,
                         log=log)
