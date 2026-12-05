"""Receives MPU-6050 readings from the ESP32 over WiFi.

Two ways of connecting (config.IMU_HOST picks one):
- IMU_HOST = None:  the ESP32 broadcasts UDP packets to IMU_PORT; we just listen.
      line format:  IMU,<seq>,<millis>,<ax>,<ay>,<az>,<gx>,<gy>,<gz>   (offsets already removed)
- IMU_HOST = "ip":  the ESP32 runs a TCP server (telnet style); we connect to IMU_HOST:IMU_TCP_PORT.
      line format:  AccX:<ax>,AccY:<ay>,AccZ:<az>,GyroX:<gx>,GyroY:<gy>,GyroZ:<gz>
      This firmware does not remove the resting offset, so the first IMU_CALIBRATE_S seconds after
      connecting are averaged (keep the car STILL) and that offset is subtracted on the PC.

Runs in a background thread so the camera loop never waits for it. If no ESP32 is reachable,
nothing happens: `connected` stays False and the monitor keeps going without the sensor.
"""
import socket
import threading
import time
from collections import deque, namedtuple

import config as C

# t_dev: device clock (s) | ax..az: m/s^2 | gx..gz: deg/s | t_pc: PC time.perf_counter() on arrival
Sample = namedtuple("Sample", "t_dev ax ay az gx gy gz t_pc")

_KV_KEYS = ("AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ")


def parse(line, t_pc=0.0):
    """One text line -> Sample, or None if it is not a valid IMU line.
    Accepts both the 'IMU,...' format and the 'AccX:..,AccY:..' format (which has no device
    clock, so the PC arrival time is used as t_dev)."""
    line = line.strip()
    if line.startswith("AccX:"):
        try:
            kv = dict(p.split(":", 1) for p in line.split(","))
            ax, ay, az, gx, gy, gz = (float(kv[k]) for k in _KV_KEYS)
        except (ValueError, KeyError):
            return None
        return Sample(t_pc, ax, ay, az, gx, gy, gz, t_pc)
    parts = line.split(",")
    if len(parts) != 9 or parts[0] != "IMU":
        return None
    try:
        ms = int(parts[2])
        ax, ay, az, gx, gy, gz = (float(v) for v in parts[3:])
    except ValueError:
        return None
    return Sample(ms / 1000.0, ax, ay, az, gx, gy, gz, t_pc)


def _offset_fields():
    """Fields with a resting offset: every gyro axis and the two horizontal accel axes (forward + sideways).
    The vertical accel axis (IMU_YAW_AXIS) carries gravity and is left alone."""
    return [f"a{a}" for a in "xyz" if a != C.IMU_YAW_AXIS] + ["gx", "gy", "gz"]


class ImuReader:
    def __init__(self, port=None, host=None):
        self.host = getattr(C, "IMU_HOST", None) if host is None else host
        if port is None:
            port = C.IMU_TCP_PORT if self.host else C.IMU_PORT
        self.port = port
        self.device = None       # IP address of the ESP32 once it has sent something
        self.count = 0           # readings received
        self.last_rx = None      # perf_counter() of the last reading
        self._buf = deque(maxlen=2000)
        self._lock = threading.Lock()
        self._sock = None
        self._thread = None
        self._running = False
        self._bias = None        # {field: resting offset} for the horizontal accel axes + gyro (None = none yet)
        self._calib = []
        self._rz_t = None        # device time of the last re-zero step

    # ------------------------------------------------------------ start / stop
    def start(self):
        """Start receiving. Returns False (and the program carries on) if that is impossible."""
        if self.host:
            self._running = True
            self._thread = threading.Thread(target=self._run_tcp, name="imu-reader", daemon=True)
            self._thread.start()
            return True
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._sock.bind(("", self.port))
            self._sock.settimeout(0.2)
        except OSError as e:
            print(f"Sensor: could not listen on UDP port {self.port} ({e}). Continuing with camera only.")
            self._sock = None
            return False
        self.port = self._sock.getsockname()[1]
        self._running = True
        self._thread = threading.Thread(target=self._run_udp, name="imu-reader", daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._running = False
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    @property
    def describe(self):
        return f"TCP {self.host}:{self.port}" if self.host else f"UDP port {self.port}"

    # ------------------------------------------------------------ UDP (ESP32 broadcasts)
    def _run_udp(self):
        while self._running:
            try:
                data, addr = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except (OSError, AttributeError):
                break
            now = time.perf_counter()
            samples = [s for s in (parse(l, now) for l in data.decode("ascii", "ignore").splitlines()) if s]
            self._store([self._apply(s) for s in samples], addr[0], now)

    # ------------------------------------------------------------ TCP (ESP32 is the server)
    def _run_tcp(self):
        warned = False
        while self._running:
            try:
                sock = socket.create_connection((self.host, self.port), timeout=10.0)
            except OSError as e:
                if not warned:
                    print(f"Sensor: cannot reach {self.host}:{self.port} ({e}). Retrying in the background...")
                    warned = True
                time.sleep(1.0)
                continue
            warned = False
            # WiFi often stalls for 1-3 s while the link itself is fine. Dropping the socket on such a
            # short gap only makes things worse (reconnect + the ESP32 may still be serving the old
            # client), so wait much longer before giving up. `connected` still shows NO SENSOR meanwhile.
            sock.settimeout(getattr(C, "IMU_TCP_IDLE_S", 10.0))
            self._sock = sock
            self._calib = []    # keep a finished calibration: the sensor offset does not change on reconnect
            if self._bias is None:
                print(f"Sensor: TCP connected to {self.host}:{self.port}. "
                      f"Keep the car still for {C.IMU_CALIBRATE_S:g} s (calibrating)...")
            else:
                print(f"Sensor: TCP reconnected to {self.host}:{self.port} (keeping the calibration).")
            pending = b""
            try:
                while self._running:
                    data = sock.recv(4096)
                    if not data:
                        raise OSError("connection closed by the sensor")
                    pending += data
                    *lines, pending = pending.split(b"\n")
                    now = time.perf_counter()
                    samples = [s for s in (parse(l.decode("ascii", "ignore"), now) for l in lines) if s]
                    self._store([c for c in (self._calibrate(s) for s in samples) if c], self.host, now)
            except (OSError, socket.timeout) as e:
                if self._running:
                    print(f"Sensor: TCP connection lost ({e}). Reconnecting...")
            finally:
                self._sock = None
                try:
                    sock.close()
                except OSError:
                    pass
                time.sleep(0.5)

    def _calibrate(self, s):
        """Collect the resting offset first, then return offset-corrected samples."""
        if C.IMU_CALIBRATE_S <= 0:
            return s
        if self._bias is None:
            self._calib.append(s)
            if s.t_pc - self._calib[0].t_pc < C.IMU_CALIBRATE_S:
                return None
            n = len(self._calib)
            # every gyro axis, and the two horizontal accel axes (forward + sideways); the vertical one
            # (IMU_YAW_AXIS) carries gravity and is left alone
            self._bias = {f: sum(getattr(c, f) for c in self._calib) / n for f in _offset_fields()}
            self._calib = []
            print(f"Sensor: calibration done ({n} readings). Offset "
                  + " ".join(f"{f}={v:+.2f}" for f, v in self._bias.items()) + "  (m/s^2, deg/s)")
            return None
        return self._apply(s)

    def _apply(self, s):
        """Subtract the resting offsets (if any) from one reading."""
        bias = self._bias   # one read: rezero() swaps in a new dict from the main thread
        return s if not bias else s._replace(**{f: getattr(s, f) - b for f, b in bias.items()})

    def rezero(self, s):
        """Call for each offset-corrected reading `s` while the car is confirmed standing still (never while it
        moves). What is left on the horizontal accel axes and the gyro is then an offset (tilt, gyro drift), so the
        offsets move a little towards it (exponential average, REZERO_RATE per second)."""
        dt = None if self._rz_t is None else s.t_dev - self._rz_t
        self._rz_t = s.t_dev
        if dt is None or not 0 < dt < 0.5:   # first step, or a gap since the last re-zero
            dt = 0.01
        k = min(1.0, C.REZERO_RATE * dt)
        bias = dict(self._bias or {})
        for f in _offset_fields():
            bias[f] = bias.get(f, 0.0) + k * getattr(s, f)
        self._bias = bias                    # swapped in whole, so the reader thread never sees half an update

    @property
    def offsets(self):
        """Current resting offsets {field: value} (m/s^2, deg/s), empty if none."""
        return dict(self._bias or {})

    # ------------------------------------------------------------ shared
    def _store(self, samples, device, now):
        if not samples:
            return
        with self._lock:
            self._buf.extend(samples)
            self.count += len(samples)
            self.last_rx = now
            self.device = device

    def read(self):
        """All readings received since the last call (oldest first)."""
        with self._lock:
            out = list(self._buf)
            self._buf.clear()
        return out

    @property
    def connected(self):
        """True while readings keep arriving (gap shorter than IMU_TIMEOUT_S)."""
        return self.last_rx is not None and time.perf_counter() - self.last_rx < C.IMU_TIMEOUT_S
