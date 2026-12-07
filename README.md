# ArUco robot tracker

Tracks a printed ArUco marker (DICT_6X6_250) from an overhead webcam: speed, acceleration,
motion state, route following, live dashboard, CSV log.

## Setup
    pip install opencv-contrib-python numpy

## Workflow
1. `python generate_marker.py` -> `marker_0.png`. Print it so the **black square is exactly
   `MARKER_SIZE_CM` wide** (config.py, default 8 cm) and stick it flat on top of the object.
2. `python track_editor.py` -> draw the route, `s` + click = game START, `f` + click = FINISH, press `w` to save `track.json`.
3. `python monitor.py` -> full-screen animated city dashboard: the marker is drawn as a car driving
   through a generated Dubai-style city, with a small telemetry panel bottom-right.
   Logs to `logs/camera/run_<datetime>.csv`.
   With `COMBINED_VIEW = True` (default) it opens the Camera window and one "Driver Behaviour Test" window: board map + timer,
   speedometer, odometer, HARD event counts, score, event log and START / STOP (click, `g` or space) -
   see `ui/combined.py`; `python ui/combined.py` writes `combined_preview.png` from fake data.

## City map
- The city is generated (not a real map) around your route: `track.json` becomes a highway,
  buildings keep clear of it, and the path the car drives is paved as a road behind it.
  Animated: water shimmer, twinkling windows, ambient traffic, tower beacon.
- The whole camera view is mapped onto the screen, so driving across the camera view drives the
  car across the city.
- `config.py`: `MAP_THEME` = `board` (default: model board like `docs/board_render.png`, see `maps/board_map.py`), `day`, `night`, `neon`, `blueprint` or `minimal`
  (`python preview_themes.py` renders all of them into `theme_previews/`); `MAP_SEED` gives a different city layout; `MAP_STYLE = "satellite"` / `"streets"` /
  `"dark"` switches to a real Downtown Dubai map instead (downloaded once into `map_cache/`).

## Motion sensor (optional): ESP32 + MPU-6050
The camera gives **position and speed**. **Accelerating / braking / turning come only from the
sensor**, and there is no automatic switch to the camera: without the sensor the state shows
**NO SENSOR** and the dashboard shows `(no sensor)` in orange (`(sensor)` in green when it is
working). STOPPED still comes from the camera speed. To use the camera for everything instead
(no sensor), set `MOTION_SOURCE = "camera"` in `config.py`.

**1. Wiring** (ESP32 unplugged while wiring)

| MPU-6050 | ESP32 |
|---|---|
| VCC | 3V3 |
| GND | GND |
| SCL | GPIO 22 (D22) |
| SDA | GPIO 21 (D21) |

Leave XDA, XCL, AD0 and INT empty. Stick the sensor **flat and firm** on the car with the
**X arrow pointing forward**.

**2. Arduino IDE (one time)**: install Arduino IDE 2. Under File -> Preferences -> "Additional
boards manager URLs", add `https://espressif.github.io/arduino-esp32/package_esp32_index.json`.
Then install **esp32 by Espressif Systems** (Boards Manager) and **Adafruit MPU6050** (Library
Manager, "Install All").

**3. Upload**: open `sensor/firmware/esp32_mpu6050/esp32_mpu6050.ino` and type your WiFi name and
password at the top (2.4 GHz WiFi, the same network as this PC). Select Tools -> Board ->
**ESP32 Dev Module** and Tools -> Port -> your COM port, then click Upload (hold **BOOT** if it
hangs on "Connecting..."). In Tools -> Serial Monitor at 115200 baud you should see "WiFi
connected" and then `forward ... turn ...` lines. No COM port? Install the CP210x or CH340 USB
driver, whichever chip sits next to the USB socket.

**4. Run**: power the ESP32 (USB power bank on the car) and **keep the car still for 3 s**
(calibration). Then run `python monitor.py` as usual. The first time, Windows Firewall asks
about Python: allow it on **private networks**, otherwise the readings are blocked.

**Tuning** (`config.py`, section "motion sensor"): accelerating and braking swapped -> set
`IMU_FORWARD_SIGN = -1`. Left and right swapped -> set `IMU_YAW_SIGN = -1`. Bumps cause false
braking -> raise `IMU_ACCEL_THRESHOLD` / `IMU_BRAKE_THRESHOLD` or `IMU_FILTER_S`. Turning too
sensitive -> raise `TURN_THRESHOLD_DPS`.
The bottom-right panel has a **SENSOR (MPU-6050)** section: moving, turning, angle, acceleration,
speed and distance. Angle, speed and distance are added up from the sensor over time, so they drift
and are marked **(est.)**. The speed estimate goes back to 0 whenever the car stands still. If MOVING says YES
while the car is still, raise `IMU_MOVING_STD`. Sensor readings are logged to `logs/imu/imu_<datetime>.csv`.

## ESP32 firmware
Three changes to the TCP sketch make the connection recover by itself and give the PC the ESP32's own
clock. Edit them in the Arduino IDE and upload again (the PC side needs no change: the reader already
understands both line formats and applies its calibration to both).

**1. Accept a new client** (the PC after a reconnect) instead of serving a dead one. In `loop()`:

```cpp
if (tcp.hasClient()) { if (client) client.stop(); client = tcp.available(); client.setNoDelay(true); }
```

**2. Keep WiFi up and fast.** In `setup()`, after `WiFi.begin(...)`:

```cpp
WiFi.setAutoReconnect(true); WiFi.setSleep(false);
```

**3. Send the device clock.** Send each reading as

```
IMU,<seq>,<millis>,ax,ay,az,gx,gy,gz
```

instead of `AccX:...,AccY:...`, where `<seq>` is a counter that goes up by one per reading and
`<millis>` is `millis()`. Event durations and the smoothing then use the ESP32 clock, so WiFi delays
no longer stretch or squeeze them. A gap in `<seq>` counts as lost readings, and a smaller `<seq>` or
`<millis>` counts as an ESP32 restart. Both are handled without restarting `monitor.py`.

With the PC's `IMU_TCP_IDLE_S = 3`, a dead connection is noticed within 3 s. The PC prints every
disconnect and reconnect with the time, and the data view shows **RECONNECTING**. The calibration is
kept across reconnects.

## Keys
| Script | Keys |
|---|---|
| track_editor | left click add - right click / `u` undo - `c` clear - `l` loop on/off - `a` add marker position - `s` then click = game START - `f` then click = game FINISH (may be the START spot) - `w` save - `q` quit |
| monitor | `g` START GAME / END GAME on the data view (30 s timer, score out of 100; or click the button; the game also ends by itself when the car reaches FINISH after leaving START and driving `GAME_MIN_DISTANCE_CM`, or `GAME_MIN_PROGRESS_PCT` of a loop; with `GAME_AUTO_START` the timer starts when the car leaves START) - `r` reset stats (or click RESET STATS) - `d` save every event since the reset as CSV to Downloads (or click DOWNLOAD CSV on the data view's EVENT LOG; folder: `EVENT_EXPORT_DIR`) - `f` full screen <-> windows (starts in windows: **Map**, **Data** and **Camera** each in their own window, drag them anywhere, e.g. the map onto a second screen) - `v` / Tab next view in full screen (camera, dashboard, map, data) - `m` map view in full screen - `q` / Esc quit |

## Kiosk / backend
A tablet kiosk (separate web app: kiosk + FastAPI backend + admin panel) registers each player (name + phone,
3 chances; the backend enforces the 3 chances and stores every score). This PC only makes outbound calls.
The game itself is unchanged: the kiosk adds a countdown in front of the normal START GAME and reports the score
exactly as the data view computes it.

1. In `config.py` set `BACKEND_ENABLED = True`, `BACKEND_URL` and `DEVICE_ID` (default `track-1`).
2. Put the device key in the environment variable named by `DEVICE_KEY_ENV` (never in a file), e.g.
   PowerShell `$env:TRACKER_DEVICE_KEY = "..."`, then `python monitor.py`.

Flow: the backend sends `start_session` (long poll `GET /api/device/commands`) -> the PC acks (`POST /api/device/ack`,
`accepted: false, reason: "busy"` while a game is armed / running, a countdown runs or a session is open; FOLLOW LINE
is switched off) -> a `COUNTDOWN_S` countdown with the player's name and attempt -> "GO!" and the existing
`toggle_game()` -> when the game ends (FINISH or button) its result goes to `POST /api/device/results`.
A status heartbeat (`POST /api/device/status`) goes out every `STATUS_ACTIVE_S` during a countdown / game, every
`STATUS_IDLE_S` otherwise.
- `g` / space (or the START button) during the countdown only cancels the countdown: no game, no result; the
  status then shows `session_id: null`. During a game `g` works as always (END GAME, reported with `end_reason: button`).
- Games started locally with `g` (no kiosk session) are not reported.
- Results are written to `OUTBOX_FILE` (`logs/outbox.jsonl`) first and resent (backoff 1..30 s) until the backend
  answers 2xx, also after a restart; the backend is idempotent on `session_id` (`{"duplicate": true}`).
- `distance_cm` is the distance driven in that game (from START), not the odometer since the program started.
- Header: `DRIVER <name> . 2/3` chip during a session and a dot next to the logo (green connected, orange offline).
  Idle shows "Register at the kiosk to drive"; the FINISH! card shows the name.
- `BACKEND_ENABLED = False` (default): no thread, no network, everything as before.

Try it without the web app: `python tools/fake_backend.py`, type `start Aisha 2 3`, watch the PC count down; `results`
lists what was received. Tests: `python tests/test_kiosk.py` (fake transport, no network).

## Other
- All settings (thresholds, windows, off-track distance, colours) are in `config.py`.
- `python tests/test_kinematics.py` and `python tests/test_imu.py` run the simulated tests (no camera or sensor needed).
- `python ui/combined.py` renders `combined_preview.png` and `combined_preview_countdown.png` (kiosk countdown).
- `python dashboard.py` renders `dashboard_preview.png` and `map_preview.png` from fake data.
- Only one program can use the webcam at a time: close the monitor before the editor.
