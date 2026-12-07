"""All tunable settings for the ArUco tracker. Edit values here, not in the code."""

# ---------------------------------------------------------------- camera
CAMERA_INDEX = 0         # which camera to open (0 = built-in laptop webcam; 1 = external Logitech C930e)
FRAME_WIDTH = 1280          # requested capture width in px
FRAME_HEIGHT = 720          # requested capture height in px
CAMERA_FOURCC = "MJPG"          # "" = driver default (built-in webcam); set "MJPG" for full frame rate on the C930e

# ---------------------------------------------------------------- marker
ARUCO_DICT = "DICT_6X6_250"  # dictionary the marker was generated from
MARKER_ID = 0               # ID to track (None = track the first marker found)
MARKER_SIZE_CM = 8.0        # real printed side length of the black square, in cm
# ---------------------------------------------------------------- motion analysis
SCALE_EMA_ALPHA = 0.1       # EMA weight for the cm-per-pixel scale (smaller = smoother)
SPEED_WINDOW_S = 0.25       # speed = least-squares slope of position over this window (s)
ACCEL_WINDOW_S = 0.5        # accel = least-squares slope of speed over this window (s)
MIN_SPEED_SAMPLES = 3       # samples needed in the window before a speed is trusted

STOP_SPEED = 2.0            # cm/s: below this the object counts as STOPPED
STOP_HYST = 2.0             # cm/s: speed must exceed STOP_SPEED + this to leave STOPPED
ACCEL_THRESHOLD = 15.0      # cm/s^2: acceleration above this -> ACCELERATING
BRAKE_THRESHOLD = 15.0      # cm/s^2: deceleration below -this -> BRAKING
HYST_FRACTION = 0.5         # a state is kept until accel falls inside this fraction of its threshold

# ---------------------------------------------------------------- reversing (camera)
# The car faces from the marker centre towards the middle of its first edge (corner 0 -> corner 1,
# the top edge of the printed marker), turned by MARKER_FRONT_DEG clockwise in the camera image.
MARKER_FRONT_DEG = 0.0      # 0 = marker top edge points to the front of the car; 90 / 180 / -90 if stuck turned; None = off
REVERSE_HOLD_S = 0.3        # moving the other way this long before switching to / from REVERSING

# ---------------------------------------------------------------- turning (camera and sensor)
TURN_THRESHOLD_DPS = 25.0   # deg/s: turning faster than this -> TURNING LEFT / RIGHT
TURN_HYST_FRACTION = 0.5    # a turn is kept until the rate falls inside this fraction of the threshold
TURN_WINDOW_S = 0.5         # camera only: turn rate = slope of the heading over this window (s)

# ---------------------------------------------------------------- motion sensor (ESP32 + MPU-6050, optional)
# Position and speed always come from the camera.
# MOTION_SOURCE decides where ACCELERATING / BRAKING / CRUISING and turning come from:
#   "sensor" = only the MPU-6050. No automatic switch: without the sensor the dashboard shows
#              NO SENSOR (STOPPED still comes from the camera speed).
#   "camera" = only the camera (the old behaviour, no sensor needed).
MOTION_SOURCE = "sensor"
IMU_ENABLED = True          # False = do not listen for the sensor at all
IMU_HOST = "192.168.2.92"   # ESP32 TCP server (telnet sketch, "AccX:..." lines). None = old UDP broadcast firmware
IMU_TCP_PORT = 23           # TCP port of the ESP32 server (WiFiServer tcp(23))
IMU_TCP_IDLE_S = 3.0        # TCP mode: no data for this long = dead connection, reconnect (calibration is kept)
IMU_CALIBRATE_S = 2.0      # TCP mode: average this long after connecting (car STILL) and subtract the offset
IMU_PORT = 4210             # UDP port; must match PC_PORT in the ESP32 program (only when IMU_HOST = None)
IMU_GAP_S = 1.0             # sensor clock jumps back (millis() restart) or skips more than this: events in progress dropped
IMU_LOG_FLUSH_S = 1.0       # write the sensor log (logs/imu/imu_*.csv) to disk at least this often (s)
IMU_TIMEOUT_S = 3.0         # no reading for this long = sensor disconnected -> NO SENSOR (WiFi pings spike to ~1 s, so allow 3 s)
IMU_MIN_SAMPLES = 10        # readings needed after (re)connecting before the sensor is used
IMU_FILTER_S = 0.15         # smoothing time (s): bigger = calmer but slower to react
IMU_ACCEL_THRESHOLD = 25.0  # cm/s^2 forward push -> ACCELERATING (raise if bumps trigger it)
IMU_BRAKE_THRESHOLD = 25.0  # cm/s^2 backward push -> BRAKING
IMU_MOVING_STD = 8.0        # cm/s^2: motor vibration above this = MOVING (raise if it says YES while still)
IMU_MOVING_GYRO_DPS = 5.0   # deg/s: rotating faster than this also counts as moving
IMU_MOVING_WINDOW_S = 0.4   # vibration is measured over this window (s)
IMU_STILL_S = 0.3           # calm this long = standing still (speed estimate is reset to 0)
# Mounting: which sensor axis points forward / up, and +1 or -1 to flip it.
IMU_FORWARD_AXIS = "x"      # the X arrow on the board points to the front of the car
IMU_FORWARD_SIGN = 1        # set -1 if ACCELERATING and BRAKING come out swapped
IMU_YAW_AXIS = "z"          # Z = vertical when the board lies flat
IMU_YAW_SIGN = 1            # set -1 if LEFT and RIGHT come out swapped

# ---------------------------------------------------------------- braking / hard acceleration events (sensor)
# Acceleration = speed going up (+), braking = speed going down (-). Values in cm/s^2 of smoothed forward accel.
# No events while REVERSING. Run `python tools/learn_thresholds.py` on logs/imu files for suggested values.
ACCEL_NORMAL_MIN = 20.0     # speeding up harder than this starts an acceleration event (every one is HARD)
ACCEL_MEDIUM_MIN = 20.0     # = NORMAL / HARD: no MEDIUM level (the UI shows HARD only)
ACCEL_HARD_MIN = 20.0       # = NORMAL: every acceleration event is HARD (HARSH ACCELERATION)
BRAKE_NORMAL_MIN = 25.0     # braking harder than this starts a braking event (ends inside EVENT_HYST x this)
BRAKE_MEDIUM_MIN = 25.0     # = NORMAL / HARD: no MEDIUM level (the UI shows HARD only)
BRAKE_HARD_MIN = 25.0       # = NORMAL: every braking event is HARD (EXTREME BRAKING); keep <= BRAKE_PEAK_MAX
BRAKE_PEAK_MAX = 200.0      # braking peaks are capped here (table, CSV, export); an event at the cap is HARD
EVENT_HYST = 0.5            # an event ends when the accel falls inside this fraction of its start threshold
EVENT_MIN_DURATION_S = 0.3  # shorter events are bumps, not braking / accelerating
EVENT_GLITCH_CM_S2 = 300.0  # raw readings bigger than this are spikes and are ignored
EVENT_GLITCH_HOLD_S = 0.3   # also ignore this long after a spike (its smoothed tail)
# Cornering = turning faster than TURN_THRESHOLD_DPS while max(|forward|, |sideways|) accel reaches CORNER_MEDIUM_MIN.
# Sideways = the horizontal axis that is neither IMU_FORWARD_AXIS nor IMU_YAW_AXIS. No NORMAL level.
CORNER_MEDIUM_MIN = 20.0    # accel during a turn from here starts a cornering event (own value, not ACCEL_*)
CORNER_HARD_MIN = 20.0      # = CORNER_MEDIUM_MIN: every cornering event is HARD (HARSH CORNERING)
EVENT_MAX_DURATION_S = 5.0  # longer acceleration / braking events are not real (sensor offset): discarded
CORNER_MAX_DURATION_S = 5.0 # longer cornering events are discarded
CORNER_MAX_DEG = 360.0      # corners that turned more than this are discarded

# ---------------------------------------------------------------- standing still: event gate + auto re-zero (sensor)
# Standing still = camera says STOPPED while the marker is seen; off camera = no motor vibration (sensor).
# No events start while standing still. The resting offsets (tilt, gyro drift) are re-measured automatically.
REZERO_STILL_S = 1.0        # standing still this long before the sensor offsets are re-zeroed
REZERO_RATE = 0.5           # 1/s: how fast the offsets follow while re-zeroing (0.5 = about 2 s to settle)
STILL_MAX_ROT_DPS = 5.0     # marker seen: camera STOPPED only counts as standing still if the marker turns slower than this
STILL_ROT_WINDOW_S = 0.5    # the marker's turn rate is measured over this window (s)
REZERO_MAX_GYRO_DPS = 8.0   # re-zero step skips the gyro if it reads more than this (unless the camera proves standstill)
REZERO_MAX_ACCEL = 40.0     # cm/s^2: re-zero step skips the accel axes above this (same exception)
OFFSET_WARN_MAX_S = 5.0     # the SENSOR OFFSET warning clears after this at the latest (also as soon as the car moves)
OFFSET_WARN_S = 1.0         # standing still but accel / turn rate above the event thresholds this long -> SENSOR OFFSET

# ---------------------------------------------------------------- track following
import os as _os
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
TRACK_FILE = _os.path.join(_ROOT, "maps", "track.json")   # where track_editor.py saves / monitor.py loads the route
OFF_TRACK_CM = 10.0         # farther than this from the line = OFF TRACK (corridor is +/- this)

# ---------------------------------------------------------------- logging / terminal
LOG_DIR = _os.path.join(_ROOT, "logs", "camera")            # one run_<datetime>.csv is written here per run
IMU_LOG_DIR = _os.path.join(_ROOT, "logs", "imu")          # sensor readings, one imu_<datetime>.csv per run
EVENT_EXPORT_DIR = _os.path.join(_os.path.expanduser("~"), "Downloads")  # DOWNLOAD CSV (key d) saves here; missing -> IMU_LOG_DIR
CSV_FLUSH_EVERY = 30        # flush the CSV to disk every N rows
PRINT_INTERVAL_S = 5.0      # periodic terminal summary; state changes print immediately

# ---------------------------------------------------------------- dashboard
DASHBOARD_SIZE = (1920, 1080)  # default render size; the dashboard is redrawn at the real window size
GRAPH_SECONDS = 10.0        # time span of the speed graph in the small telemetry panel
TRAIL_MAX = 600             # number of past positions kept for the map trail
TRAIL_COLOR = (255, 130, 0) # colour of the driven path (trajectory) on the map, in B,G,R order (blue)
TRAIL_WIDTH = 8             # width of the driven path on the map (was 18)
TRAIL_OPACITY = 0.5         # 0 = invisible ... 1 = solid
LIVE_DEADBAND_CM_S2 = 5.0   # live accel display: smaller values show CRUISING / STOPPED (no ACCEL / BRAKING flicker at idle)
ACCEL_BAR_MAX = 100.0       # cm/s^2 shown at the end of the acceleration bar
SHOW_DASHBOARD = True       # False = camera window only
FULLSCREEN = False          # False = separate windows (see SEPARATE_DATA_WINDOW); True = one full-screen window (v switches view)
SEPARATE_DATA_WINDOW = True # windows mode: Map window (map only) + Data window (telemetry panel) + Camera window;
                            # False = the old Camera + Dashboard (map with panel) windows
START_VIEW = "dashboard"       # first full-screen view: "camera", "dashboard" or "map"
COMBINED_VIEW = True        # one screen with map + dashboard together (ui/combined.py): windows mode shows it plus the
                            # Camera window, full-screen "dashboard" view shows it; False = the windows / views above
UI_TITLE = "DRIVER BEHAVIOUR TEST"                          # combined screen: header title
UI_SUBTITLE = "Live vehicle telematics . Dubai city circuit"  # " . " is drawn as a middle dot
ROUTE_NAME = "Sheikh Zayed Rd -> Downtown -> Trade Centre"   # map chip; " -> " is drawn as an arrow

# ---------------------------------------------------------------- map (dashboard background)
# "city" = animated, generated Dubai-style city built around the route (not a real map);
# "satellite" / "streets" / "dark" = real Downtown Dubai tiles (downloaded once, needs internet)
MAP_STYLE = "city"
MAP_THEME = "board"         # city look: "board" (model board, docs/board_render.png), "night", "day", "neon", "blueprint" or "minimal"
MAP_SEED = 7                # change to generate a different city layout
MAP_CENTER = (25.1972, 55.2744)  # real-map modes only: (lat, lon) map centre - Downtown Dubai / Burj Khalifa
MAP_ZOOM = 16               # tile zoom: 15 = wider area, 17 = closer streets
MAP_BRIGHTNESS = 0.75       # dim the map so the car and route stand out (1.0 = original)
MAP_IMAGE_SIZE = (2048, 1152)  # stitched map size in px (16:9 like the camera frame)
MAP_CACHE_DIR = _os.path.join(_ROOT, "maps", "map_cache")  # downloaded map is stored here (delete to re-download)
MAP_LABEL = "CITY DRIVE SIMULATION"
# The whole camera frame is mapped onto the map area, so moving the car across the
# camera view drives it across this part of Dubai.

# ---------------------------------------------------------------- colours (BGR)
STATE_COLORS = {
    "ACCELERATING": (80, 200, 60),
    "CRUISING": (220, 170, 40),
    "BRAKING": (50, 50, 230),
    "STOPPED": (150, 150, 150),
    "NO SIGNAL": (60, 60, 60),
    "NO SENSOR": (0, 140, 255),
    "REVERSING": (220, 110, 200),
}
TOAST_S = 3.0               # data view: how long the DOWNLOAD CSV message stays on screen (s)

# ---------------------------------------------------------------- data view theme (BGR)
THEME_NAME = "light"        # "light" = white + Locator blue, "dark" = the old dark look
THEMES = {
    "light": {
        "bg": (250, 246, 242),          # page: very light blue-grey (RGB 242,246,250)
        "card": (255, 255, 255),
        "card_edge": (232, 226, 220),
        "shadow": (226, 220, 214),      # soft shadow under the cards (None = none)
        "text": (42, 23, 15),           # navy (RGB 15,23,42)
        "label": (139, 116, 100),       # slate (RGB 100,116,139)
        "dim": (184, 170, 158),         # dimmed values (zero counts, CRUISING / STOPPED)
        "accent": (242, 97, 22),        # Locator blue #1661F2: card tops, score, buttons, timer
        "accent_dark": (190, 70, 12),   # pressed button
        "accel": (60, 165, 40),
        "brake": (55, 55, 225),
        "corner": (185, 70, 150),
        "NORMAL": (11, 180, 245),       # level chips: amber / orange / red
        "MEDIUM": (22, 115, 249),
        "HARD": (38, 38, 220),
        "chip_text": {"NORMAL": (42, 23, 15), "MEDIUM": (255, 255, 255), "HARD": (255, 255, 255)},
        "ok": (60, 165, 40),            # sensor connected
        "bad": (22, 115, 249),          # not connected / reconnecting / offset
        "warn": (6, 119, 217),          # timer in the last GAME_WARN_S
        "over": (38, 38, 220),          # overtime timer
        "over_bg": (236, 236, 254),     # overtime card: light red
        "bar_bg": (240, 232, 226),
        "row_alt": (252, 250, 248),
        "row_new": (254, 240, 232),     # newest finished event: light blue
        "row_ongoing": (246, 244, 242),
        "button_text": (255, 255, 255),
        "disabled_bg": (240, 236, 232),
        "disabled_text": (184, 170, 158),
        "header_bg": (255, 255, 255),
        "start_flag": (60, 165, 40),    # map: START flag (green), FINISH flag (dark chequers), finish radius (blue)
        "finish_flag": (42, 23, 15),
        "finish_ring": (242, 97, 22),
    },
    "dark": {
        "bg": (18, 18, 18), "card": (32, 30, 28), "card_edge": (58, 56, 54), "shadow": None,
        "text": (235, 235, 235), "label": (150, 150, 150), "dim": (120, 120, 120),
        "accent": (255, 190, 60), "accent_dark": (60, 60, 230),
        "accel": (90, 210, 90), "brake": (70, 70, 245), "corner": (220, 120, 200),
        "NORMAL": (0, 215, 255), "MEDIUM": (0, 140, 255), "HARD": (60, 60, 235),
        "chip_text": {"NORMAL": (20, 20, 20), "MEDIUM": (20, 20, 20), "HARD": (20, 20, 20)},
        "ok": (90, 210, 90), "bad": (0, 140, 255), "warn": (0, 190, 255), "over": (70, 70, 245),
        "over_bg": (40, 36, 70), "bar_bg": (48, 46, 44), "row_alt": (38, 36, 34), "row_new": (56, 54, 52),
        "row_ongoing": (44, 42, 40), "button_text": (255, 255, 255), "disabled_bg": (36, 34, 32),
        "disabled_text": (85, 85, 85), "header_bg": (24, 22, 20),
        "start_flag": (0, 200, 0), "finish_flag": (0, 0, 230), "finish_ring": (0, 0, 230),
    },
}
THEME = THEMES[THEME_NAME]
EVENT_COLORS = {k: THEME[v] for k, v in (("ACCEL", "accel"), ("BRAKE", "brake"), ("CORNER", "corner"),
                                         ("NORMAL", "NORMAL"), ("MEDIUM", "MEDIUM"), ("HARD", "HARD"))}
LOGO_FILE = _os.path.join(_ROOT, "docs", "locator_logo.png")   # header logo (large transparent PNG)
LOGO_CACHE = _os.path.join(MAP_CACHE_DIR, "locator_logo_small.png")  # cropped small copy, made on first use
BOARD_NAME = "RC Tracker"   # shown in the header next to DRIVING TEST

# ---------------------------------------------------------------- driving game (data view)
GAME_TIME_S = 30.0          # countdown per game; not ended at 0:00 -> OVERTIME (counts on in red)
GAME_MAX_OVERTIME_S = 30.0  # overtime reaches -0:30 -> the game ends by itself (end_reason "time"); None = no limit
GAME_WARN_S = 10.0          # timer turns amber in the last this many seconds
SCORE_POINTS = {"braking": 35, "acceleration": 25, "cornering": 25, "time": 15}   # out of 100
SCORE_DEDUCT = {            # points lost per event, by type and level (a category never goes below 0)
    "braking": {"NORMAL": 3, "MEDIUM": 7, "HARD": 12},
    "acceleration": {"NORMAL": 2, "MEDIUM": 5, "HARD": 10},
    "cornering": {"MEDIUM": 5, "HARD": 10},
}
# START / FINISH: saved with the track (track editor: s / f then click); these are the fallbacks
GAME_START_PX = None        # (x, y) camera px when track.json has no "start"; None = first track point
GAME_FINISH_PX = None       # (x, y) camera px when track.json has no "finish"; None = last track point (loop: the first)
GAME_FINISH_RADIUS_CM = 8.0 # FINISH (and the START zone) = within this distance of the point
GAME_FINISH_TRIGGER_CM = 15.0  # FINISH counts within this distance of the finish point
                               # (detection only; the drawn circle still uses GAME_FINISH_RADIUS_CM)
GAME_MIN_DISTANCE_CM = 100.0  # FINISH counts only after leaving START and driving this far ...
GAME_MIN_PROGRESS_PCT = 50.0  # ... or (closed track) covering this much of the track
GAME_AUTO_START = False     # True: START GAME arms the game; the timer starts when the car leaves the START zone
FINISH_POPUP_S = 5.0        # map: how long the FINISH! card stays
TIME_PENALTY_EVERY_S = 4.0  # overtime: TIME_PENALTY_POINTS lost for every completed this many seconds
TIME_PENALTY_POINTS = 1

# ---------------------------------------------------------------- FOLLOW LINE mode (header switch / key l)
# Demo while no customer is driving: the car follows the line on its own, the screen shows only the map and a
# vehicle card (no accel / braking / cornering). Three checkpoints along the route raise a popup + toast in order.
FOLLOW_TITLE = "LIVE FLEET TRACKING"
FOLLOW_SUBTITLE = "Autonomous line follower . Dubai city circuit"   # " . " is drawn as a middle dot
FOLLOW_DRIVER = "John Doe"
FOLLOW_VEHICLE = "Hiace U86734"
FOLLOW_ADDRESS = "Sheikh Zayed Road, Trade Centre 1, Dubai, United Arab Emirates"
FOLLOW_CHECKPOINTS = (      # (where on the route in % of its length, map label, message when the car gets there)
    (20.0, "TASK", f"Task assigned to driver {FOLLOW_DRIVER}"),
    (50.0, "FUEL", "Fuel added"),
    (80.0, "INSPECT", "Inspection done"),
)
FOLLOW_REACH_CM = 12.0      # a checkpoint counts as reached within this distance (cm)
FOLLOW_ZONE_CM = 25.0       # "Geozone" on the vehicle card: within this distance of a checkpoint
FOLLOW_POPUP_S = 4.0        # how long the bubble over the reached checkpoint stays (s)
FOLLOW_TOAST_S = 4.0        # how long the toast at the bottom stays (s)

TURN_COLOR = (0, 180, 255)  # amber: turn lamp on the dashboard and blinkers on the car
TRACK_COLOR = (255, 255, 255)
START_COLOR = (0, 200, 0)
FINISH_COLOR = (0, 0, 230)
CORRIDOR_COLOR = (200, 150, 40)

# ---------------------------------------------------------------- kiosk / backend (net/, see README "Kiosk / backend")
# A tablet kiosk registers the player (name + phone, 3 chances); the backend sends start_session to this PC, which
# shows a countdown and then presses the normal START GAME. Every kiosk game's score is posted back as computed here.
BACKEND_ENABLED = True      # False = exactly the old behaviour: no thread, no network
BACKEND_URL = "http://127.0.0.1:8000"
DEVICE_ID = "track-1"
DEVICE_KEY_ENV = "TRACKER_DEVICE_KEY"   # NAME of the environment variable holding the key (never the key itself)
COUNTDOWN_S = 6             # countdown before the game starts (the command's countdown_s wins if it sends one)
GO_SHOW_S = 0.8             # "GO!" stays on screen this long after the countdown
SUMMARY_SHOW_S = 20.0       # results popup (backend player_summary: all attempts + best) stays this long
STATUS_ACTIVE_S = 0.5       # status heartbeat during the countdown / a game (s)
STATUS_IDLE_S = 2.0         # status heartbeat otherwise (s)
OUTBOX_FILE = _os.path.join(_ROOT, "logs", "outbox.jsonl")   # results waiting to be sent (survives a restart)
