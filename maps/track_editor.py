"""Draw the route the object should follow. Run: python track_editor.py

Left click = add waypoint | right click / u = undo | c = clear | l = loop on/off
a = add marker position | s then click = game START | f then click = game FINISH (may be the START spot)
w = save (points, loop, START / FINISH) | q / Esc = quit
"""
import os
import sys

# modules live in sibling folders; make them importable when running this file directly
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("", "aruco", "fusion", "maps", "ui"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))

import cv2

import config as C
from track import Track, draw_track
from tracker import MarkerTracker, draw_detection

WIN = "Track editor"
HELP = "L-click add | R-click/u undo | c clear | l loop | a marker pos | s/f+click START/FINISH | w save | q quit"


def handle_click(track, state, x, y):
    """Left click: place START / FINISH if s / f was pressed just before, else add a waypoint."""
    place = state.get("place")
    if place == "start":
        track.start = (float(x), float(y))
        state["msg"] = "START placed (w = save)"
    elif place == "finish":
        track.finish = (float(x), float(y))
        state["msg"] = "FINISH placed (w = save)"
    else:
        track.add(x, y)
    state["place"] = None


def handle_key(track, state, k, det=None):
    """Editor keys (except q). Returns True when the track was saved."""
    if k == ord("u"):
        track.undo()
    elif k == ord("c"):
        track.clear()
    elif k == ord("l"):
        track.closed = not track.closed
    elif k == ord("s"):
        state["place"], state["msg"] = "start", "click the START point"
    elif k == ord("f"):
        state["place"], state["msg"] = "finish", "click the FINISH point (can be the START spot)"
    elif k == ord("a"):
        if det is not None and det.found:
            track.add(*det.center)
            state["msg"] = "added marker position"
        else:
            state["msg"] = "marker not visible!"
    elif k == ord("w"):
        if len(track.points) < 2:
            state["msg"] = "need at least 2 points"
        else:
            track.save()
            state["msg"] = f"saved to {C.TRACK_FILE}"
            print(f"Saved {len(track.points)} points + START / FINISH to {C.TRACK_FILE}")
            return True
    return False


def main():
    tracker = MarkerTracker()
    if not tracker.open():
        print(f"ERROR: could not open camera {C.CAMERA_INDEX}. Close other apps using it and check CAMERA_INDEX in config.py.")
        return 1

    track = Track.load() or Track()
    state = {"msg": "", "frame_size": None, "place": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            handle_click(track, state, x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            track.undo()

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    try:
        while True:
            frame = tracker.read()
            if frame is None:
                if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                    break
                continue
            h, w = frame.shape[:2]
            track.frame_size = (w, h)
            det = tracker.detect(frame)
            draw_detection(frame, det)
            scale = C.MARKER_SIZE_CM / det.side_px if det.found and det.side_px else None   # cm/px: finish circle
            draw_track(frame, track, cm_per_px=scale)

            cv2.rectangle(frame, (0, 0), (w, 54), (0, 0, 0), -1)
            cv2.putText(frame, HELP, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            info = f"points: {len(track.points)}   mode: {'LOOP' if track.closed else 'START -> FINISH'}   {state['msg']}"
            cv2.putText(frame, info, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WIN, frame)

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k != 255:
                handle_key(track, state, k, det)
    finally:
        tracker.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
