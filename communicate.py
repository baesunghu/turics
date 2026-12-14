"""360-degree ping-pong launcher: scan one turn, pick the odd-coloured cup,
turn to it, fine-aim on the live image, fire.  Serial protocol: turics/link.py.

Model: single-class cup detector fine-tuned with tools/finetune_cup.py and
exported with tools/export_ncnn_fast.py (raw head, 256x192 input).
"""
import math
import statistics
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, render_template_string
from picamera2 import Picamera2

from turics.color_select import OddCupSelector, cup_color
from turics.detector import FastDetector
from turics.link import LauncherLink
from turics.scan import Scanner, fine_aim

# ============================================================
# 1. Configuration
# ============================================================

IMG_W, IMG_H = 320, 240          # camera
IN_W, IN_H = 256, 192            # network input (4:3, multiple of 32)

MODEL_DIR = "yolo11n_cup_ncnn_model"
USE_INT8 = False                 # True after tools/quantize_int8.sh
NCNN_THREADS = 4

CONF = 0.40
IOU_THRESHOLD = 0.45
MAX_DET = 10

SERIAL_PORT = "/dev/ttyACM0"
SERIAL_BAUD = 115200
JPEG_QUALITY = 80
REPORT_INTERVAL = 1.0

HFOV_DEG = 62.2
VFOV_DEG = 48.8
CENTER_X, CENTER_Y = IMG_W / 2, IMG_H / 2
FX = CENTER_X / math.tan(math.radians(HFOV_DEG / 2))
FY = CENTER_Y / math.tan(math.radians(VFOV_DEG / 2))

# "fixed": camera does not move. Every frame: pick the odd-coloured cup among
#          the cups in view and send "T,<angle_x>,<angle_y>" (or "N" if none).
# "scan" : 360-degree launcher with pan/tilt motors (scan -> aim -> fire).
MODE = "fixed"

# Launcher / scan
SCAN_DEG_PER_S = 60.0        # only used if the Arduino sends no P,<pan> lines
SCAN_TURN_DEG = 365.0        # a little over one turn so the seam is covered
# Tilt rows scanned one after another. Camera VFOV is 48.8 deg, so rows
# ~40 deg apart overlap a little. One row [0.0] if all cups fit in the view.
SCAN_TILTS = [-25.0, 15.0]
ROW_SETTLE_S = 0.6           # time to move tilt between rows
AIM_TOL_DEG = 0.7            # fire when |error| below this on both axes
AIM_GAIN = 0.8               # fraction of the measured error sent per step
AIM_SETTLE_S = 0.15          # wait after each correction (motion blur)
AIM_TIMEOUT_S = 4.0
GOTO_TIMEOUT_S = 6.0
EXPOSURE_US = 4000           # short exposure against blur while rotating
CAPTURE_LAG_S = 0.010        # capture_array() return -> mid-exposure

DEG_PER_PX = HFOV_DEG / IMG_W

# ============================================================
# 2. Model / serial
# ============================================================

detector = FastDetector(MODEL_DIR, IN_W, IN_H, conf=CONF, iou=IOU_THRESHOLD,
                        threads=NCNN_THREADS, max_det=MAX_DET, int8=USE_INT8)
print(f"[NCNN] {MODEL_DIR} {IN_W}x{IN_H} int8={USE_INT8} threads={NCNN_THREADS}")
link = LauncherLink(SERIAL_PORT, SERIAL_BAUD, SCAN_DEG_PER_S)

app = Flask(__name__)
frame_lock = threading.Lock()
latest_vis = None          # raw frame + overlays; JPEG encoded in the HTTP thread
status = {"state": "INIT", "info": ""}

HTML_PAGE = """<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8">
<title>Turics Launcher</title><style>body{background:#111;color:#eee;
font-family:sans-serif;text-align:center}img{width:640px;max-width:95%}</style>
</head><body><h2>Turics Launcher</h2><img src="/video_feed">
<p><a href="/scan" style="color:#8cf">다시 스캔</a></p></body></html>"""


def calculate_angles(cx, cy):
    return (math.degrees(math.atan((cx - CENTER_X) / FX)),
            math.degrees(math.atan((CENTER_Y - cy) / FY)))


def add_colors(frame, dets):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    for d in dets:
        d["color"] = cup_color(hsv, d["xyxy"])


def draw(frame, dets, pan, tilt):
    vis = frame.copy()
    cv2.drawMarker(vis, (int(CENTER_X), int(CENTER_Y)), (255, 255, 255),
                   cv2.MARKER_CROSS, 20, 1)
    for d in dets:
        x1, y1, x2, y2 = d["xyxy"]
        hue = d["color"][0]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 1)
        cv2.putText(vis, f"{d['conf']:.2f} h:{'-' if hue is None else int(hue)}",
                    (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
    cv2.putText(vis, f"{status['state']} pan:{pan:.1f} tilt:{tilt:.1f} {status['info']}", (6, IMG_H - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)
    return vis

# ============================================================
# 3. Scan -> pick -> goto -> fine aim -> fire
# ============================================================

rescan = threading.Event()


def tracker_worker():
    global latest_vis
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(
        main={"size": (IMG_W, IMG_H), "format": "RGB888"},  # BGR byte order
        buffer_count=2, queue=False,
        controls={"FrameRate": 60, "ExposureTime": EXPOSURE_US}))
    cam.start()
    time.sleep(1)
    for _ in range(3):
        detector(cam.capture_array())  # warm-up

    if MODE == "fixed":
        return fixed_worker(cam)

    scanner = Scanner()
    target = None
    row = 0
    state, t_state = "SCAN", time.monotonic()
    link.scan(SCAN_TILTS[0])
    t_last_adj = 0.0
    times = []
    t_report = time.monotonic()

    def set_state(s, info=""):
        nonlocal state, t_state
        state, t_state = s, time.monotonic()
        status.update(state=s, info=info)
        print(f"[State] {s} {info}")

    set_state("SCAN")
    try:
        while True:
            frame = cam.capture_array()
            t_cap = time.monotonic() - CAPTURE_LAG_S
            t0 = time.perf_counter()
            dets = detector(frame)
            add_colors(frame, dets)
            times.append((time.perf_counter() - t0) * 1000)
            pan, tilt = link.pose_at(t_cap)
            now = time.monotonic()

            if rescan.is_set():
                rescan.clear()
                scanner.reset()
                row = 0
                link.scan(SCAN_TILTS[0])
                set_state("SCAN", f"row 1/{len(SCAN_TILTS)}")

            elif state == "SCAN":
                if now - t_state < ROW_SETTLE_S:   # tilt still moving to the row
                    pass
                else:
                    travel = scanner.update(pan, dets, calculate_angles, DEG_PER_PX, tilt)
                    status["info"] = (f"row {row + 1}/{len(SCAN_TILTS)} {travel:.0f}/"
                                      f"{SCAN_TURN_DEG:.0f}deg cups:{len(scanner.cups())}")
                if now - t_state >= ROW_SETTLE_S and scanner.travel >= SCAN_TURN_DEG \
                        and row + 1 < len(SCAN_TILTS):
                    row += 1
                    scanner.new_row()
                    link.scan(SCAN_TILTS[row])
                    set_state("SCAN", f"row {row + 1}/{len(SCAN_TILTS)}")
                elif now - t_state >= ROW_SETTLE_S and scanner.travel >= SCAN_TURN_DEG:
                    link.halt()
                    target, why = scanner.pick()
                    for c in scanner.cups():
                        print(f"  cup az {c.az:6.1f} el {c.el:+5.1f} hits {c.hits:3d} "
                              f"feat {np.round(c.feature, 2)}{'  <- TARGET' if c is target else ''}")
                    if target is None:
                        set_state("IDLE", why)
                    else:
                        link.goto(target.az, target.el)
                        set_state("GOTO", f"az {target.az:.1f} ({why})")

            elif state == "GOTO":
                if link.arrived.is_set() or (not link.has_feedback and now - t_state > 1.5) \
                        or now - t_state > GOTO_TIMEOUT_S:
                    set_state("AIM")
                    t_last_adj = now

            elif state == "AIM":
                if now - t_last_adj >= AIM_SETTLE_S:
                    err = fine_aim(dets, target.feature, calculate_angles)
                    if err is None:
                        status["info"] = "target not in view"
                    else:
                        ex, ey = err
                        status["info"] = f"err {ex:+.2f},{ey:+.2f}"
                        if abs(ex) < AIM_TOL_DEG and abs(ey) < AIM_TOL_DEG:
                            link.fire()
                            set_state("FIRED", f"az {(pan + ex) % 360:.1f} el {tilt + ey:.1f}")
                        else:
                            link.adjust(ex * AIM_GAIN, ey * AIM_GAIN)
                            t_last_adj = now
                if state == "AIM" and now - t_state > AIM_TIMEOUT_S:
                    set_state("IDLE", "aim timeout")

            with frame_lock:
                latest_vis = draw(frame, dets, pan, tilt)

            if now - t_report >= REPORT_INTERVAL and times:
                print(f"[{len(times) / (now - t_report):.1f} FPS] INFER+POST "
                      f"{statistics.fmean(times):.1f}ms (p95 {np.percentile(times, 95):.1f}) "
                      f"| {state} pan {pan:.1f} tilt {tilt:.1f} | cups {len(dets)}")
                times, t_report = [], now
    except Exception as e:
        print(f"[Tracker Error] {type(e).__name__}: {e}")
    finally:
        cam.stop()
        cam.close()
        link.close()

def fixed_worker(cam):
    """Camera does not move: odd cup among the cups in view, every frame."""
    global latest_vis
    selector = OddCupSelector()
    status.update(state="FIXED", info="")
    times, t_report = [], time.monotonic()
    try:
        while True:
            frame = cam.capture_array()
            t0 = time.perf_counter()
            dets = detector(frame)
            target, _ = selector.select(frame, dets)   # also fills d["color"]
            times.append((time.perf_counter() - t0) * 1000)
            if target is None:
                link._send("N")
                status["info"] = f"cups {len(dets)}: no target"
            else:
                ax, ay = calculate_angles(*target["center"])
                link._send(f"T,{ax:.2f},{ay:.2f}")
                status["info"] = f"cups {len(dets)} target X:{ax:+.1f} Y:{ay:+.1f}"
            vis = draw(frame, dets, 0.0, 0.0)
            if target is not None:
                x1, y1, x2, y2 = target["xyxy"]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            with frame_lock:
                latest_vis = vis
            now = time.monotonic()
            if now - t_report >= REPORT_INTERVAL and times:
                print(f"[{len(times) / (now - t_report):.1f} FPS] INFER+POST "
                      f"{statistics.fmean(times):.1f}ms (p95 {np.percentile(times, 95):.1f}) "
                      f"| {status['info']}")
                times, t_report = [], now
    except Exception as e:
        print(f"[Tracker Error] {type(e).__name__}: {e}")
    finally:
        cam.stop()
        cam.close()
        link.close()


# ============================================================
# 4. Flask (JPEG encoding happens here, off the tracking loop)
# ============================================================


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/scan")
def scan_again():
    rescan.set()
    return "rescan requested <a href='/'>back</a>"


@app.route("/video_feed")
def video_feed():
    def gen():
        last = None
        while True:
            with frame_lock:
                vis = latest_vis
            if vis is None or vis is last:
                time.sleep(0.02)
                continue
            last = vis
            ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    threading.Thread(target=tracker_worker, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)
