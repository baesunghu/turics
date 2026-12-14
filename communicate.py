"""Odd-colour cup tracker: Picamera2 -> NCNN cup detector -> colour selection
-> relative angle -> serial (Arduino) + MJPEG stream.

Model: single-class cup detector fine-tuned with tools/finetune_cup.py and
exported with tools/export_ncnn_fast.py (raw head, 256x192 input).
"""
import math
import statistics
import threading
import time

import cv2
import numpy as np
import serial
from flask import Flask, Response, render_template_string
from picamera2 import Picamera2

from turics.color_select import OddCupSelector
from turics.detector import FastDetector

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

# Target cup colour. None = "the one that differs from the others"
# (its colour is learned automatically once seen among >=3 cups).
# Example for a red cup: (0, 0.6, 0.6)   (hue deg, sat 0..1, val 0..1)
TARGET_HSV = None

SERIAL_PORT = "/dev/ttyACM0"
SERIAL_BAUD = 115200
JPEG_QUALITY = 80
REPORT_INTERVAL = 1.0

HFOV_DEG = 62.2
VFOV_DEG = 48.8
CENTER_X, CENTER_Y = IMG_W / 2, IMG_H / 2
FX = CENTER_X / math.tan(math.radians(HFOV_DEG / 2))
FY = CENTER_Y / math.tan(math.radians(VFOV_DEG / 2))

# ============================================================
# 2. Model / serial
# ============================================================

detector = FastDetector(MODEL_DIR, IN_W, IN_H, conf=CONF, iou=IOU_THRESHOLD,
                        threads=NCNN_THREADS, max_det=MAX_DET, int8=USE_INT8)
selector = OddCupSelector(TARGET_HSV)
print(f"[NCNN] {MODEL_DIR} {IN_W}x{IN_H} int8={USE_INT8} threads={NCNN_THREADS}")

try:
    ser = serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=0.1, write_timeout=0.1)
    time.sleep(2)
    print("[Serial] Connected")
except Exception as e:
    ser = None
    print(f"[Serial] Disabled: {e}")

app = Flask(__name__)
frame_lock = threading.Lock()
latest_vis = None          # raw frame + overlays; JPEG encoded in the HTTP thread

HTML_PAGE = """<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8">
<title>Turics Cup Tracker</title><style>body{background:#111;color:#eee;
font-family:sans-serif;text-align:center}img{width:640px;max-width:95%}</style>
</head><body><h2>Turics Cup Tracker</h2><img src="/video_feed"></body></html>"""


def calculate_angles(cx, cy):
    return (math.degrees(math.atan((cx - CENTER_X) / FX)),
            math.degrees(math.atan((CENTER_Y - cy) / FY)))


def draw(frame, dets, target):
    vis = frame.copy()
    c = (int(CENTER_X), int(CENTER_Y))
    cv2.drawMarker(vis, c, (255, 255, 255), cv2.MARKER_CROSS, 20, 1)
    for d in dets:
        x1, y1, x2, y2 = d["xyxy"]
        is_t = d is target
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255) if is_t else (0, 160, 0), 2 if is_t else 1)
        hue = d.get("color", (None,))[0]
        cv2.putText(vis, f"{d['conf']:.2f} h:{'-' if hue is None else int(hue)}",
                    (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
    if target is not None:
        cx, cy = target["center"]
        ax, ay = calculate_angles(cx, cy)
        cv2.circle(vis, (int(cx), int(cy)), 4, (0, 0, 255), -1)
        cv2.putText(vis, f"TARGET X:{ax:+.1f} Y:{ay:+.1f}", (6, IMG_H - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    return vis

# ============================================================
# 3. Tracker loop
# ============================================================


def tracker_worker():
    global latest_vis
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(
        main={"size": (IMG_W, IMG_H), "format": "RGB888"},  # BGR byte order
        buffer_count=2, queue=False, controls={"FrameRate": 60}))
    cam.start()
    time.sleep(1)
    for _ in range(3):
        detector(cam.capture_array())  # warm-up

    stats = {k: [] for k in ("cap", "infer", "post", "total")}
    t_report = time.monotonic()
    try:
        while True:
            t0 = time.perf_counter()
            frame = cam.capture_array()
            t1 = time.perf_counter()
            outs, sx, sy = detector.infer(frame)
            t2 = time.perf_counter()
            dets = detector.decode(outs, sx, sy)
            target, _ = selector.select(frame, dets)
            t3 = time.perf_counter()

            if target is not None and ser is not None:
                ax, ay = calculate_angles(*target["center"])
                try:
                    ser.write(f"{ax:.2f},{ay:.2f}\n".encode())
                except serial.SerialException as e:
                    print(f"[Serial Error] {e}")

            vis = draw(frame, dets, target)
            with frame_lock:
                latest_vis = vis

            for k, v in (("cap", t1 - t0), ("infer", t2 - t1), ("post", t3 - t2),
                         ("total", time.perf_counter() - t0)):
                stats[k].append(v * 1000)

            now = time.monotonic()
            if now - t_report >= REPORT_INTERVAL:
                n = len(stats["total"])
                line = " | ".join(f"{k.upper()} {statistics.fmean(v):.1f}ms"
                                  f"(p95 {np.percentile(v, 95):.1f})" for k, v in stats.items())
                tgt = "none" if target is None else \
                    "X:{:+.1f} Y:{:+.1f}".format(*calculate_angles(*target["center"]))
                print(f"[{n / (now - t_report):.1f} FPS] {line} | cups {len(dets)} target {tgt}")
                stats = {k: [] for k in stats}
                t_report = now
    except Exception as e:
        print(f"[Tracker Error] {type(e).__name__}: {e}")
    finally:
        cam.stop()
        cam.close()
        if ser is not None and ser.is_open:
            ser.close()

# ============================================================
# 4. Flask (JPEG encoding happens here, off the tracking loop)
# ============================================================


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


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
