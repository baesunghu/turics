
import math
import time
import threading

import statistics
from pathlib import Path

import cv2
import ncnn
import numpy as np
import serial

import yaml

from flask import Flask, Response, render_template_string
from picamera2 import Picamera2


# ============================================================
# 1. Configuration
# ============================================================

IMG_W = 320
IMG_H = 240

INFER_SIZE = 320

CONF = 0.55
IOU_THRESHOLD = 0.45
MAX_DET = 10

NCNN_THREADS = 4

MODEL_DIR = Path("yolo11n_ncnn_model")

INPUT_NAME = "in0"
OUTPUT_NAME = "out0"

EXPECTED_OUTPUT = (84, 2100)

SERIAL_PORT = "/dev/ttyACM0"
SERIAL_BAUD = 115200

JPEG_QUALITY = 80

REPORT_INTERVAL = 1.0

HFOV_DEG = 62.2
VFOV_DEG = 48.8

CENTER_X = IMG_W / 2
CENTER_Y = IMG_H / 2

FX = CENTER_X / math.tan(math.radians(HFOV_DEG / 2))
FY = CENTER_Y / math.tan(math.radians(VFOV_DEG / 2))


# ============================================================
# 2. Model Loading
# ============================================================

print("[NCNN] Loading model...")

with open(MODEL_DIR / "metadata.yaml", "r") as f:
    metadata = yaml.safe_load(f)

CLASS_NAMES = metadata["names"]

if isinstance(CLASS_NAMES, dict):
    CLASS_NAMES = [
        CLASS_NAMES[i]
        for i in range(len(CLASS_NAMES))
    ]

NUM_CLASSES = len(CLASS_NAMES)

if NUM_CLASSES != 80:
    raise RuntimeError(
        f"Expected 80 classes, got {NUM_CLASSES}"
    )

if metadata["imgsz"] != [INFER_SIZE, INFER_SIZE]:
    raise RuntimeError(
        f"Unexpected model size: {metadata['imgsz']}"
    )

net = ncnn.Net()

net.opt.num_threads = NCNN_THREADS
net.opt.use_vulkan_compute = False

ret = net.load_param(
    str(MODEL_DIR / "model.ncnn.param")
)

if ret != 0:
    raise RuntimeError(
        f"load_param failed: {ret}"
    )

ret = net.load_model(
    str(MODEL_DIR / "model.ncnn.bin")
)

if ret != 0:
    raise RuntimeError(
        f"load_model failed: {ret}"
    )

print("[NCNN] Model loaded")
print(f"[NCNN] Input: {INFER_SIZE}x{INFER_SIZE}")
print(f"[NCNN] Classes: {NUM_CLASSES}")
print(f"[NCNN] Threads: {NCNN_THREADS}")


# ============================================================
# 3. Serial Connection
# ============================================================

try:
    ser = serial.Serial(
        SERIAL_PORT,
        SERIAL_BAUD,
        timeout=0.1,
        write_timeout=0.1
    )

    time.sleep(2)

    print("[Serial] Connected")

except Exception as e:
    ser = None
    print(f"[Serial] Disabled: {e}")


# ============================================================
# 4. Camera Geometry
# ============================================================

app = Flask(__name__)

frame_lock = threading.Lock()

latest_jpeg = None

HTML_PAGE = """
<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">

<title>YOLO11n NCNN Tracker</title>

<style>
body {
    background: #111;
    color: #eee;
    font-family: sans-serif;
    text-align: center;
    margin: 30px auto;
}

img {
    width: 640px;
    max-width: 95%;
    border: 2px solid #444;
    border-radius: 8px;
}
</style>
</head>

<body>
<h2>YOLO11n NCNN Tracker</h2>
<img src="/video_feed">
</body>
</html>
"""


# ============================================================
# 5. Statistics
# ============================================================

def percentile(values, p):

    if not values:
        return 0.0

    return float(
        np.percentile(values, p)
    )


def report_stats(stats, elapsed):

    count = len(stats["total"])

    if count == 0:
        return

    print("\n" + "=" * 65)
    print(f" Performance Report | {elapsed:.2f}s")
    print("=" * 65)

    print(f"Samples       : {count}")
    print(f"FPS           : {count / elapsed:.2f}")

    print("-" * 65)

    labels = {
        "cap": "CAP",
        "pre": "PRE",
        "infer": "INF",
        "post": "POST",
        "enc": "ENC",
        "total": "TOTAL"
    }

    for key, label in labels.items():

        values = stats[key]

        avg = statistics.fmean(values)
        p95 = percentile(values, 95)

        print(
            f"{label:14}: "
            f"{avg:8.2f} ms "
            f"(P95: {p95:.2f})"
        )

    print("=" * 65)


def new_stats():

    return {
        "cap": [],
        "pre": [],
        "infer": [],
        "post": [],
        "enc": [],
        "total": []
    }


# ============================================================
# 6. Preprocessing
# ============================================================

def preprocess(frame):

    h, w = frame.shape[:2]

    scale = min(
        INFER_SIZE / w,
        INFER_SIZE / h
    )

    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(
        frame,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    pad_x = (INFER_SIZE - new_w) // 2
    pad_y = (INFER_SIZE - new_h) // 2

    canvas = np.full(
        (INFER_SIZE, INFER_SIZE, 3),
        114,
        dtype=np.uint8
    )

    canvas[
        pad_y:pad_y + new_h,
        pad_x:pad_x + new_w
    ] = resized

    # HWC -> CHW
    chw = canvas.transpose(2, 0, 1)

    chw = np.ascontiguousarray(
        chw,
        dtype=np.float32
    )

    chw *= 1.0 / 255.0

    return chw, scale, pad_x, pad_y


# ============================================================
# 7. NCNN Inference
# ============================================================

def ncnn_inference(input_data):

    ex = net.create_extractor()

    try:

        input_mat = ncnn.Mat(input_data)

        ret = ex.input(
            INPUT_NAME,
            input_mat
        )

        if ret != 0:
            raise RuntimeError(
                f"Input error: {ret}"
            )

        ret, output = ex.extract(
            OUTPUT_NAME
        )

        if ret != 0:
            raise RuntimeError(
                f"Extract error: {ret}"
            )

        # Copy NCNN-owned memory
        predictions = np.array(
            output,
            copy=True
        )

        if predictions.shape != EXPECTED_OUTPUT:
            raise RuntimeError(
                f"Output shape mismatch: "
                f"{predictions.shape}"
            )

        return predictions

    finally:
        del ex


# ============================================================
# 8. Vectorized Postprocessing
# ============================================================

def postprocess(predictions, scale, pad_x, pad_y):

    if predictions.shape == (84, 2100):
        predictions = predictions.T

    if predictions.shape != (2100, 84):
        raise ValueError(
            f"Invalid predictions shape: {predictions.shape}"
        )

    # 1. Confidence calculation

    class_scores = predictions[:, 4:84]

    class_ids = np.argmax(
        class_scores,
        axis=1
    )

    confidences = np.max(
        class_scores,
        axis=1
    )

    # 2. Confidence filtering

    valid = (
        (confidences >= CONF)
        & np.isfinite(confidences)
        & np.all(
            np.isfinite(predictions[:, :4]),
            axis=1
        )
    )

    pred = predictions[valid]

    confidences = confidences[valid]
    class_ids = class_ids[valid]

    if len(pred) == 0:
        return []

    # 3. XYWH -> XYXY

    cx = pred[:, 0]
    cy = pred[:, 1]

    w = pred[:, 2]
    h = pred[:, 3]

    x1 = (cx - w / 2 - pad_x) / scale
    y1 = (cy - h / 2 - pad_y) / scale

    x2 = (cx + w / 2 - pad_x) / scale
    y2 = (cy + h / 2 - pad_y) / scale

    # 4. Clip

    x1 = np.clip(x1, 0, IMG_W - 1)
    y1 = np.clip(y1, 0, IMG_H - 1)

    x2 = np.clip(x2, 0, IMG_W - 1)
    y2 = np.clip(y2, 0, IMG_H - 1)

    valid = (
        (x2 > x1)
        & (y2 > y1)
    )

    x1 = x1[valid]
    y1 = y1[valid]

    x2 = x2[valid]
    y2 = y2[valid]

    confidences = confidences[valid]
    class_ids = class_ids[valid]

    if len(x1) == 0:
        return []

    boxes = np.column_stack((
        x1,
        y1,
        x2 - x1,
        y2 - y1
    ))

    # 5. Class-aware NMS

    keep = []

    for cls_id in np.unique(class_ids):

        indices = np.flatnonzero(
            class_ids == cls_id
        )

        selected = cv2.dnn.NMSBoxes(
            boxes[indices].tolist(),
            confidences[indices].tolist(),
            CONF,
            IOU_THRESHOLD
        )

        if len(selected) > 0:

            selected = np.asarray(
                selected
            ).reshape(-1)

            keep.extend(
                indices[selected].tolist()
            )

    if not keep:
        return []

    # 6. Top-K

    keep = sorted(
        keep,
        key=lambda i: confidences[i],
        reverse=True
    )[:MAX_DET]

    detections = []

    for i in keep:

        x, y, w, h = boxes[i]

        detections.append({
            "xywh": (
                float(x + w / 2),
                float(y + h / 2),
                float(w),
                float(h)
            ),

            "xyxy": (
                int(x),
                int(y),
                int(x + w),
                int(y + h)
            ),

            "conf": float(confidences[i]),
            "cls": int(class_ids[i])
        })

    return detections


# ============================================================
# 9. Angle Calculation
# ============================================================

def calculate_angles(cx, cy):

    angle_x = math.degrees(
        math.atan(
            (cx - CENTER_X) / FX
        )
    )

    angle_y = math.degrees(
        math.atan(
            (CENTER_Y - cy) / FY
        )
    )

    return angle_x, angle_y


# ============================================================
# 10. Visualization
# ============================================================

def draw_detections(frame, detections):

    vis = frame.copy()

    cv2.line(
        vis,
        (int(CENTER_X) - 10, int(CENTER_Y)),
        (int(CENTER_X) + 10, int(CENTER_Y)),
        (255, 255, 255),
        1
    )

    cv2.line(
        vis,
        (int(CENTER_X), int(CENTER_Y) - 10),
        (int(CENTER_X), int(CENTER_Y) + 10),
        (255, 255, 255),
        1
    )

    for det in detections:

        x1, y1, x2, y2 = det["xyxy"]

        cls_id = det["cls"]
        conf = det["conf"]

        cx, cy, _, _ = det["xywh"]

        name = CLASS_NAMES[cls_id]

        cv2.rectangle(
            vis,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.circle(
            vis,
            (int(cx), int(cy)),
            4,
            (0, 0, 255),
            -1
        )

        angle_x, angle_y = calculate_angles(
            cx,
            cy
        )

        label = (
            f"{name} {conf:.2f} "
            f"X:{angle_x:+.1f} "
            f"Y:{angle_y:+.1f}"
        )

        cv2.putText(
            vis,
            label,
            (x1, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 0),
            1
        )

    return vis


# ============================================================
# 11. Tracker Worker
# ============================================================

def tracker_worker():

    global latest_jpeg

    camera = Picamera2()

    config = camera.create_video_configuration(
        main={
            "size": (IMG_W, IMG_H),
            "format": "RGB888"
        },
        buffer_count=2,
        queue=True,
        controls={
            "FrameRate": 30
        }
    )

    camera.configure(config)
    camera.start()

    time.sleep(1)

    print(
        f"[Tracker] Camera: {IMG_W}x{IMG_H}"
    )

    print(
        f"[Tracker] NCNN: {INFER_SIZE}x{INFER_SIZE}"
    )

    try:

        # Warm-up
        warmup_frame = camera.capture_array()

        warmup_input, _, _, _ = preprocess(
            warmup_frame
        )

        warmup_output = ncnn_inference(
            warmup_input
        )

        print(
            "[Tracker] Warm-up:",
            warmup_output.shape
        )

        stats = new_stats()

        report_start = time.perf_counter()
        report_time = time.monotonic()

        while True:

            total_start = time.perf_counter()

            # A. Capture

            t0 = time.perf_counter()

            frame = camera.capture_array()

            cap_ms = (
                time.perf_counter() - t0
            ) * 1000

            # B. Preprocess

            t0 = time.perf_counter()

            input_data, scale, pad_x, pad_y = preprocess(
                frame
            )

            pre_ms = (
                time.perf_counter() - t0
            ) * 1000

            # C. Inference

            t0 = time.perf_counter()

            predictions = ncnn_inference(
                input_data
            )

            infer_ms = (
                time.perf_counter() - t0
            ) * 1000

            # D. Postprocess

            t0 = time.perf_counter()

            detections = postprocess(
                predictions,
                scale,
                pad_x,
                pad_y
            )

            vis = draw_detections(
                frame,
                detections
            )

            post_ms = (
                time.perf_counter() - t0
            ) * 1000

            # E. Serial

            if detections and ser is not None:

                best = detections[0]

                cx, cy, _, _ = best["xywh"]

                angle_x, angle_y = calculate_angles(
                    cx,
                    cy
                )

                try:

                    ser.write(
                        f"{angle_x:.2f},{angle_y:.2f}\n".encode()
                    )

                except serial.SerialException as e:

                    print(f"[Serial Error] {e}")

            # F. JPEG

            t0 = time.perf_counter()

            ok, buffer = cv2.imencode(
                ".jpg",
                vis,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    JPEG_QUALITY
                ]
            )

            if ok:

                with frame_lock:
                    latest_jpeg = buffer.tobytes()

            enc_ms = (
                time.perf_counter() - t0
            ) * 1000

            # G. Total

            total_ms = (
                time.perf_counter() - total_start
            ) * 1000

            # H. Statistics

            stats["cap"].append(cap_ms)
            stats["pre"].append(pre_ms)
            stats["infer"].append(infer_ms)
            stats["post"].append(post_ms)
            stats["enc"].append(enc_ms)
            stats["total"].append(total_ms)

            # I. Report

            now = time.monotonic()

            if now - report_time >= REPORT_INTERVAL:

                elapsed = (
                    time.perf_counter() - report_start
                )

                report_stats(
                    stats,
                    elapsed
                )

                if detections:

                    best = detections[0]

                    print(
                        f"Latest Detection: "
                        f"{CLASS_NAMES[best['cls']]} "
                        f"({best['conf']:.2f})"
                    )

                else:

                    print(
                        "Latest Detection: None"
                    )

                stats = new_stats()

                report_start = time.perf_counter()
                report_time = now

    except Exception as e:

        print(
            f"[Tracker Error] {type(e).__name__}: {e}"
        )

    finally:

        camera.stop()
        camera.close()

        if ser is not None and ser.is_open:
            ser.close()

        print("[Tracker] Shutdown complete")


# ============================================================
# 12. Flask
# ============================================================

@app.route("/")
def index():

    return render_template_string(
        HTML_PAGE
    )


@app.route("/video_feed")
def video_feed():

    def generate():

        while True:

            with frame_lock:
                data = latest_jpeg

            if data is None:
                time.sleep(0.02)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + data
                + b"\r\n"
            )

    return Response(
        generate(),
        mimetype=(
            "multipart/x-mixed-replace; boundary=frame"
        )
    )


# ============================================================
# 13. Main
# ============================================================

if __name__ == "__main__":

    worker = threading.Thread(
        target=tracker_worker,
        daemon=True
    )

    worker.start()

    try:

        app.run(
            host="0.0.0.0",
            port=5000,
            threaded=True,
            use_reloader=False
        )

    except KeyboardInterrupt:

        print("[Main] Interrupted")
