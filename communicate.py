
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

USE_INT8 = True

CAMERA_FPS = 60

STREAM_FPS = 15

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
net.opt.use_int8_inference = USE_INT8

if USE_INT8:
    PARAM_FILE = MODEL_DIR / "model_int8.ncnn.param"
    BIN_FILE = MODEL_DIR / "model_int8.ncnn.bin"
    PRECISION = "INT8"
else:
    PARAM_FILE = MODEL_DIR / "model.ncnn.param"
    BIN_FILE = MODEL_DIR / "model.ncnn.bin"
    PRECISION = "FP32"

ret = net.load_param(
    str(PARAM_FILE)
)

if ret != 0:
    raise RuntimeError(
        f"load_param failed: {ret}"
    )

ret = net.load_model(
    str(BIN_FILE)
)

if ret != 0:
    raise RuntimeError(
        f"load_model failed: {ret}"
    )

print(f"[NCNN] Model loaded ({PRECISION}: {PARAM_FILE.name})")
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

# 스레드 사이에서 주고받는 최신 데이터

# 캡처 스레드 -> 추적 루프 : 가장 최신 카메라 사진 1장
camera_cond = threading.Condition()
latest_frame = None
latest_frame_id = 0
latest_frame_time = 0.0

# 적 루프 -> 시각화 스레드 : 최신 인식 결과
result_cond = threading.Condition()
latest_result = None
latest_result_id = 0

# 시각화 스레드 -> 웹 스트림 : 최신 JPEG
jpeg_cond = threading.Condition()
latest_jpeg = None
latest_jpeg_id = 0

# 웹 화면을 보고 있는 사람 수 (0명이면 그리기/JPEG 생략)
viewer_lock = threading.Lock()
viewer_count = 0

stop_event = threading.Event()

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
        "cap": "WAIT",    # 새 사진을 기다린 시간 (0에 가까워야 정상)
        "pre": "PRE",
        "infer": "INF",
        "post": "POST",
        "send": "SEND",   # 아두이노 시리얼 전송
        "total": "LOOP",  # 루프 한 바퀴 시간 (1000/LOOP = FPS)
        "age": "AGE"      # 사진 도착 -> 각도 전송까지 = 실제 지연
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
        "send": [],
        "total": [],
        "age": []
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

    # Picamera2 "RGB888" 은 메모리상 B,G,R 순서 -> YOLO 입력용 RGB 로 변환
    # (INT8 보정 데이터도 RGB 로 만들었으므로 순서를 맞춰야 함)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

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
# 11. Capture Thread
# ============================================================
# 카메라에서 사진을 계속 받아 가장 최신 1장만 보관
# 추적 루프는 사진이 찍힐 때까지 기다리지 않고 바로 최신 사진을 가져간다.

def capture_worker(camera):

    global latest_frame, latest_frame_id, latest_frame_time

    while not stop_event.is_set():

        try:
            frame = camera.capture_array()
        except Exception as e:
            print(f"[Capture Error] {type(e).__name__}: {e}")
            stop_event.set()
            break

        arrived = time.perf_counter()

        with camera_cond:
            latest_frame = frame
            latest_frame_id += 1
            latest_frame_time = arrived
            camera_cond.notify_all()


def wait_new_frame(last_id, timeout=1.0):
    """last_id 보다 새 사진이 생길 때까지 기다린 뒤 (id, frame, 도착시각) 반환"""

    with camera_cond:

        camera_cond.wait_for(
            lambda: latest_frame_id != last_id or stop_event.is_set(),
            timeout=timeout
        )

        if stop_event.is_set() or latest_frame_id == last_id:
            return None

        return latest_frame_id, latest_frame, latest_frame_time


# ============================================================
# 12. Visualization Thread
# ============================================================
# 박스 그리기 + JPEG 변환은 보는용이라 조준 루프에서 빼서 이 스레드에서 따로 처리한다.

def visual_worker():

    global latest_jpeg, latest_jpeg_id

    last_id = 0
    last_encode = 0.0
    min_interval = 1.0 / STREAM_FPS

    while not stop_event.is_set():

        with result_cond:

            result_cond.wait_for(
                lambda: latest_result_id != last_id or stop_event.is_set(),
                timeout=1.0
            )

            if stop_event.is_set() or latest_result_id == last_id:
                continue

            last_id = latest_result_id
            frame, detections = latest_result

        # 웹 화면을 보는 사람이 없으면 그리지 않는다
        with viewer_lock:
            watching = viewer_count > 0

        if not watching:
            continue

        # 화면 갱신 속도 제한 (STREAM_FPS)
        now = time.perf_counter()

        if now - last_encode < min_interval:
            continue

        last_encode = now

        vis = draw_detections(frame, detections)

        ok, buffer = cv2.imencode(
            ".jpg",
            vis,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )

        if not ok:
            continue

        with jpeg_cond:
            latest_jpeg = buffer.tobytes()
            latest_jpeg_id += 1
            jpeg_cond.notify_all()


# ============================================================
# 13. Tracker Worker
# ============================================================

def tracker_worker():

    global latest_result, latest_result_id

    camera = Picamera2()

    config = camera.create_video_configuration(
        main={
            "size": (IMG_W, IMG_H),
            "format": "RGB888"
        },
        buffer_count=3,
        queue=False,  # 미리 쌓아둔 옛날 사진 대신 새로 찍힌 사진을 받는다
        controls={
            "FrameRate": CAMERA_FPS
        }
    )

    camera.configure(config)
    camera.start()

    time.sleep(1)

    try:
        sensor = camera.camera_configuration().get("sensor")
    except Exception:
        sensor = "unknown"

    print(
        f"[Tracker] Camera: {IMG_W}x{IMG_H} @ {CAMERA_FPS}fps "
        f"(sensor: {sensor})"
    )

    print(
        f"[Tracker] NCNN: {INFER_SIZE}x{INFER_SIZE} ({PRECISION})"
    )

    capture_thread = threading.Thread(
        target=capture_worker,
        args=(camera,),
        daemon=True
    )

    capture_thread.start()

    try:

        # Warm-up
        got = wait_new_frame(0, timeout=3.0)

        if got is None:
            raise RuntimeError("No camera frame")

        last_id, warmup_frame, _ = got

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
        skipped = 0

        report_start = time.perf_counter()
        report_time = time.monotonic()

        while not stop_event.is_set():

            total_start = time.perf_counter()

            # 최신 사진 가져오기 (기다린 시간만 측정)
            t0 = time.perf_counter()

            got = wait_new_frame(last_id)

            if got is None:
                continue

            frame_id, frame, frame_time = got

            skipped += frame_id - last_id - 1
            last_id = frame_id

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

            # D. Postprocess (그리기는 시각화 스레드로 이동)
            t0 = time.perf_counter()

            detections = postprocess(
                predictions,
                scale,
                pad_x,
                pad_y
            )

            post_ms = (
                time.perf_counter() - t0
            ) * 1000

            # 후처리 직후 가장 먼저 전송
            t0 = time.perf_counter()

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

            sent_time = time.perf_counter()

            send_ms = (sent_time - t0) * 1000

            # 시각화 스레드에 결과 넘기기
            with result_cond:
                latest_result = (frame, detections)
                latest_result_id += 1
                result_cond.notify_all()

            # G. Total / Age
            total_ms = (sent_time - total_start) * 1000
            age_ms = (sent_time - frame_time) * 1000

            # H. Statistics
            stats["cap"].append(cap_ms)
            stats["pre"].append(pre_ms)
            stats["infer"].append(infer_ms)
            stats["post"].append(post_ms)
            stats["send"].append(send_ms)
            stats["total"].append(total_ms)
            stats["age"].append(age_ms)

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

                print(f"Skipped frames: {skipped}")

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
                skipped = 0

                report_start = time.perf_counter()
                report_time = now

    except Exception as e:
        print(
            f"[Tracker Error] {type(e).__name__}: {e}"
        )

    finally:

        stop_event.set()
        capture_thread.join(timeout=1.0)

        camera.stop()
        camera.close()

        if ser is not None and ser.is_open:
            ser.close()

        print("[Tracker] Shutdown complete")


# ============================================================
# 14. Flask
# ============================================================

@app.route("/")
def index():
    return render_template_string(
        HTML_PAGE
    )


@app.route("/video_feed")
def video_feed():

    def generate():

        global viewer_count

        with viewer_lock:
            viewer_count += 1

        last_id = 0

        try:

            while not stop_event.is_set():

                # 새 JPEG 가 생길 때까지 기다렸다가 그때만 보낸다
                with jpeg_cond:

                    jpeg_cond.wait_for(
                        lambda: latest_jpeg_id != last_id or stop_event.is_set(),
                        timeout=1.0
                    )

                    if latest_jpeg_id == last_id:
                        continue

                    last_id = latest_jpeg_id
                    data = latest_jpeg

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + data
                    + b"\r\n"
                )

        finally:

            with viewer_lock:
                viewer_count -= 1

    return Response(
        generate(),
        mimetype=(
            "multipart/x-mixed-replace; boundary=frame"
        )
    )


# ============================================================
# 15. Main
# ============================================================

if __name__ == "__main__":

    worker = threading.Thread(
        target=tracker_worker,
        daemon=True
    )

    visual = threading.Thread(
        target=visual_worker,
        daemon=True
    )

    worker.start()
    visual.start()

    try:
        app.run(
            host="0.0.0.0",
            port=5000,
            threaded=True,
            use_reloader=False
        )

    except KeyboardInterrupt:
        print("[Main] Interrupted")

    finally:
        stop_event.set()
        worker.join(timeout=3.0)
