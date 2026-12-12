
import math
import time
import statistics

from picamera2 import Picamera2
from ultralytics import YOLO

# ==================================================
# 1. Configuration
# ==================================================

IMG_W, IMG_H = 320, 240
INFER_SIZE = 256

CENTER_X = IMG_W / 2.0
CENTER_Y = IMG_H / 2.0

HFOV_DEG, VFOV_DEG = 62.2, 48.8

FX = CENTER_X / math.tan(math.radians(HFOV_DEG / 2))
FY = CENTER_Y / math.tan(math.radians(VFOV_DEG / 2))

CONF = 0.55
MAX_DET = 10

REPORT_INTERVAL = 1.0

# ==================================================
# 2. Model
# ==================================================

model = YOLO("yolo11n_ncnn_model", task="detect")
CLASS_NAMES = model.names


# ==================================================
# 3. Statistics
# ==================================================

def percentile(values, p):
    if not values:
        return 0.0

    values = sorted(values)
    index = (len(values) - 1) * p

    lower = int(index)
    upper = min(lower + 1, len(values) - 1)

    fraction = index - lower

    return (
        values[lower] * (1 - fraction)
        + values[upper] * fraction
    )


def report_stats(stats, elapsed):

    if not stats["total"]:
        return

    def avg(key):
        return statistics.fmean(stats[key])

    print("\n" + "=" * 65)
    print(f" Performance Report | {elapsed:.1f}s")
    print("=" * 65)

    print(f"Samples       : {len(stats['total'])}")
    print(f"FPS           : {len(stats['total']) / elapsed:.2f}")

    print("-" * 65)

    print(
        f"CAP           : "
        f"{avg('cap'):7.2f} ms "
        f"(P95: {percentile(stats['cap'], 0.95):.2f})"
    )

    print(
        f"INF           : "
        f"{avg('infer'):7.2f} ms "
        f"(P95: {percentile(stats['infer'], 0.95):.2f})"
    )

    print(
        f"POST          : "
        f"{avg('post'):7.2f} ms "
        f"(P95: {percentile(stats['post'], 0.95):.2f})"
    )

    print("-" * 65)

    print(
        f"TOTAL         : "
        f"{avg('total'):7.2f} ms "
        f"(P95: {percentile(stats['total'], 0.95):.2f})"
    )

    print("=" * 65)


# ==================================================
# 4. Tracker
# ==================================================

def run_tracker():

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

    time.sleep(1.0)

    print(f"[Tracker] {IMG_W}x{IMG_H} | YOLO imgsz={INFER_SIZE}")

    # Warm-up
    warmup_frame = camera.capture_array()

    model.predict(
        source=warmup_frame,
        imgsz=INFER_SIZE,
        conf=CONF,
        max_det=MAX_DET,
        verbose=False
    )

    print("[Tracker] Warm-up Complete")

    stats = {
        "cap": [],
        "infer": [],
        "post": [],
        "total": []
    }

    report_start = time.perf_counter()
    report_time = time.monotonic()

    last_detection = None

    try:

        while True:

            total_start = time.perf_counter()

            # --------------------------------------
            # A. Capture
            # --------------------------------------

            capture_start = time.perf_counter()

            frame = camera.capture_array()

            capture_ms = (
                time.perf_counter() - capture_start
            ) * 1000

            # --------------------------------------
            # B. Inference
            # --------------------------------------

            infer_start = time.perf_counter()

            results = model.predict(
                source=frame,
                imgsz=INFER_SIZE,
                conf=CONF,
                max_det=MAX_DET,
                verbose=False
            )

            infer_ms = (
                time.perf_counter() - infer_start
            ) * 1000

            # --------------------------------------
            # C. Post-processing
            # --------------------------------------

            post_start = time.perf_counter()

            boxes = results[0].boxes

            detection = None

            if len(boxes) > 0:

                best_idx = int(boxes.conf.argmax().item())

                cx, cy, _, _ = boxes.xywh[best_idx].tolist()

                cls_id = int(boxes.cls[best_idx].item())
                conf_val = float(boxes.conf[best_idx].item())

                angle_x = math.degrees(
                    math.atan((cx - CENTER_X) / FX)
                )

                angle_y = math.degrees(
                    math.atan((CENTER_Y - cy) / FY)
                )

                detection = (
                    CLASS_NAMES[cls_id],
                    conf_val,
                    angle_x,
                    angle_y
                )

            post_ms = (
                time.perf_counter() - post_start
            ) * 1000

            # --------------------------------------
            # D. Total
            # --------------------------------------

            total_ms = (
                time.perf_counter() - total_start
            ) * 1000

            # --------------------------------------
            # E. Collect Statistics
            # --------------------------------------

            stats["cap"].append(capture_ms)
            stats["infer"].append(infer_ms)
            stats["post"].append(post_ms)
            stats["total"].append(total_ms)

            # --------------------------------------
            # F. Live Detection Output
            # --------------------------------------

            last_detection = detection

            now = time.monotonic()

            if now - report_time >= REPORT_INTERVAL:

                elapsed = time.perf_counter() - report_start

                report_stats(stats, elapsed)

                if last_detection is not None:

                    name, conf, ax, ay = last_detection

                    print(
                        f"Latest Detection: {name} "
                        f"({conf:.2f}) | "
                        f"X:{ax:+.2f} Y:{ay:+.2f}"
                    )

                else:
                    print("Latest Detection: None")

                # Reset
                stats = {
                    "cap": [],
                    "infer": [],
                    "post": [],
                    "total": []
                }

                report_start = time.perf_counter()
                report_time = now

    except KeyboardInterrupt:
        print("\n[Tracker] Stopping...")

    finally:
        camera.stop()
        camera.close()


if __name__ == "__main__":
    run_tracker()
