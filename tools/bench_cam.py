"""Camera + inference benchmark on the Pi (no cup / Arduino needed).

Runs the real Picamera2 pipeline with the same settings as communicate.py and
measures, for each capture mode (sequential / threaded):
  - FPS        : processed frames per second
  - infer      : detector time per frame (preprocess + NCNN + decode)
  - latency    : sensor exposure -> detection result ready (SensorTimestamp based)

    python3 tools/bench_cam.py                      # both modes, 10 s each
    python3 tools/bench_cam.py --threads 3 4 --seconds 15
    python3 tools/bench_cam.py --modes sequential --size 224x160

Stop communicate.py first (the camera can only be opened once).
"""
import argparse, statistics, sys, threading, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from turics.detector import FastDetector  # noqa: E402
from picamera2 import Picamera2  # noqa: E402

IMG_W, IMG_H = 320, 240


def clock_ns():
    # libcamera SensorTimestamp uses CLOCK_BOOTTIME
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def grab(cam):
    req = cam.capture_request()
    try:
        frame = req.make_array("main")
        ts = req.get_metadata().get("SensorTimestamp")
    finally:
        req.release()
    return frame, (ts if ts else clock_ns())


class Grabber(threading.Thread):
    """Latest-frame capture thread (same idea as communicate.py threaded mode)."""

    def __init__(self, cam):
        super().__init__(daemon=True)
        self.cam, self.cond = cam, threading.Condition()
        self.item, self.id, self.running, self.dropped = None, 0, True, 0
        self.start()

    def run(self):
        while self.running:
            item = grab(self.cam)
            with self.cond:
                self.item, self.id = item, self.id + 1
                self.cond.notify_all()

    def get(self, last_id):
        with self.cond:
            while self.id == last_id:
                self.cond.wait()
            self.dropped += self.id - last_id - 1
            return self.item, self.id


def pct(v, p):
    return float(np.percentile(v, p)) if v else float("nan")


def run(cam, det, mode, seconds):
    g = Grabber(cam) if mode == "threaded" else None
    fid, n, infer, lat = 0, 0, [], []
    t_end = time.monotonic() + 1.0  # 1 s warm-up, not recorded
    warm = True
    t0 = time.monotonic()
    while True:
        if g:
            (frame, ts), fid = g.get(fid)
        else:
            frame, ts = grab(cam)
        ti = time.perf_counter()
        det(frame)
        done = clock_ns()
        now = time.monotonic()
        if warm:
            if now >= t_end:
                warm, t0, t_end = False, now, now + seconds
            continue
        infer.append((time.perf_counter() - ti) * 1e3)
        lat.append((done - ts) / 1e6)
        n += 1
        if now >= t_end:
            break
    if g:
        g.running = False
        g.join(timeout=1)
    fps = n / (time.monotonic() - t0)
    return fps, infer, lat, (g.dropped if g else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n_cup_ncnn_model")
    ap.add_argument("--size", default="256x192", help="model input WxH")
    ap.add_argument("--threads", type=int, nargs="+", default=[3])
    ap.add_argument("--modes", nargs="+", default=["sequential", "threaded"],
                    choices=["sequential", "threaded"])
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--fps", type=int, default=40, help="camera FrameRate")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))

    cam = Picamera2()
    cam.configure(cam.create_video_configuration(
        main={"size": (IMG_W, IMG_H), "format": "RGB888"},
        sensor={"output_size": (1640, 1232), "bit_depth": 10},  # full FOV, same as communicate.py
        buffer_count=2, queue=False, controls={"FrameRate": a.fps}))
    cam.start()
    time.sleep(1)
    print(f"camera {IMG_W}x{IMG_H} @ {a.fps}fps, model {a.model} {w}x{h}, {a.seconds:.0f}s per run")
    try:
        for t in a.threads:
            det = FastDetector(a.model, w, h, threads=t)
            for _ in range(5):
                det(grab(cam)[0])
            for m in a.modes:
                fps, inf, lat, drop = run(cam, det, m, a.seconds)
                print(f"threads={t} {m:10s} FPS {fps:5.1f} | infer med {statistics.median(inf):6.1f} ms "
                      f"p95 {pct(inf, 95):6.1f} | latency med {statistics.median(lat):6.1f} ms "
                      f"p95 {pct(lat, 95):6.1f}" + (f" | skipped frames {drop}" if m == "threaded" else ""),
                      flush=True)
    finally:
        cam.stop()


if __name__ == "__main__":
    main()
