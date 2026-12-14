"""Measure inference latency on the Pi (no camera needed).

    python tools/bench_pi.py --model yolo11n_cup_ncnn_model --sizes 256x192 224x160 --int8
"""
import argparse, statistics, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from turics.detector import FastDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n_cup_ncnn_model")
    ap.add_argument("--sizes", nargs="+", default=["256x192", "224x160", "320x256"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--int8", action="store_true", help="also test model_int8.*")
    ap.add_argument("-n", type=int, default=200)
    a = ap.parse_args()
    frame = (np.random.rand(240, 320, 3) * 255).astype(np.uint8)
    for q in ([False, True] if a.int8 else [False]):
        for s in a.sizes:
            w, h = map(int, s.split("x"))
            d = FastDetector(a.model, w, h, threads=a.threads, int8=q)
            for _ in range(20):
                d.infer(frame)
            t = []
            for _ in range(a.n):
                t0 = time.perf_counter(); d.infer(frame); t.append((time.perf_counter() - t0) * 1e3)
            print(f"{'INT8' if q else 'FP32'} {s:8s} median {statistics.median(t):6.2f} ms  "
                  f"p95 {np.percentile(t, 95):6.2f} ms")


if __name__ == "__main__":
    main()
