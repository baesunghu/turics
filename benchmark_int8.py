import time
import statistics
from pathlib import Path

import numpy as np
import ncnn

ROOT = Path(__file__).parent

MODELS = {
    "FP32": (
        ROOT / "yolo11n_ncnn_model/model.ncnn.param",
        ROOT / "yolo11n_ncnn_model/model.ncnn.bin",
        False,
    ),
    "INT8": (
        ROOT / "yolo11n_ncnn_model/model_int8.ncnn.param",
        ROOT / "yolo11n_ncnn_model/model_int8.ncnn.bin",
        True,
    ),
}

INPUT_DIR = ROOT / "calibration/npy"
THREADS = 4
WARMUP = 5
REPEATS = 3
MAX_IMAGES = 128


def load_model(name, param, binfile, use_int8):
    net = ncnn.Net()
    net.opt.num_threads = THREADS
    net.opt.use_int8_inference = use_int8
    net.opt.use_vulkan_compute = False

    if net.load_param(str(param)) != 0:
        raise RuntimeError(f"{name}: param loading failed")

    if net.load_model(str(binfile)) != 0:
        raise RuntimeError(f"{name}: bin loading failed")

    return net


def infer(net, image):
    ex = net.create_extractor()
    ex.input("in0", ncnn.Mat(image))
    ret, output = ex.extract("out0")

    if ret != 0:
        raise RuntimeError(f"NCNN inference failed: {ret}")

    return np.asarray(output).copy()


def percentile(values, p):
    return float(np.percentile(values, p))


def main():
    files = sorted(INPUT_DIR.glob("*.npy"))[:MAX_IMAGES]

    if not files:
        raise RuntimeError("No calibration NPY files found")

    print(f"Images : {len(files)}")
    print(f"Threads: {THREADS}")
    print(f"Warmup : {WARMUP}")
    print(f"Repeats: {REPEATS}")

    images = [
        np.ascontiguousarray(np.load(p), dtype=np.float32)
        for p in files
    ]

    for image in images:
        if image.shape != (3, 320, 320):
            raise ValueError(f"Unexpected input shape: {image.shape}")

    nets = {}

    for name, (param, binfile, use_int8) in MODELS.items():
        if not param.exists() or not binfile.exists():
            raise FileNotFoundError(f"{name} model files missing")

        print(f"\nLoading {name}...")
        nets[name] = load_model(name, param, binfile, use_int8)

    # Warm-up
    print("\nWarm-up...")
    for name, net in nets.items():
        for image in images[:WARMUP]:
            infer(net, image)
        print(f"{name}: ready")

    latencies = {"FP32": [], "INT8": []}
    output_errors = []

    # 동일한 이미지로 두 모델을 번갈아 측정
    print("\nBenchmarking...")

    for idx, image in enumerate(images):
        outputs = {}

        for name in ("FP32", "INT8"):
            net = nets[name]
            times = []

            for _ in range(REPEATS):
                start = time.perf_counter()
                output = infer(net, image)
                elapsed = (time.perf_counter() - start) * 1000

                times.append(elapsed)

            latencies[name].append(statistics.median(times))
            outputs[name] = output

        fp = outputs["FP32"].astype(np.float32)
        q = outputs["INT8"].astype(np.float32)

        if fp.shape != q.shape:
            raise RuntimeError(
                f"Output shape mismatch: FP32={fp.shape}, INT8={q.shape}"
            )

        diff = np.abs(fp - q)
        output_errors.append({
            "mae": float(np.mean(diff)),
            "max": float(np.max(diff)),
            "cosine": float(
                np.dot(fp.ravel(), q.ravel()) /
                (np.linalg.norm(fp.ravel()) *
                 np.linalg.norm(q.ravel()) + 1e-12)
            ),
        })

        if (idx + 1) % 16 == 0:
            print(f"Progress: {idx + 1}/{len(images)}")

    print("\n" + "=" * 62)
    print("NCNN FP32 vs INT8 BENCHMARK")
    print("=" * 62)

    results = {}

    for name in ("FP32", "INT8"):
        values = latencies[name]

        results[name] = {
            "mean": statistics.mean(values),
            "p50": percentile(values, 50),
            "p95": percentile(values, 95),
            "fps": 1000 / statistics.mean(values),
        }

        r = results[name]

        print(f"\n{name}")
        print(f"  Mean latency : {r['mean']:.2f} ms")
        print(f"  P50 latency  : {r['p50']:.2f} ms")
        print(f"  P95 latency  : {r['p95']:.2f} ms")
        print(f"  Throughput   : {r['fps']:.2f} FPS")

    fp_mean = results["FP32"]["mean"]
    int8_mean = results["INT8"]["mean"]

    print("\n" + "-" * 62)
    print("SPEED COMPARISON")
    print(f"INT8 speedup: {fp_mean / int8_mean:.3f}x")
    print(
        f"Latency reduction: "
        f"{(1 - int8_mean / fp_mean) * 100:.2f}%"
    )

    print("\nOUTPUT DIFFERENCE")
    print(f"MAE mean      : {statistics.mean(x['mae'] for x in output_errors):.6f}")
    print(f"Max error     : {max(x['max'] for x in output_errors):.6f}")
    print(f"Cosine mean   : {statistics.mean(x['cosine'] for x in output_errors):.6f}")

    print("\nMODEL SIZE")
    for name, (param, binfile, _) in MODELS.items():
        size = (param.stat().st_size + binfile.stat().st_size) / 1024**2
        print(f"{name}: {size:.2f} MB")

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
