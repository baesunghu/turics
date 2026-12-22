"""Take test photos with the Pi camera, same lens crop and exposure as communicate.py.

Put the cup(s) at a measured distance, then:

    python3 tools/capture_set.py --dist 3                 # 30 photos, 1.5 s apart
    python3 tools/capture_set.py --dist 3 --cups 2 --n 20
    python3 tools/capture_set.py --neg --n 50             # NO cup in view (false alarms)

Between photos move the cup, turn it, change the background or light a little:
30 different photos say much more than 30 copies of one photo.

Saved to  pi_real/d3m/images/*.png  (640x480) and pi_real/d3m/meta.json; run it again to add more.
Stop communicate.py first (the camera can only be opened once).
"""
import argparse, ast, json, time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def settings():
    """Camera settings read from communicate.py (as text: importing it starts the robot)."""
    want, out = ("SENSOR_SIZE", "CAMERA_FPS", "EXPOSURE_US"), {}
    for node in ast.parse((ROOT / "communicate.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in want:
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return [out[k] for k in want]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", type=float, help="camera-to-cup distance in metres")
    ap.add_argument("--neg", action="store_true", help="no cup in view")
    ap.add_argument("--cups", type=int, default=1, help="how many cups are in view")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--every", type=float, default=1.5, help="seconds between photos")
    ap.add_argument("--delay", type=float, default=5, help="seconds before the first photo")
    ap.add_argument("--out", default="pi_real")
    a = ap.parse_args()
    if a.neg == (a.dist is not None):
        ap.error("give either --dist METRES or --neg")
    if a.dist is not None and a.dist <= 0 or a.n < 1 or a.cups < 1:
        ap.error("--dist, --n and --cups must be positive")

    name = "neg" if a.neg else f"d{a.dist:g}m"
    d = Path(a.out) / name
    (d / "images").mkdir(parents=True, exist_ok=True)
    mf = d / "meta.json"
    meta = json.loads(mf.read_text()) if mf.exists() else {"cups": {}}
    meta["distance_m"] = None if a.neg else a.dist

    sensor, fps, exposure = settings()
    print(f"sensor {sensor}, exposure {exposure} us (from communicate.py)")
    from picamera2 import Picamera2
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(
        main={"size": (640, 480), "format": "RGB888"},      # BGR byte order, as cv2 expects
        sensor={"output_size": sensor, "bit_depth": 10},
        controls={"FrameRate": fps, "ExposureTime": exposure}))
    cam.start()
    try:
        print(f"{name}: first photo in {a.delay:g} s")
        time.sleep(max(a.delay, 1))
        run = time.strftime("%m%d_%H%M%S")
        for i in range(a.n):
            im = cam.capture_array()
            f = f"{name}_{run}_{i:03d}"
            if not cv2.imwrite(str(d / "images" / f"{f}.png"), im):
                raise SystemExit("could not save the photo (disk full?)")
            meta["cups"][f] = 0 if a.neg else a.cups
            mf.write_text(json.dumps(meta, indent=1))
            print(f"  {i + 1}/{a.n}  brightness {im.mean():5.1f}"
                  + ("  <- very dark" if im.mean() < 30 else ""), flush=True)
            if i + 1 < a.n:
                time.sleep(a.every)
    except KeyboardInterrupt:
        print("stopped, photos so far are kept")
    finally:
        cam.stop()
    print(f"{len(list((d / 'images').glob('*.png')))} photos in {d}")


if __name__ == "__main__":
    main()
