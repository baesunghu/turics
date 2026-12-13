from pathlib import Path
import cv2
import numpy as np

IMAGE_DIR = Path("calibration/images")
OUTPUT_DIR = Path("calibration/npy")

SIZE = 320
PAD_COLOR = (114, 114, 114)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
images = sorted(
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in extensions
)

if not images:
    raise SystemExit("Calibration 이미지가 없습니다.")

list_path = Path("calibration/calib.list")
saved = []

for i, path in enumerate(images):
    image = cv2.imread(str(path))

    if image is None:
        print(f"[SKIP] {path}")
        continue

    h, w = image.shape[:2]
    scale = min(SIZE / w, SIZE / h)

    nw = int(round(w * scale))
    nh = int(round(h * scale))

    resized = cv2.resize(
        image,
        (nw, nh),
        interpolation=cv2.INTER_LINEAR
    )

    px = (SIZE - nw) // 2
    py = (SIZE - nh) // 2

    canvas = np.full(
        (SIZE, SIZE, 3),
        PAD_COLOR,
        dtype=np.uint8
    )

    canvas[py:py + nh, px:px + nw] = resized

    # OpenCV BGR -> RGB
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    # HWC -> CHW, uint8 -> float32 [0, 1]
    tensor = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0

    output_path = OUTPUT_DIR / f"{i:05d}.npy"
    np.save(output_path, tensor)
    saved.append(str(output_path.resolve()))

list_path.write_text(
    "\n".join(saved) + "\n",
    encoding="utf-8"
)

print(f"Images: {len(images)}")
print(f"Saved: {len(saved)}")
print(f"Shape: {tensor.shape}")
print(f"Dtype: {tensor.dtype}")
print(f"Range: {tensor.min():.4f} ~ {tensor.max():.4f}")
print(f"List: {list_path}")
