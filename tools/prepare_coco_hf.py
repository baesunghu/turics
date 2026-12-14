"""HuggingFace detection-datasets/coco parquet shards -> Ultralytics YOLO dataset.

Images are downscaled (longest side --max-side) because we train at 256 px:
it makes CPU data loading much cheaper and changes nothing for the model.

    python tools/prepare_coco_hf.py --src hf/ --out datasets/coco_sub --val-count 1000
"""
import argparse
import glob
import io
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
from ultralytics.cfg import get_cfg  # noqa: F401 (ensures ultralytics installed)
from ultralytics.utils import YAML


def convert(files, out, split, limit, max_side):
    img_dir = out / "images" / split
    lbl_dir = out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            for row in pf.read_row_group(rg).to_pylist():
                if limit and n >= limit:
                    return n
                w, h = row["width"], row["height"]
                im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                s = max_side / max(w, h)
                if s < 1:
                    im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
                name = f"{row['image_id']:012d}"
                im.save(img_dir / f"{name}.jpg", quality=92)
                lines = []
                for c, (x1, y1, x2, y2) in zip(row["objects"]["category"], row["objects"]["bbox"]):
                    bw, bh = (x2 - x1) / w, (y2 - y1) / h
                    if bw <= 0 or bh <= 0:
                        continue
                    lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {bw:.6f} {bh:.6f}")
                (lbl_dir / f"{name}.txt").write_text("\n".join(lines))
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="hf")
    ap.add_argument("--out", default="datasets/coco_sub")
    ap.add_argument("--val-count", type=int, default=1000)
    ap.add_argument("--max-side", type=int, default=416)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    tr = convert(sorted(glob.glob(f"{a.src}/train-*.parquet")), out, "train", 0, a.max_side)
    va = convert(sorted(glob.glob(f"{a.src}/val-*.parquet")), out, "val", a.val_count, a.max_side)
    names = YAML.load(Path(__import__("ultralytics").__file__).parent / "cfg/datasets/coco.yaml")["names"]
    YAML.save(out / "data.yaml", {"path": str(out), "train": "images/train", "val": "images/val", "names": names})
    print(f"train {tr}, val {va} -> {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
