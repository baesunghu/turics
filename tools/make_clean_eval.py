"""Build a 'clean' cup test set from held-out photos (COCO val + Open Images val/test).

A normal test set punishes the model for things that are not its fault:
unlabelled cups (a correct detection counts as a false positive), cups too
small to see at 256x192, and doubtful labels. This keeps only photos where
the answer key is trustworthy:

  1. every labelled cup is big enough at the model input (>= MIN_PX on both sides at 256x192)
  2. a much bigger model (YOLO11x, COCO, 640 px) finds no confident cup
     that is missing from the labels            -> no unlabelled cups
  3. YOLO11x also finds every labelled cup       -> no doubtful labels
  4. cup-free photos are kept as negatives only if YOLO11x sees no cup either

    python tools/make_clean_eval.py            # -> datasets/clean_eval + datasets/clean_eval.yaml

Note: rule 3 also drops genuinely hard cups, so this set is deliberately
easier than COCO. It measures "clear cups, reliable labels", close to the
real table setup - not general cup detection.
"""
import argparse, shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
SOURCES = [DATA / "cups/images/val", DATA / "oi_eval/images"]
COCO_CUP = 41


def labels_for(img):
    """YOLO rule: .../images/... -> .../labels/..., .jpg -> .txt"""
    parts = list(img.parts)
    k = len(parts) - 1 - parts[::-1].index("images")
    p = Path(*parts[:k], "labels", *parts[k + 1:]).with_suffix(".txt")
    if not p.exists():
        return np.zeros((0, 4))
    v = np.loadtxt(p, ndmin=2)
    return v[:, 1:5] if len(v) else np.zeros((0, 4))


def iou(a, b):  # xyxy, (N,4) x (M,4)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def xywh2xyxy(v):
    return np.stack([v[:, 0] - v[:, 2] / 2, v[:, 1] - v[:, 3] / 2,
                     v[:, 0] + v[:, 2] / 2, v[:, 1] + v[:, 3] / 2], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-px", type=float, default=16, help="min cup side at 256x192 input")
    ap.add_argument("--extra-conf", type=float, default=0.5, help="big-model conf for an unlabelled cup")
    ap.add_argument("--find-conf", type=float, default=0.1, help="big-model conf to confirm a label")
    ap.add_argument("--teacher", default="yolo11x.pt")
    ap.add_argument("--out", default=str(DATA / "clean_eval"))
    a = ap.parse_args()

    from ultralytics import YOLO
    teacher = YOLO(a.teacher)
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir(parents=True)

    stats = dict(total=0, small=0, unlabelled=0, doubtful=0, empty=0, neg=0, kept=0, cups=0)
    imgs = [p for s in SOURCES for p in sorted(s.glob("*.jpg"))]
    for k in range(0, len(imgs), 32):
        batch = imgs[k:k + 32]
        res = teacher.predict([str(p) for p in batch], imgsz=640, conf=a.find_conf,
                              classes=[COCO_CUP], verbose=False)
        for img, r in zip(batch, res):
            stats["total"] += 1
            gt = labels_for(img)
            if len(gt) == 0:
                # cup-free photo: keep as a negative (tests false alarms) only if the
                # big model is also sure there is no cup in it
                if len(r.boxes) and r.boxes.conf.max().item() >= 0.25:
                    stats["empty"] += 1
                    continue
                shutil.copy(img, out / "images" / img.name)
                (out / "labels" / f"{img.stem}.txt").write_text("")
                stats["neg"] += 1
                continue
            if np.any(gt[:, 2] * 256 < a.min_px) or np.any(gt[:, 3] * 192 < a.min_px):
                stats["small"] += 1
                continue
            det = r.boxes.xyxyn.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            g = xywh2xyxy(gt)
            m = iou(det, g) if len(det) else np.zeros((0, len(g)))
            if np.any((conf >= a.extra_conf) & (m.max(1, initial=0) < 0.3)):
                stats["unlabelled"] += 1
                continue
            if len(det) == 0 or np.any(m.max(0) < 0.5):
                stats["doubtful"] += 1
                continue
            shutil.copy(img, out / "images" / img.name)
            np.savetxt(out / "labels" / f"{img.stem}.txt",
                       np.hstack([np.zeros((len(gt), 1)), gt]), fmt="%d %.6f %.6f %.6f %.6f")
            stats["kept"] += 1
            stats["cups"] += len(gt)
        print(f"  {min(k + 32, len(imgs))}/{len(imgs)}", flush=True)

    (DATA / "clean_eval.yaml").write_text(
        "path: " + out.as_posix() + "\ntrain: images\nval: images\nnames:\n  0: cup\n")
    print("\nphotos checked      ", stats["total"])
    print("dropped: tiny cup   ", stats["small"])
    print("dropped: unlabelled ", stats["unlabelled"])
    print("dropped: doubtful   ", stats["doubtful"])
    print("dropped: no label but big model sees a cup", stats["empty"])
    print("kept: cup-free photos (negatives)", stats["neg"])
    print(f"kept                 {stats['kept']} photos, {stats['cups']} cups -> {out}")


if __name__ == "__main__":
    main()
