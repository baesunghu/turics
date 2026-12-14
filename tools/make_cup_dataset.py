"""Ultralytics COCO-format dataset -> single-class 'cup' dataset.

Keeps every image that contains a cup (COCO id 41 -> class 0) plus a fraction of
cup-free images as negatives (reduces false positives on mugs/bottles/bowls).
Extra folders (e.g. your own photos of the real cups, already labelled with
class 0) can be merged with --extra.

    python tools/make_cup_dataset.py --src datasets/coco_sub --out datasets/cups --neg 0.25
"""
import argparse
import random
import shutil
from pathlib import Path

COCO_CUP = 41


def build(src, out, split, neg_ratio, rng):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    pos = neg = 0
    for lbl in sorted((src / "labels" / split).glob("*.txt")):
        rows = [l.split() for l in lbl.read_text().splitlines() if l.strip()]
        cups = [r for r in rows if int(r[0]) == COCO_CUP]
        if not cups and rng.random() > neg_ratio:
            continue
        img = src / "images" / split / f"{lbl.stem}.jpg"
        shutil.copy(img, out / "images" / split / img.name)
        (out / "labels" / split / lbl.name).write_text("\n".join("0 " + " ".join(r[1:]) for r in cups))
        pos += bool(cups)
        neg += not cups
    return pos, neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="datasets/coco_sub")
    ap.add_argument("--out", default="datasets/cups")
    ap.add_argument("--neg", type=float, default=0.25, help="fraction of cup-free images kept")
    ap.add_argument("--extra", nargs="*", default=[], help="extra YOLO dirs with images/ and labels/ (class 0 = cup)")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out).resolve()
    rng = random.Random(0)
    for split in ("train", "val"):
        print(split, "cup/neg images:", build(src, out, split, a.neg, rng))
    for e in map(Path, a.extra):
        for img in (e / "images").glob("*"):
            shutil.copy(img, out / "images" / "train" / img.name)
            lbl = e / "labels" / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy(lbl, out / "labels" / "train" / lbl.name)
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: cup\n")
    print("->", out / "data.yaml")


if __name__ == "__main__":
    main()
