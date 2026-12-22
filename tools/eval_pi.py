"""Per-distance score of NCNN models, with the Pi's own detector code and settings.

    python tools/eval_pi.py datasets/pi_sim  out/modelA_ncnn_model out/modelB_ncnn_model
    python tools/eval_pi.py datasets/pi_real out/modelA_ncnn_model

found   : cups with a detection whose centre is on the cup (what aiming needs)
IoU50   : cups with a detection box overlapping the label by >= 50 %
false   : frames without any cup in which the model still reports one
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from turics.detector import FastDetector


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)


def frames(d):
    for p in sorted((d / "images").iterdir()):
        if p.suffix.lower() not in (".png", ".jpg"):
            continue
        im = cv2.imread(str(p))
        if im.shape[:2] != (240, 320):      # real captures are 640x480
            im = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
        lab = d / "labels" / f"{p.stem}.txt"
        if not lab.exists():
            continue                        # not labelled yet
        rows = [list(map(float, l.split()))[1:] for l in lab.read_text().splitlines() if l.strip()]
        yield im, [((x-w/2)*320, (y-h/2)*240, (x+w/2)*320, (y+h/2)*240) for x, y, w, h in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set"); ap.add_argument("models", nargs="+")
    ap.add_argument("--conf", type=float, default=0.40, help="CONF of communicate.py")
    a = ap.parse_args()
    for m in a.models:
        det = FastDetector(m, 256, 192, conf=a.conf, threads=3)
        print(f"\n{Path(m).name}  (conf {a.conf})")
        for d in sorted(x for x in Path(a.set).iterdir() if (x / "images").is_dir()):
            meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
            n = hit = ov = nf = fa = 0
            for im, gt in frames(d):
                r = det(im); nf += 1
                if not gt:
                    fa += bool(r); continue
                for g in gt[:1] if meta.get("first_row_only") else gt:
                    n += 1
                    hit += any(g[0] <= q["center"][0] <= g[2] and g[1] <= q["center"][1] <= g[3] for q in r)
                    ov += any(iou(q["xyxy"], g) >= 0.5 for q in r)
            if n:
                print(f"  {d.name:10s} cups {n:4d}  found {hit/n:6.1%}  IoU50 {ov/n:6.1%}", flush=True)
            elif nf:
                print(f"  {d.name:10s} frames {nf:4d}  false {fa/nf:6.1%}", flush=True)


if __name__ == "__main__":
    main()
