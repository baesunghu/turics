"""AP50 / precision / recall of NCNN raw-head models on a YOLO image folder.

    python tools/eval_ncnn.py datasets/cups/images/val out/modelA_ncnn_model out/modelB_ncnn_model
Same decode as on the Pi (turics/detector.py), 256x192 input.
"""
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from turics.detector import FastDetector

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)

def run(imgdir, model, thr=0.5):
    det = FastDetector(model, 256, 192, conf=0.01, threads=4, max_det=100)
    recs, ngt = [], 0
    tp_at = fp_at = 0
    for p in sorted(Path(imgdir).glob("*.jpg")):
        im = cv2.imread(str(p)); H, W = im.shape[:2]
        lp = Path(str(p.parent).replace("images", "labels")) / (p.stem + ".txt")
        gts = []
        if lp.exists():
            for l in lp.read_text().split("\n"):
                if l.strip():
                    _, cx, cy, w, h = map(float, l.split())
                    gts.append(((cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H))
        ngt += len(gts)
        used = [False] * len(gts)
        for d in sorted(det(im), key=lambda d: -d["conf"]):
            best, bj = 0, -1
            for j, g in enumerate(gts):
                v = iou(d["xyxy"], g)
                if v > best and not used[j]:
                    best, bj = v, j
            ok = best >= 0.5
            if ok: used[bj] = True
            recs.append((d["conf"], ok))
    recs.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in recs]); fp = np.cumsum([not r[1] for r in recs])
    rec = tp / max(ngt, 1); prec = tp / np.maximum(tp + fp, 1)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])
    ap = np.sum((mrec[1:] - mrec[:-1]) * mpre[1:])
    k = sum(1 for r in recs if r[0] >= thr)
    P = tp[k-1] / k if k else 0; R = tp[k-1] / ngt if k else 0
    return ap, P, R

if __name__ == "__main__":
    for m in sys.argv[2:]:
        ap, P, R = run(sys.argv[1], m)
        print(f"{Path(m).name:32s} AP50 {ap:.3f}  P@0.5 {P:.3f}  R@0.5 {R:.3f}", flush=True)
