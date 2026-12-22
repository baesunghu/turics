"""Held-out photos -> frames that look like the Pi camera view, one folder per distance.

No cup is cut out or pasted. For each distance we crop the region of a held-out photo in
which a real cup has the size a 10 cm tall cup has in our 320x240 frame (VFOV 20 deg),
then add Pi-like blur / dimming / colour cast / sensor noise.

  datasets/pi_sim/d1m ... d7m   images/ labels/   (FIRST label row = the cup at that distance)
  datasets/pi_sim/neg           cup-free frames (false alarms)

Label check: YOLO11x looks at the crop BEFORE the degradation; a crop with a cup it sees
but the labels miss is dropped, and so is a target cup it cannot find at all. That drops
some truly hard cups, so scores are a little optimistic.

    python tools/make_pi_sim.py --per 150
"""
import argparse, json, math, shutil, sys, warnings
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_clean_eval import labels_for, iou, xywh2xyxy, DATA, COCO_CUP

FW, FH = 320, 240
FOCAL = FH / 2 / math.tan(math.radians(20.0 / 2))
DIST = [1, 2, 3, 4, 5, 7]
SRC = [DATA / "cups/images/val", DATA / "oi_eval/images", DATA / "o365_eval/images"]   # none is trained on


def pi_look(im, rng):
    x = im.astype(np.float32)
    if rng.random() < 0.5:                                   # slight pan motion blur
        k = np.zeros((3, 3), np.float32); k[1] = 1 / 3
        x = cv2.filter2D(x, -1, k)
    x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 0.7))   # lens
    x *= rng.uniform(0.6, 1.0)                               # short exposure indoors
    x *= rng.uniform(0.93, 1.07, 3).astype(np.float32)       # white balance error
    s = rng.uniform(2, 6)
    x += rng.normal(0, 1, x.shape) * np.sqrt(s * s * (0.4 + x / 160))   # shot + read noise
    return np.clip(x, 0, 255).astype(np.uint8)


def crop_for(gt, W, H, d, rng):
    """(x0,y0,w,h,target index) or None"""
    want = 0.10 * FOCAL / d
    ok = []
    for j, (cx, cy, w, h) in enumerate(gt):
        ph = h * H
        ch, cw = FH * ph / want, FW * ph / want
        edge = cx - w/2 < .01 or cy - h/2 < .01 or cx + w/2 > .99 or cy + h/2 > .99
        if ph >= want and ch <= H and cw <= W and not edge and 0.5 < w * W / ph < 1.6:
            ok.append((j, cw, ch))
    if not ok:
        return None
    j, cw, ch = ok[rng.integers(len(ok))]
    cx, cy, w, h = gt[j] * [W, H, W, H]
    lo, hi = max(0, cx + w/2 - cw), min(W - cw, cx - w/2)
    x0 = rng.uniform(lo, hi) if hi > lo else np.clip(cx - cw/2, 0, W - cw)
    lo, hi = max(0, cy + h/2 - ch), min(H - ch, cy - h/2)
    y0 = rng.uniform(lo, hi) if hi > lo else np.clip(cy - ch/2, 0, H - ch)
    return x0, y0, cw, ch, j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=150, help="frames per distance")
    ap.add_argument("--neg", type=int, default=600)
    ap.add_argument("--out", default=str(DATA / "pi_sim"))
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    from ultralytics import YOLO
    teacher = YOLO(str(ROOT / "yolo11x.pt"))

    def look(im):   # CPU: the GPU is busy training
        r = teacher.predict(im, imgsz=640, conf=0.1, classes=[COCO_CUP], device="cpu", verbose=False)[0]
        return r.boxes.xyxyn.numpy(), r.boxes.conf.numpy()

    rng = np.random.default_rng(0)
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    imgs = [p for s in SRC for p in sorted(s.glob("*.jpg"))]
    # a patch whose download broke off earlier may have left some photos in the training set
    trained = {p.name for t in ("o365_train", "o365_val") for p in (DATA / t / "images").glob("*.jpg")}
    n0 = len(imgs)
    imgs = [p for p in imgs if p.name not in trained]
    print(f"{len(imgs)} held-out photos ({n0 - len(imgs)} removed: also in training)", flush=True)
    warnings.filterwarnings("ignore", message=".*input contained no data.*")
    gts = {p: labels_for(p) for p in imgs}
    summary = {}
    for d in DIST:
        o = out / f"d{d}m"
        (o / "images").mkdir(parents=True); (o / "labels").mkdir()
        st = dict(kept=0, unlabelled=0, unconfirmed=0)
        for i in rng.permutation(len(imgs)):
            if st["kept"] >= a.per:
                break
            p = imgs[i]; gt = gts[p]
            if not len(gt):
                continue
            im = cv2.imread(str(p)); H, W = im.shape[:2]
            c = crop_for(gt, W, H, d, rng)
            if c is None:
                continue
            x0, y0, cw, ch, j = c
            crop = im[int(y0):int(y0 + ch), int(x0):int(x0 + cw)]
            ch, cw = crop.shape[:2]
            b = xywh2xyxy(gt) * [W, H, W, H] - [int(x0), int(y0), int(x0), int(y0)]
            full = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            b = np.clip(b, 0, [cw, ch, cw, ch])
            vis = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / full
            order = [j] + [k for k in range(len(gt)) if k != j and vis[k] > 0.3]
            g = b[order] / [cw, ch, cw, ch]
            det, conf = look(crop)
            m = iou(det, g) if len(det) else np.zeros((0, len(g)))
            if np.any((conf >= 0.5) & (m.max(1, initial=0) < 0.3)):
                st["unlabelled"] += 1; continue
            if not len(det) or m[:, 0].max() < 0.5:
                st["unconfirmed"] += 1; continue
            f = pi_look(cv2.resize(crop, (FW, FH), interpolation=cv2.INTER_AREA), rng)
            cv2.imwrite(str(o / "images" / f"{p.stem}.png"), f)
            (o / "labels" / f"{p.stem}.txt").write_text("\n".join(
                f"0 {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}" for x1, y1, x2, y2 in g))
            st["kept"] += 1
        (o / "meta.json").write_text(json.dumps({"distance_m": d, "first_row_only": True}))
        summary[f"d{d}m"] = st
        print(f"d{d}m", st, flush=True)

    # negatives come from the clean set: YOLO11x already agreed that they hold no cup
    o = out / "neg"; (o / "images").mkdir(parents=True); (o / "labels").mkdir()
    neg = [p for p in sorted((DATA / "clean_eval/images").glob("*.jpg")) if not len(labels_for(p))]
    for i in rng.permutation(len(neg))[:a.neg]:
        im = cv2.imread(str(neg[i])); H, W = im.shape[:2]
        s = min(W / FW, H / FH) * rng.uniform(0.6, 1.0)
        w, h = int(FW * s), int(FH * s)
        x0, y0 = rng.integers(W - w + 1), rng.integers(H - h + 1)
        f = pi_look(cv2.resize(im[y0:y0+h, x0:x0+w], (FW, FH), interpolation=cv2.INTER_AREA), rng)
        cv2.imwrite(str(o / "images" / f"{neg[i].stem}.png"), f)
        (o / "labels" / f"{neg[i].stem}.txt").write_text("")
    print("neg", min(a.neg, len(neg)))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
