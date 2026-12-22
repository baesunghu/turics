"""Cup detector on COCO + Open Images + Objects365 cups SiLU, 256 px.

    python tools/train_big.py                    # train on every cup folder found
    python tools/train_big.py --epochs 100 --batch 48

Data
  datasets/cups/images/train      COCO cups (from the kit, untouched)
  datasets/oi_cups, o365_val, o365_train   Open Images / Objects365 cups (plain files)
  val = datasets/cups/images/val  same COCO val as before -> fair comparison
  datasets/oi_eval                Open Images val/test cups, NOT trained on: 2nd test set

Augmentation is done on the fly every epoch (nothing is duplicated on disk):
mosaic, wide scale (small far-away cups), flips, mild colour jitter.
"""
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
# extra cup folders (images/ + labels/), written directly by the fetch scripts, no 7z:
#   oi_cups (Open Images), o365_val, o365_train (Objects365)
EXTRA = ["coco_full", "oi_cups", "o365_val", "o365_train"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--name", default="cup_silu_256_big")
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=2, help="warmup epochs")
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    from ultralytics import YOLO
    sys.path.insert(0, str(ROOT / "tools"))
    from finetune_cup import model_yaml

    train = ["cups/images/train"]
    print("cups (COCO):", sum(1 for _ in (DATA / "cups/images/train").glob("*.jpg")), "images", flush=True)
    for name in EXTRA:
        d = DATA / name / "images"
        n = sum(1 for _ in d.glob("*.jpg")) if d.exists() else 0
        print(f"{name}: {n} images", flush=True)
        if n:
            train.append(f"{name}/images")
    data = ROOT / "datasets" / "cups_big.yaml"
    data.write_text("path: " + (ROOT / "datasets").as_posix() + "\n"
                    "train:\n" + "".join(f"  - {t}\n" for t in train) +
                    "val: cups/images/val\nnames:\n  0: cup\n")

    last = ROOT / "runs" / a.name / "weights" / "last.pt"
    if a.resume and last.exists():
        YOLO(str(last)).train(resume=True, workers=a.workers)
    else:
        model = YOLO(str(model_yaml("silu", ROOT / "yolo11n-cup-silu.yaml"))).load(a.weights)
        model.train(
            data=str(data), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=0,
            workers=a.workers, project=str(ROOT / "runs"), name=a.name, exist_ok=True,
            plots=False, freeze=0, optimizer="SGD", lr0=a.lr0, momentum=0.937,
            cos_lr=True, warmup_epochs=a.warmup, close_mosaic=a.close_mosaic, patience=30,
            # on-the-fly augmentation
            mosaic=1.0, scale=0.7, translate=0.15, fliplr=0.5,
            hsv_h=0.02, hsv_s=0.5, hsv_v=0.4,   # mild colour jitter, cups keep their colour family
        )
    best = ROOT / "runs" / a.name / "weights" / "best.pt"
    print("best:", best)
    # second test set: Open Images val/test cups (held out of training, cleaner photos)
    ev = DATA / "oi_eval.yaml"
    ev.write_text("path: " + DATA.as_posix() + "\ntrain: oi_eval/images\nval: oi_eval/images\n"
                  "names:\n  0: cup\n")
    tests = [("COCO val", data), ("Open Images val/test", ev)]
    if (DATA / "clean_eval.yaml").exists():   # tools/make_clean_eval.py
        tests.append(("clean set", DATA / "clean_eval.yaml"))
    for name, yml in tests:
        m = YOLO(str(best)).val(data=str(yml), imgsz=a.imgsz, batch=32, plots=False, verbose=False)
        print(f"== {name}: mAP50 {m.box.map50:.3f}  mAP50-95 {m.box.map:.3f}  "
              f"P {m.box.mp:.3f}  R {m.box.mr:.3f}", flush=True)


if __name__ == "__main__":
    main()
