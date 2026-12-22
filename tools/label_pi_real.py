"""Label photos of capture_set.py on the PC, then score with tools/eval_pi.py.

    python tools/label_pi_real.py datasets/pi_real          # big model labels, prints what needs you
    python tools/label_pi_real.py datasets/pi_real --fix    # draw boxes on the photos it was unsure of
    python tools/label_pi_real.py datasets/pi_real --fix --all   # check every photo

--fix: drag a box around each cup, SPACE after each box, ESC when the photo is done.
Photos where the big model did not find exactly the number of cups given at capture time
stay unlabelled until --fix, so hard photos are never silently dropped: eval_pi.py skips
unlabelled photos, and this script tells how many are left.
"""
import argparse, json, sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]


def save(d, stem, boxes, W, H):
    (d / "labels").mkdir(exist_ok=True)
    (d / "labels" / f"{stem}.txt").write_text("\n".join(
        f"0 {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}" for x1, y1, x2, y2 in boxes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set"); ap.add_argument("--fix", action="store_true")
    ap.add_argument("--all", action="store_true"); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dirs = [d for d in sorted(Path(a.set).iterdir()) if (d / "images").is_dir()]
    if not dirs:
        sys.exit(f"no photos under {a.set}")
    teacher = None
    left = 0
    for d in dirs:
        cups = json.loads((d / "meta.json").read_text()).get("cups", {})
        for p in sorted((d / "images").glob("*.png")):
            lab = d / "labels" / f"{p.stem}.txt"
            if lab.exists() and not (a.fix and a.all):
                continue
            im = cv2.imread(str(p)); H, W = im.shape[:2]
            want = cups.get(p.stem, 1)
            if want == 0:
                save(d, p.stem, [], W, H); continue
            if a.fix:
                big = cv2.resize(im, None, fx=2, fy=2)
                if lab.exists():
                    for l in lab.read_text().splitlines():
                        _, x, y, w, h = map(float, l.split())
                        cv2.rectangle(big, (int((x-w/2)*2*W), int((y-h/2)*2*H)),
                                      (int((x+w/2)*2*W), int((y+h/2)*2*H)), (0, 255, 0), 1)
                r = cv2.selectROIs(f"{want} cup(s): drag, SPACE, ESC when done", big, False)
                cv2.destroyAllWindows()
                b = [(x/2, y/2, (x+w)/2, (y+h)/2) for x, y, w, h in r if w > 3 and h > 3] if len(r) else []
                if b:
                    save(d, p.stem, b, W, H)
                elif not lab.exists():
                    left += 1; print("no box drawn, still unlabelled:", p.name)
                continue
            if teacher is None:
                from ultralytics import YOLO
                teacher = YOLO(str(ROOT / "yolo11x.pt"))
            r = teacher.predict(im, imgsz=960, conf=0.4, classes=[41], device=a.device, verbose=False)[0]
            if len(r.boxes) == want:
                save(d, p.stem, r.boxes.xyxy.cpu().numpy().tolist(), W, H)
            else:
                left += 1
                print(f"needs you: {d.name}/{p.name} (big model sees {len(r.boxes)}, you said {want})")
        n = len(list((d / "images").glob("*.png"))); k = len(list((d / "labels").glob("*.txt")))
        print(f"{d.name}: {k}/{n} labelled", flush=True)
    print("all labelled" if not left else f"{left} photo(s) left: run again with --fix")


if __name__ == "__main__":
    main()
