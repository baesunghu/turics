"""YOLO11 -> NCNN 'fast' export (raw head, dynamic input size).

Ultralytics' default NCNN export bakes the DFL decode, sigmoid and anchor
grid for one fixed input size (e.g. 320x320 -> 2100 anchors) into the graph.
This export stops at the per-level head convolutions instead:

    out0: [64 + nc, H/8,  W/8 ]   (P3)
    out1: [64 + nc, H/16, W/16]   (P4)
    out2: [64 + nc, H/32, W/32]   (P5)

so that
  * one model runs at any input size that is a multiple of 32
    (e.g. 256x192 = the camera's 4:3 aspect, no letterbox padding),
  * DFL/sigmoid run in numpy only for the few anchors above the threshold.

Usage:
    python tools/export_ncnn_fast.py --weights runs/detect/turics_256/weights/best.pt \
        --imgsz 192 256 --out yolo11n_fast_ncnn_model
"""
import argparse
import shutil
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


class RawHead(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model.model  # nn.Sequential of layers
        self.save = model.save

    def forward(self, x):
        y = []
        for m in self.model[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        d = self.model[-1]
        feats = [y[j] for j in d.f]
        return tuple(
            torch.cat((d.cv2[i](feats[i]), d.cv3[i](feats[i])), 1)
            for i in range(d.nl)
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--imgsz", nargs=2, type=int, default=[192, 256], metavar=("H", "W"))
    ap.add_argument("--out", default="yolo11n_fast_ncnn_model")
    ap.add_argument("--relu", action="store_true",
                    help="replace SiLU by ReLU (only for weights trained with --relu)")
    args = ap.parse_args()

    import pnnx

    yolo = YOLO(args.weights)
    model = yolo.model.float().eval().fuse()
    if args.relu:
        for m in model.modules():
            if hasattr(m, "act") and isinstance(m.act, torch.nn.SiLU):
                m.act = torch.nn.ReLU(inplace=True)
    net = RawHead(model).eval()

    h, w = args.imgsz
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_pnnx"
    work.mkdir(exist_ok=True)

    x = torch.rand(1, 3, h, w)
    x2 = torch.rand(1, 3, 320, 320)  # second shape -> dynamic H/W in ncnn
    pt = work / "model.pt"
    with torch.no_grad():
        pnnx.export(net, str(pt), (x,), (x2,))

    for ext in ("param", "bin"):
        shutil.move(str(work / f"model.ncnn.{ext}"), out / f"model.ncnn.{ext}")
    shutil.rmtree(work, ignore_errors=True)
    for f in Path(".").glob("model_pnnx*"):
        f.unlink(missing_ok=True)

    names = model.names
    meta = {
        "format": "raw_head",
        "imgsz": [h, w],
        "reg_max": int(model.model[-1].reg_max),
        "strides": [int(s) for s in model.stride.tolist()],
        "act": "relu" if args.relu else "silu",
        "names": {int(k): v for k, v in names.items()},
    }
    (out / "metadata.yaml").write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
