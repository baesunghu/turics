"""Fine-tune YOLO11n into a fast single-class cup detector for the Pi 4.

Speed changes vs. the stock 80-class yolo11n @320x320:
  * nc=1 (cup only)              -> smaller cls head, trivial post-processing
  * SiLU -> ReLU (--act relu)    -> ReLU fuses into NCNN conv (fp32 and int8)
  * train at 256 px              -> run at 256x192 (camera 4:3, no letterbox)
Pretrained COCO weights are transferred; fine-tuning recovers the accuracy
lost by the activation swap.

    python tools/finetune_cup.py --data datasets/cups/data.yaml --epochs 40
    # GPU (Colab etc.) strongly recommended:  --device 0 --batch 64
"""
import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO
from ultralytics.utils import ROOT


def model_yaml(act, out):
    cfg = yaml.safe_load((ROOT / "cfg/models/11/yolo11.yaml").read_text())
    cfg["nc"] = 1
    cfg["scale"] = "n"
    if act == "relu":
        cfg["activation"] = "nn.ReLU()"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/cups/data.yaml")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--act", choices=["relu", "silu"], default="relu")
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--freeze", type=int, default=10,
                    help="freeze first N layers (10 = backbone); use 0 with --act relu")
    ap.add_argument("--name", default="cup_relu_256")
    ap.add_argument("--project", default="runs/cup")
    a = ap.parse_args()

    ycfg = model_yaml(a.act, Path(f"yolo11n-cup-{a.act}.yaml"))
    model = YOLO(str(ycfg)).load(a.weights)
    model.train(
        data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch,
        device=a.device, workers=a.workers, project=a.project, name=a.name,
        exist_ok=True, plots=False,
        # colour is our cue -> no hue augmentation
        # small dataset: gentle SGD, frozen backbone keeps the COCO features
        optimizer="SGD", lr0=0.002, momentum=0.9, warmup_epochs=0.5,
        warmup_bias_lr=0.0, freeze=a.freeze, cos_lr=True, close_mosaic=5,
        hsv_h=0.0, hsv_s=0.3, hsv_v=0.3,
        patience=15,
    )


if __name__ == "__main__":
    main()
