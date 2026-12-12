from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.export(
    format="onnx",
    imgsz=320,
    quantize=8,
    data="coco.yaml",
    fraction=0.1,
    batch=1,
    device="cpu"
)