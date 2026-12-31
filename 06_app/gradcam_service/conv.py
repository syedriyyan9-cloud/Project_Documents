from ultralytics import YOLO
base = YOLO("models/yolo11n_cls/best.pt")
for i, layer in enumerate(base.model.model):
    print(i, type(layer).__name__)