# ============ gradcam_service/main.py ============
import os
import base64
import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from pathlib import Path

app = FastAPI(title="Malaria Grad-CAM Service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS_DIR = Path(__file__).parent / "models"

# ============ TwoLayerCNN (must match training) ============
class TwoLayerCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.relu  = nn.ReLU()
        self.gap   = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1   = nn.Linear(64 * 4 * 4, 128)
        self.fc2   = nn.Linear(128, 2)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

# ============ YOLO Wrapper: returns logits, NOT probs ============
class YOLOClsWrapper(nn.Module):
    def __init__(self, yolo_inner_model):
        super().__init__()
        self.model = yolo_inner_model

    def forward(self, x):
        out = self.model(x)
        # Ultralytics classification eval returns (probs, logits)
        if isinstance(out, (list, tuple)) and len(out) == 2:
            return out[1]  # logits for Grad-CAM
        return out

# ============ Preprocessing ============
def get_transform(model_name):
    if model_name == "mobilenetv3":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
    elif model_name == "shufflenetv2":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    elif model_name == "twolayercnn":
        return transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
    elif model_name in ("yolo11n_cls", "yolo8n_cls"):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    raise ValueError(f"Unknown model: {model_name}")

# ============ Load model + target layer ============
def load_model(model_name):
    if model_name == "twolayercnn":
        model = TwoLayerCNN()
        ckpt = MODELS_DIR / "twolayercnn" / "custom_cnn_final.pth"
        model.load_state_dict(torch.load(ckpt, map_location=device))
        target_layer = model.conv2

    elif model_name == "shufflenetv2":
        model = models.shufflenet_v2_x1_0(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        ckpt = MODELS_DIR / "shufflenetv2" / "shufflenetv2_final.pth"
        model.load_state_dict(torch.load(ckpt, map_location=device))
        # KEY FIX: use the entire conv5 block, not conv5[0]
        target_layer = model.conv5

    elif model_name == "mobilenetv3":
        # WARNING: your current file is NOT a PyTorch state_dict.
        # It is ONNX initializers renamed to .pth.
        # Option A: retrain MobileNetV3 in PyTorch (torchvision)
        # Option B: remove MobileNetV3 from Grad-CAM dropdown
        ckpt = MODELS_DIR / "mobilenetv3" / "mobilenetv3_final.pth"
        if not ckpt.exists():
            raise HTTPException(status_code=500, detail="MobileNetV3 .pth missing")
        # Try loading; if it fails, tell user clearly
        try:
            sd = torch.load(ckpt, map_location=device)
            if any(k.startswith("initializers.onnx") for k in sd.keys()):
                raise HTTPException(
                    status_code=500,
                    detail="MobileNetV3 file is ONNX weights, not PyTorch. "
                           "Retrain in PyTorch or remove from Grad-CAM."
                )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
        model.load_state_dict(sd)
        target_layer = model.features[-1]

    elif model_name in ("yolo11n_cls", "yolo8n_cls"):
        from ultralytics import YOLO
        ckpt = MODELS_DIR / model_name / "best.pt"
        base = YOLO(str(ckpt))
        model = YOLOClsWrapper(base.model)
        # CRITICAL: re-enable gradients on all parameters
        for p in model.parameters():
            p.requires_grad = True
        # Penultimate layer (before classifier)
        target_layer = base.model.model[7]

    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.to(device).eval()
    return model, target_layer

# ============ Cache ============
_model_cache = {}

def get_model(model_name):
    if model_name not in _model_cache:
        _model_cache[model_name] = load_model(model_name)
    return _model_cache[model_name]

# ============ Grad-CAM endpoint ============
@app.post("/gradcam")
async def gradcam(
    file: UploadFile = File(...),
    model_name: str = Form(...),
    target_class: int = Form(1),
):
    try:
        contents = await file.read()
        img_np = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Invalid image")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img_rgb.shape[:2]

        tf = get_transform(model_name)
        pil_img = Image.fromarray(img_rgb)
        input_tensor = tf(pil_img).unsqueeze(0).to(device)

        model, target_layer = get_model(model_name)

        # CRITICAL: ensure autograd is enabled during forward
        with torch.enable_grad():
            cam = GradCAM(model=model, target_layers=[target_layer])
            targets = [ClassifierOutputTarget(target_class)]
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

        grayscale_cam = cv2.resize(grayscale_cam, (orig_w, orig_h))
        rgb_float = img_rgb.astype(np.float32) / 255.0
        visualization = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

        mask = (grayscale_cam > 0.5).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h > 100:
                boxes.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h)})
                cv2.rectangle(visualization, (x, y), (x + w, y + h), (255, 0, 0), 2)

        _, buf = cv2.imencode(".jpg", cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
        b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

        return {
            "model": model_name,
            "target_class": target_class,
            "heatmap_base64": b64,
            "bounding_boxes": boxes,
            "image_size": {"width": int(orig_w), "height": int(orig_h)},
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Grad-CAM failed: {repr(e)}")

@app.get("/health")
def health():
    return {"status": "ok", "device": str(device), "models_dir": str(MODELS_DIR)}