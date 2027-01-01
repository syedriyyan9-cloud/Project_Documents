# 9. Grad-CAM Explainability Integration

## 9.1 Why Grad-CAM

The malaria classifier returns `Parasitized` or `Uninfected` with a confidence score, but a screening aid for rural health workers needs to show **where** the model is looking. **Grad-CAM** (Gradient-weighted Class Activation Mapping) was added to satisfy this explainability requirement: it highlights the regions of the input image that most influenced the predicted class.

## 9.2 Architecture Decision: Python Microservice Alongside Express

* **Problem:** Node.js has no mature equivalent of PyTorch or `pytorch-grad-cam`. ONNX Runtime (used for the existing malaria prediction) does not support gradient backpropagation, so Grad-CAM cannot run on the deployed `.onnx` models.
* **Solution:** Keep the Express backend unchanged for inference, and add a separate Python FastAPI microservice (`gradcam_service/`) that loads the original PyTorch `.pth`/`.pt` weights and runs Grad-CAM. Express forwards Grad-CAM requests to this service over HTTP.

```text
React Frontend (client/)
      │
      ▼
Express Backend (server/)
      ├── /api/predict/malaria   → ONNX Runtime (unchanged)
      └── /api/gradcam/malaria   → HTTP → FastAPI (gradcam_service/)
                                              ├── loads .pth/.pt weights
                                              ├── runs Grad-CAM
                                              └── returns base64 heatmap + bounding boxes
```

## 9.3 Grad-CAM Service (`gradcam_service/main.py`)

### Directory layout:

```text
gradcam_service/
├── main.py
├── requirements.txt
└── models/
    ├── twolayercnn/custom_cnn_final.pth
    ├── shufflenetv2/shufflenetv2_final.pth
    ├── mobilenetv3/mobilenetv3_final.pth   (see issue 9.6)
    ├── yolo11n_cls/best.pt
    └── yolo8n_cls/best.pt
```

* **Models supported:** `TwoLayerCNN`, `ShuffleNetV2`, `YOLOv11n-cls`, `YOLOv8n-cls`. `MobileNetV3` is blocked by a format issue (see [9.6](#96-problems-encountered-during-grad-cam)).

### Target layers selected:

| Model | Target layer | Reason |
| :--- | :--- | :--- |
| **TwoLayerCNN** | `conv2` | Last conv layer before FC |
| **ShuffleNetV2** | `conv5` (entire block) | Last conv block before FC; using `conv5[0]` alone gave poor heatmaps |
| **YOLOv11n-cls** | `base.model.model[-2]` | Penultimate block before classifier |
| **YOLOv8n-cls** | `base.model.model[-2]` | Same |

* **Preprocessing:** Must match training — `MobileNetV3` uses `[-1, 1]` normalization, `ShuffleNetV2` and YOLO use ImageNet mean/std, `TwoLayerCNN` uses `mean/std = 0.5`.
* **Endpoint:** `POST /gradcam` accepts `file` (image), `model_name`, `target_class` (`0 = Parasitized`, `1 = Uninfected`). Returns JSON with `heatmap_base64` (JPEG with overlay), `bounding_boxes` (contours where activation $> 0.5$, filtered to area $> 100$ px), and `image_size`.
* **YOLO handling:** A `YOLOClsWrapper` wraps `base.model` so the forward pass returns logits (not probabilities). All parameters are set `requires_grad = True`, and the Grad-CAM call is wrapped in `with torch.enable_grad():` to avoid the `"does not require grad"` error.

## 9.4 Backend Integration

* **New file:** `server/routes/gradcam.js` — receives the image via `multer`, forwards it to `${GRADCAM_URL}/gradcam` using `axios` + `form-data`, returns the JSON. `GRADCAM_URL` is an environment variable defaulting to `http://localhost:8000`.
* **`server/index.js`:** Added `const gradcamRouter = require("./routes/gradcam");` and `app.use("/api", gradcamRouter);`.
* **New dependencies:** `axios`, `form-data` (installed via `npm install axios form-data`).

## 9.5 Frontend Integration

* **`client/src/api.js`:** Added `predictMalariaGradcam(file, model, targetClass)` which posts to `/gradcam/malaria`.
* **`client/src/components/MalariaUpload.jsx`:** Added a Grad-CAM section with a model dropdown (`ShuffleNetV2`, `TwoLayerCNN`, `YOLOv11n-cls`, `YOLOv8n-cls`), a **"View Grad-CAM"** button, and an `<img>` rendering `data:image/jpeg;base64,${heatmap_base64}`. Bounding box count is shown below the heatmap.
* **Target class note:** The backend `CLASSES` array is `["Parasitized", "Uninfected"]`, so index `0 = Parasitized`. The Grad-CAM call passes `targetClass = 0` to highlight parasite evidence (not `Uninfected`).

## 9.6 Problems Encountered During Grad-CAM

### Problem 1: YOLO `RuntimeError('element 0 of tensors does not require grad and does not have a grad_fn')`
* **Cause:** YOLO parameters had `requires_grad=False` and the forward pass ran without autograd.
* **Fix:** Set `p.requires_grad = True` on all parameters after loading, wrap the Grad-CAM call in `with torch.enable_grad():`, and ensure the wrapper returns logits (`out[1]`) not probabilities (`out[0]`).

### Problem 2: ShuffleNetV2 heatmap was poor
* **Cause:** Target layer `conv5[0]` was too early; spatial resolution and semantic content were insufficient.
* **Fix:** Changed target layer to the entire `conv5` block. Also verified preprocessing matched training (ImageNet normalization).

### Problem 3: MobileNetV3 cannot run Grad-CAM
* **Cause:** The `.pth` file saved from Keras is actually ONNX weights renamed to `.pth`. Inspecting the state dict showed keys like `initializers.onnx_initializer_0`, which do not match `torchvision.models.mobilenet_v3_large` parameter names, so `load_state_dict` fails.
* **Status:** MobileNetV3 is excluded from the Grad-CAM dropdown. Options are (a) retrain MobileNetV3 in PyTorch, or (b) keep it ONNX-only for prediction. Documented as a limitation.

### Problem 4: `ModuleNotFoundError: No module named 'ultralytics'` on Render
* **Cause:** `ultralytics` was not in `gradcam_service/requirements.txt`, so Render did not install it during build.
* **Fix:** Add `ultralytics` (or `ultralytics-opencv-headless`) to `requirements.txt` and rebuild.

## 9.7 Deployment on Render

### Two Render Web Services:

| Service | Runtime | Start command | Notes |
| :--- | :--- | :--- | :--- |
| **Express backend** | Node | `npm start` | Existing; env var `GRADCAM_URL` points to Python service |
| **Grad-CAM service** | Python 3 | `uvicorn main:app --host 0.0.0.0 --port $PORT` | Free tier 512MB RAM — memory is the main constraint |

* **Frontend:** Unchanged, still on Vercel pointing to the Express Render URL.
* **Request flow in production:** `React` → `Express (/api/gradcam/malaria)` → `GRADCAM_URL/gradcam` → `FastAPI` → response.

### Free-tier caveats:

* Render free Web Services sleep after 15 minutes idle; cold start is 30–60s. `gradcam.js` sets `timeout: 60000` to cover this.
* 512MB RAM is tight for PyTorch + multiple models. Keeping only one or two models in `gradcam_service/models/` is recommended.
* CPU-only PyTorch should be pinned in `requirements.txt` to avoid installing ~800MB of CUDA libraries that are unused on Render's CPU environment:

```text
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.8.0+cpu
```

* **Alternative platforms considered:** Hugging Face Spaces (16GB RAM free, best fit for memory), Google Cloud Run (free tier but credit card required), Railway ($5 credit, 0.5GB cap), Modal ($30 credit, API-token auth). **Hugging Face Spaces** is the recommended fallback if Render OOMs.

---

# 10. Application Structure (Current)

```text
D:\FYP_Documents\06_app\
├── client/                         # React frontend (Vercel)
│   └── src/
│       ├── api.js                  # axios wrappers: predictDengue, predictMalaria, predictMalariaGradcam, sendChat
│       ├── App.js
│       └── components/
│           ├── DengueUpload.jsx
│           ├── MalariaUpload.jsx   # includes Grad-CAM button + heatmap display
│           └── Chatbot.jsx
├── server/                         # Express backend (Render)
│   ├── index.js                    # mounts dengue, malaria, gradcam, chatbot routers
│   ├── package.json                # added axios, form-data
│   ├── models/                     # ONNX models for inference
│   │   ├── TwoLayerCNN_malaria.onnx
│   │   ├── ShuffleNetV2_malaria.onnx
│   │   └── MobileNetV3_malaria.onnx
│   └── routes/
│       ├── dengue.js
│       ├── malaria.js              # ONNX inference, ACTIVE_MODEL switch
│       ├── gradcam.js              # NEW: forwards to GRADCAM_URL
│       └── chatbot.js
└── gradcam_service/                # Python FastAPI (Render, separate service)
    ├── main.py                     # Grad-CAM logic for 4 models
    ├── requirements.txt            # torch (CPU), ultralytics, fastapi, uvicorn, pytorch-grad-cam, opencv-python-headless
    └── models/
        ├── twolayercnn/custom_cnn_final.pth
        ├── shufflenetv2/shufflenetv2_final.pth
        ├── mobilenetv3/mobilenetv3_final.pth   (ONNX-in-.pth; excluded from Grad-CAM)
        ├── yolo11n_cls/best.pt
        └── yolo8n_cls/best.pt
```

## 10.1 Environment Variables

| Service | Variable | Value |
| :--- | :--- | :--- |
| **Express (Render)** | `GRADCAM_URL` | `https://<gradcam-service>.onrender.com` |
| **Express (local)** | `GRADCAM_URL` | `http://localhost:8000` (default) |
| **Client** | `baseURL` | `https://project-dengue-malaria-detection.onrender.com/api` (prod) / `http://localhost:5000/api` (local, commented) |

## 10.2 Local Development Startup

1. `gradcam_service/`: `uvicorn main:app --host 0.0.0.0 --port 8000 --reload`
2. `server/`: `npm run dev` (port `5000`)
3. `client/`: `npm start` (port `3000`)

## 10.3 Known Limitations (Post-Training / Grad-CAM Phase)

* **MobileNetV3 Grad-CAM unavailable** — weight file format mismatch (ONNX weights saved as `.pth`). Only prediction works via ONNX in Express.
* **Grad-CAM heatmaps are coarse** — target layers have low spatial resolution; small parasite structures may not be precisely localized. Documented as an inherent Grad-CAM limitation for fine-grained medical targets.
* **Render free tier memory** — 512MB may OOM with all models loaded; keep model set minimal.
* **Cold starts** — first Grad-CAM request after idle takes up to 60s.
* **`ultralytics` must be in `requirements.txt`** — otherwise YOLO Grad-CAM fails at runtime, not build time.