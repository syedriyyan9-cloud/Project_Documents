# FYP Project — Complete Handoff Document

**Project Title:** AI-Powered Malaria & Dengue Screening Application (Web + Mobile, Online + Offline)

**Purpose of this document:** Everything another AI needs to understand the full project — what was built, why, how, and what's left. Read top to bottom; each section maps to a chapter of the final FYP report.

---

## 1. Introduction

- **Background:** Malaria and dengue are major public health burdens in Pakistan and South Asia. Diagnosis via microscopy (malaria) and CBC interpretation (dengue) requires trained personnel and lab infrastructure that rural clinics often lack.
- **Problem statement:** No accessible, low-cost, offline-capable tool exists that (a) detects malaria from a blood smear image, (b) predicts dengue risk from CBC data (PDF/CSV/symptoms), and (c) works on low-end Android phones without internet.
- **Objectives:**
  1. Train and benchmark lightweight ML models for malaria (image) and dengue (tabular).
  2. Use TOPSIS multi-criteria decision analysis to select deployment-optimal models (accuracy vs. latency vs. size).
  3. Build a deployable web app (React + Express) with a cloud chatbot.
  4. Build an offline mobile app (React Native + Expo) with on-device inference.
  5. Validate with real-world data formats (varied CBC PDF layouts).
- **Scope:** Two diseases, two input modalities each (image / tabular / free text for chat). Not a clinical diagnostic device — a screening aid.
- **Report organization:** Standard FYP structure — Intro → Lit Review → SRS → Design → Implementation → Testing → Conclusion → References → Appendices.

---

## 2. Literature Review / Related Work

- **Malaria CNN literature:** Kaggle NIH dataset (27,558 images, Parasitized/Uninfected, balanced). Published CNNs reach 90–97% accuracy; 2-layer CNNs reported \~90.8% on this dataset. Transfer-learned ResNet18 reaches \~97%.
- **Dengue CBC literature:** Bangladesh CBC dataset (\~1,500 rows, later expanded to 7,000 with SMOTE synthesis). Published Random Forest \~84.5%, XGBoost \~81%.
- **Deployment literature:** TFLite is the standard for mobile inference; ONNX Runtime for cross-platform tabular models. LiteRT benchmark tool is Google's official on-device latency measurement.
- **Gap identified:** Existing work reports accuracy only; almost none evaluate **deployment feasibility** (phone latency, model size) or **real-world input formats** (varied CBC PDFs).
- **Contribution:** A full pipeline from raw data → trained models → TOPSIS ranking → deployed web + offline mobile apps, with real device latency measurements.

---

## 3. Requirement Analysis & Specification (SRS)

**Functional requirements:**

- FR1: User uploads malaria blood smear image → app returns Parasitized/Uninfected + confidence.
- FR2: User uploads CBC report (PDF or CSV) → app extracts 13 features → returns dengue positive/negative/inconclusive + probability.
- FR3: User chats with a medical-info assistant (no diagnosis).
- FR4: Web app works online; mobile app works fully offline after model download.
- FR5: System handles multiple CBC PDF layouts (single-result and multi-result with historical columns).

**Non-functional requirements:**

- NFR1: Mobile inference < 50 ms per prediction on a low-end Android (Redmi 9C).
- NFR2: Model size < 20 MB per model for mobile bundling.
- NFR3: Offline operation — no network required for prediction on mobile.
- NFR4: Web response < 2 s (excluding Render cold start).

**User personas:**

- Rural health worker (mobile, offline, image + CBC upload).
- Lab technician (web, bulk CBC processing).
- Patient (chatbot for symptom guidance).

**Key use cases:** Upload image → predict; upload PDF → predict; chat query; view confidence; (future) save history.

---

## 4. System Design & Architecture

**High-level architecture:**

- **Training pipeline (offline):** Kaggle datasets → preprocessing (split → SMOTE for dengue, ImageFolder for malaria) → model training (scikit-learn/XGBoost/LightGBM/Keras for dengue; PyTorch 2-layer CNN + MobileNetV3 + ShuffleNetV2 + YOLO11n for malaria) → metrics to Excel → TOPSIS ranking → model selection.
- **Web app (online):** React frontend → Express backend → ONNX Runtime (dengue) / ONNX Runtime (malaria, converted from TFLite) → Groq API (chatbot) → response.
- **Mobile app (offline):** React Native + Expo → `react-native-fast-tflite` (malaria) / `onnxruntime-react-native` (dengue) / `llama.rn` (chatbot, planned) → on-device inference → no network.

**UML diagrams to include in report:**

- Use case: Actor (user) → upload image / upload PDF / chat.
- Sequence: Frontend → API → preprocess → model → response.
- Class: Model loader, Preprocessor, Predictor, Result.
- Activity: Upload → validate → extract → predict → display.

**Database schema (planned / minimal):** Users (id, email), Predictions (id, user_id, task, input_summary, label, confidence, created_at). Not yet implemented — currently stateless API.

**UI wireframes:** Three-tab mobile layout (Dengue, Malaria, Chat); web single-page with three cards (DengueUpload, MalariaUpload, Chatbot).

---

## 5. Implementation

**Development environment:**

- **Laptop:** Windows, Python 3.14.7, venv, Node.js, Android platform-tools (ADB).
- **Training:** Google Colab (free T4 GPU), PyTorch 2.14.1+cu130, torchvision 0.29.1, Ultralytics 8.4.202.
- **Dengue training:** scikit-learn 1.9.1, imbalanced-learn 0.14.2, xgboost 3.4.1, lightgbm 4.7.0.

**Datasets:**

- Malaria: Kaggle NIH cell images (27,558). Split 80/20 stratified → 22,046 train / 5,512 val. YOLO-format variant also generated (full-image boxes).
- Dengue: Bangladesh CBC dataset (7,000 rows after SMOTE). Target: `Result` (positive/negative). **Only 13 features used** (dropped Monocytes, RDW-CV, MPV, PDW, PCT because real PDFs don't contain them).

**Dengue training workflow:**

1. Load CSV, strip column names, encode Gender (Male=1/Female=0), encode Result (positive=1/negative=0).
2. Drop `is_synthetic` + 5 unavailable columns.
3. `train_test_split(80/20, stratify, seed=42)`.
4. SMOTE applied **only to training set** (833→833 per class); test set untouched (209/96).
5. Train 5 models: RandomForest, XGBoost, LightGBM, LogisticRegression (Pipeline with StandardScaler), Custom_Shallow_NN (Keras: Dense 32→16→1, sigmoid, early stopping, 5-fold CV).
6. Metrics → Excel per model.

**Malaria training workflow:**

1. Build ImageFolder dataset (train/val/Parasitized/Uninfected) — 22,046 / 5,512 images.
2. Train TwoLayerCNN (Conv 3→32, pool, Conv 32→64, pool, FC 16384→128, FC 128→2) on 64×64 inputs, mean/std=0.5.
3. Train MobileNetV3-Large and ShuffleNetV2-x1.0 via transfer learning on 224×224 ImageNet-normalized inputs (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]).
4. YOLO11n trained on full-image-box labels (mAP not comparable to classification — documented as limitation).
5. Metrics → Excel per model.

**Model conversion:**

- Dengue `.joblib` → `.onnx`:
  - sklearn/XGBoost/LightGBM via `onnxmltools` with `zipmap=False` (critical — default zipmap breaks Node.js).
  - LogisticRegression Pipeline via `skl2onnx` with `options={"zipmap": False}`.
  - Custom_Shallow_NN `.keras` → ONNX via `tf2onnx` with a **scaler wrapper** (bakes StandardScaler into the graph so ONNX accepts raw features).
- Malaria `.pth` → `.tflite` via `ai-edge-torch` (three models converted; then re-converted to `.onnx` via `tf2onnx` because TFJS native build failed on Windows).

**TOPSIS methodology:**

- Criteria: Accuracy (35%), F1 (25%), AUC (15%), Latency (15%), Size (10%). Benefit criteria: Accuracy, F1, AUC. Cost criteria: Latency, Size.
- Vector normalization → weighted matrix → ideal best/worst → closeness coefficient.
- **Dengue TOPSIS result:** Custom_Shallow_NN rank 1 (0.875) — but **deployed LightGBM** as justified override (accuracy 0.903 vs 0.822, size/latency differences negligible).
- **Malaria TOPSIS result:** TwoLayerCNN rank 1 (0.879) — deployed as-is.

**Web backend (Express):**

- `POST /api/predict/dengue` — accepts PDF via multer. Pipeline: PDF → `pdfjs-dist` text extraction with coordinates → table-aware column detection (identifies Result/Reference/Unit/date columns) → picks latest date column for multi-result reports → maps 13 features → scale factors ×1000 for Platelets and WBC → ONNX inference → label (positive/inconclusive/negative bands 0.65/0.35).
- Model switch via `ACTIVE_MODEL` constant — 5 Dengue models available in `MODELS` object with per-model `parseProbability`.
- `POST /api/predict/malaria` — accepts image via multer + sharp resize → NCHW float32 tensor → ONNX inference → softmax → Parasitized/Uninfected. Model switch via `ACTIVE_MODEL`.
- `POST /api/chat` — Groq API (`llama-3.1-8b-instant` → replaced with `openai/gpt-oss-20b` due to deprecation) with medical-assistant system prompt forbidding diagnosis.

**Key backend files:**

- `server/index.js` — Express app, mounts dengue/malaria/chatbot routers.
- `server/routes/dengue.js` — dual-model toggle, PDF parsing, ONNX inference.
- `server/routes/malaria.js` — dual-model toggle, image preprocessing, ONNX inference.
- `server/routes/chatbot.js` — Groq/OpenAI client.
- `server/utils/pdfTableExtractor.js` — the most complex file. Extracts text with x/y coordinates, groups into rows, detects header row, merges two-line headers (test ID + date on separate lines), selects latest date column for multi-result reports, falls back to rightmost numeric for single-result reports.

**Web frontend (React):**

- `client/src/api.js` — axios wrapper for the three endpoints.
- `client/src/components/DengueUpload.jsx`, `MalariaUpload.jsx`, `Chatbot.jsx` — three cards with file pickers, result display, chat UI.
- `client/src/App.js` — mounts all three.

**Mobile app (React Native + Expo):**

- Built with `create-expo-app` (blank-typescript template) + `expo prebuild` for native Android project.
- **EAS Build** used (cloud build) — APK installed via `adb install`.
- Metro connected via `adb reverse tcp:8081 tcp:8081` (Wi-Fi blocked).
- Libraries installed: `expo-image-picker`, `react-native-fast-tflite`, `react-native-nitro-modules`, `onnxruntime-react-native`, `llama.rn` (planned).
- Tab navigation with `@react-navigation/bottom-tabs` (Dengue / Malaria / Chat).
- `App.tsx` contains the three-tab structure; screen files live in `src/screens/`.

**Real-world PDF handling (critical implementation detail):**

- CBC PDFs come in two flavors:
  1. **Single-result:** header `TESTS | REFERENCE RANGES | UNITS | <date>`, data rows `Test | range | unit | result`. Date may be on the same line as headers.
  2. **Multi-result:** header has 4 columns labeled with patient test-number + date on two lines (e.g., `680478-10-02` / `10 Feb 2025 16:30`), data rows contain 4 historical values. **Must pick the latest date column**, not the first or reference column.
- Implementation: `pdfTableExtractor.js` detects all date-like strings in the header block, parses them with a tolerant date parser (handles `19 Nov 26` → 2026), picks max timestamp, matches each row's numeric values to that column by nearest x-coordinate (±30 px).
- Fallback: if no date column detected (single-result format where date may split across items), uses rightmost numeric value per row — correct for that format.

**Deployment:**

- Web backend → **Render** (free tier, cold start 30–60 s after 15 min idle). Vercel was ruled out because `onnxruntime-node` native binaries don't load in serverless.
- Web frontend → **Vercel** (static React build).
- Mobile → **EAS Build** (cloud) producing installable APK.

---

## 6. Testing & Evaluation

**Dengue metrics (after 13-feature retrain):**

| **Model**          | **Accuracy** | **F1**    | **AUC**   | **Latency (ms)** | **Size (MB)** |
| :----------------- | :----------- | :-------- | :-------- | :--------------- | :------------ |
| Custom_Shallow_NN  | 0.822        | 0.874     | 0.871     | 0.088            | 0.007         |
| LightGBM           | **0.903**    | **0.932** | **0.956** | 0.151            | 0.368         |
| LogisticRegression | 0.723        | 0.824     | 0.605     | 0.104            | 0.001         |
| XGBoost            | 0.851        | 0.900     | 0.925     | 0.288            | 0.155         |
| RandomForest       | 0.894        | 0.927     | 0.968     | 0.167            | 4.333         |

**Malaria metrics:**

| **Model**    | **Accuracy** | **F1**    | **AUC**   | **Latency on Redmi 9C (ms)** | **Size (MB)** |
| :----------- | :----------- | :-------- | :-------- | :--------------------------- | :------------ |
| TwoLayerCNN  | **0.959**    | **0.960** | **0.990** | **3.0**                      | 8.08          |
| ShuffleNetV2 | 0.954        | 0.955     | 0.988     | 20.3                         | 4.91          |
| MobileNetV3  | 0.946        | 0.947     | 0.985     | 32.3                         | 16.14         |

**YOLO11n:** mAP50 = 0.988, mAP50-95 = 0.988 — but labels were full-image boxes, so metrics are degenerate. Excluded from TOPSIS; documented as an exploratory appendix.

**Feature importance (RandomForest, dengue):** RDW-CV (0.087), Total Platelet Count (0.082), MCH (0.072) top three — aligns with clinical literature on dengue CBC markers. No leakage detected.

**Real-device latency methodology:** LiteRT `benchmark_model` APK installed via ADB on Redmi 9C (32-bit `armeabi-v7a` — required `android_arm` build, not `aarch64`). `--num_threads=4 --num_runs=50`. Read `Inference (avg)` from `adb logcat` (or `findstr "Inference timings"` on Windows). Cold start excluded.

**PDF parsing validation:** Tested against real multi-result and single-result CBC PDFs. Multi-result correctly picks latest date column; single-result falls back to rightmost numeric. Extracted features match manual reading of the PDF.

**App validation:** Web app deployed and tested on Render + Vercel; mobile app built via EAS and installed on Redmi 9C via ADB; tabs functional; Malaria model loading confirmed (tensor counts shown).

**Usability / limitations found:**

- Mobile dev workflow on Wi-Fi-blocked networks requires `adb reverse`.
- `pdfjs-dist` v6 changed API (`destroy()` moved to loading task) — fixed.
- `onnxruntime-node` fails on Vercel — Render used instead.
- TFJS native binding fails on Windows Node 26 — switched to ONNX for malaria.
- `react-native-fast-tflite` v3 requires second argument (`[]`) to `loadTensorflowModel`.

---

## 7. Conclusion & Future Work

**Achievements vs. objectives:**

- ✅ Trained and benchmarked 5 dengue + 4 malaria models (including YOLO exploratory).
- ✅ TOPSIS ranking produced with justified override (LightGBM over Custom_Shallow_NN).
- ✅ Deployed web app (Render + Vercel) with PDF/image/chat functionality.
- ✅ Built offline-capable mobile app shell with TFLite/ONNX on-device inference (Phase 1+2; full ML wiring in progress).
- ✅ Handled real-world PDF layouts (multi-result historical columns, varied headers).

**Limitations:**

- Dengue models trained on 13 features; 5 were imputed in the original 18-feature version, so the 13-feature retrain is the honest deployment model.
- Malaria validated only on Kaggle-distribution val set, not external sources (Zenodo/BioImage Archive suggested for future validation).
- YOLO metrics not comparable to classification metrics (full-image box workaround).
- Render free tier cold starts (30–60 s).
- Chatbot requires internet on web; offline mobile chatbot needs bundled GGUF (planned, not shipped).
- Mobile app in development-build mode requires USB connection + Metro; standalone offline APK build is the remaining step.

**Lessons learned:**

- TOPSIS with vector normalization can be distorted by extreme outliers (0.007 MB vs 4.3 MB) — manual override with justification is valid.
- Model family affects probability calibration: tree ensembles are conservative, NNs/LR overconfident on ambiguous inputs.
- PDF table extraction is the hardest real-world problem — coordinate-based parsing beats regex.
- Native module builds on Windows are the biggest friction point for mobile ML.

**Future enhancements:**

- Retrain malaria models on external datasets to validate generalization.
- Bundle quantized LLM (TinyLlama/Phi-3) for fully offline chatbot on mobile.
- Add user accounts + prediction history (MongoDB).
- Convert YOLO to proper object detection with real bounding-box annotations.
- Add temperature/Platt scaling to calibrate NN probabilities.
- Build a single offline APK via `./gradlew assembleRelease` or EAS `preview` profile.

---

## Back Section

**References (IEEE format — key sources):**

- Kaggle NIH Malaria Dataset. (n.d.). _Malaria Cell Images Dataset_.
- Bangladesh Dengue CBC Dataset. (n.d.). _Dengue Training Data_.
- Ultralytics. (2024). _YOLO11 Documentation_.
- Google. (2024). _LiteRT (TensorFlow Lite) Benchmark Tool_.
- ONNX Runtime. (2024). _ONNX Runtime Node.js API_.
- Groq. (2026). _Groq API Documentation_.
- scikit-learn developers. (2024). _scikit-learn User Guide_.
- ONNX. (2024). _sklearn-onnx and onnxmltools Documentation_.
- Expo. (2024). _EAS Build Documentation_.
- React Navigation. (2024). _Bottom Tabs Navigator_.

**Appendices:**

- Appendix A: User manual (how to upload PDF/image, read results, use chatbot).
- Appendix B: Installation guide (backend `npm install && npm run dev`; frontend `npm start`; mobile `eas build` + `adb install`).
- Appendix C: Sample datasets (Kaggle links, Dengue CSV schema, PDF samples used).
- Appendix D: Extra diagrams (training curves, confusion matrices, TOPSIS input matrices).
- Appendix E: `versions.txt` (all package versions per environment).
- Appendix F: TOPSIS input/output tables (`dengue_topsis.xlsx`, `malaria_topsis.xlsx`).
- Appendix G: Feature importance chart (RandomForest dengue).
- Appendix H: Screenshots (web app three cards, mobile three tabs, Postman responses).

---

**End of handoff document.** Another AI reading this should understand: the project is a complete ML-to-deployment pipeline for two diseases, with a working web app and a mobile app in late-stage development, all decisions documented with justifications and real measurements.
