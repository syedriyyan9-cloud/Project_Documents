# 8. Model Training — Extended Documentation (Augmented Malaria Pipeline)

## 8.1 Dataset Preparation and Splitting

- **Source dataset:** Kaggle NIH Malaria Cell Images — 27,558 images, two classes (`Parasitized`, `Uninfected`), originally balanced (roughly 13,779 per class). Images are 2D blood-smear microscopy crops.
- **Split:** The original dataset was split into train / val / test at **80 / 10 / 10** using `split-folders` with `seed=42` for reproducibility:

```python
splitfolders.ratio(input_folder, output=output_folder, seed=42, ratio=(0.8, 0.1, 0.1))
```

| Split | Approx. images | Approx. per class |
| :--- | :---: | :---: |
| **Train** | ~22,046 | ~11,023 |
| **Val** | ~2,756 | ~1,378 |
| **Test** | ~2,756 | ~1,378 |

- **Rule enforced:** Augmentation was applied **only** to the training split. Validation and test sets remain original images so that evaluation reflects true generalization and is not contaminated by synthetic samples.

---

## 8.2 Offline Augmentation to >100k Training Images

To address the relatively small training set and improve robustness, the training split was expanded offline using Keras `ImageDataGenerator` (TensorFlow) and saved to disk as new PNG files. This gives a fixed, auditable dataset (rather than on-the-fly augmentation, whose per-epoch sample count cannot be precisely controlled).

### Augmentation configuration applied to each original training image:

| Transform | Parameter | Value |
| :--- | :--- | :--- |
| Rotation | `rotation_range` | 20° |
| Width shift | `width_shift_range` | 0.1 |
| Height shift | `height_shift_range` | 0.1 |
| Horizontal flip | `horizontal_flip` | `True` |
| Vertical flip | `vertical_flip` | `True` |
| Zoom | `zoom_range` | 0.1 |
| Fill mode | `fill_mode` | `nearest` |

- **Generation strategy:** Each original training image was augmented $N$ times (`AUG_PER_IMAGE`), producing $N$ distinct augmented copies per source image. Each copy passes through the full augmentation pipeline simultaneously (a random combination of rotation, shift, flip, zoom), not a single transform.
- **Augmented count:** With ~22,046 training originals and `AUG_PER_IMAGE = 3`, the augmented set contributes ~66,138 new images, bringing the total training set to **~88,000 images** (the figure used in the training scripts below). Setting `AUG_PER_IMAGE = 4` would push it past 100,000.

### Final dataset layout used for all classification models:

```text
malaria_final/
├── train/
│   ├── Parasitized/   (~44,000 with augmentation)
│   └── Uninfected/    (~44,000 with augmentation)
├── val/
│   ├── Parasitized/   (~1,378 original)
│   └── Uninfected/    (~1,378 original)
└── test/
    ├── Parasitized/   (~1,378 original)
    └── Uninfected/    (~1,378 original)
```

---

## 8.3 Why Different Training Approaches Were Used

The four model families were trained with different strategies because their architecture, parameter count, and pretraining status differ. The guiding principles were:

1. If a model has a large ImageNet-pretrained backbone, freeze the backbone first and train only the classification head, then unfreeze the last block(s) and fine-tune with a low learning rate. This preserves pretrained features and prevents catastrophic forgetting on a relatively small medical dataset.
2. If a model is small and lightweight, direct fine-tuning with a low learning rate is sufficient and simpler.
3. If a model is trained from scratch (no pretrained weights), there is no backbone to freeze; the two-phase split is used only to keep the total epoch budget and CSV logging structure consistent with the other models.
4. Input resolution and normalization follow each model's official pretrained preprocessing so that ImageNet weights match the input distribution.

This is why **MobileNetV3** and **ShuffleNetV2** use two-phase training, **YOLOv11n-cls** uses single-phase fine-tuning, and the **custom CNN** uses a two-phase-from-scratch schedule.

---

## 8.4 MobileNetV3-Large

- **Framework:** TensorFlow/Keras (`tensorflow.keras.applications.MobileNetV3Large`).
- **Why this model:** MobileNetV3-Large is a standard lightweight ImageNet-pretrained classifier (~4.3M parameters after the 2-class head), a common baseline for on-device malaria screening. Its `preprocess_input` is mandatory when using ImageNet weights.

### Hyperparameters

| Parameter | Value | Reason |
| :--- | :--- | :--- |
| Input size | 224×224 | MobileNetV3 standard ImageNet input |
| Batch size | 32 | Fits T4 16GB VRAM comfortably; can go to 64 if needed |
| Phase 1 epochs | 10 | Train head only; enough for the new 2-class head to converge |
| Phase 2 epochs | 20 | Fine-tune last 30 backbone layers |
| Phase 1 LR | `1e-3` | Standard Adam LR for a fresh head |
| Phase 2 LR | `1e-5` | Low LR for fine-tuning pretrained weights |
| Backbone frozen (Phase 1) | Yes | Preserve ImageNet features |
| Unfrozen layers (Phase 2) | Last 30 | Enough capacity to adapt, not enough to destroy features |
| Preprocessing | `mobilenet_v3.preprocess_input` | Required for ImageNet weights |
| Loss | Categorical crossentropy | 2-class classification |
| Optimizer | Adam | Standard for transfer learning |

- **Phase 1 logic:** `base_model.trainable = False`, only the new head (`GlobalAveragePooling2D → Dense(128, relu) → Dropout(0.3) → Dense(2, softmax)`) is trained. This prevents random head gradients from corrupting the pretrained backbone.
- **Phase 2 logic:** Unfreeze the last 30 layers of the backbone, recompile with `lr=1e-5`, and fine-tune for 20 epochs with early stopping (`patience=5`, monitor `val_loss`) and best-checkpoint saving (`monitor=val_accuracy`).
- **Metrics recorded:** Per-epoch loss, accuracy, `val_loss`, `val_accuracy`, plus CPU RAM (`psutil` process RSS) and GPU VRAM (`nvidia-smi --query-gpu=memory.used`). Saved to CSV via `CSVLogger` with a custom `MemoryUsageCallback`. Final test metrics: confusion matrix, classification report (per-class precision/recall/F1), and a one-row summary CSV.
- **Artifacts:** `FYP_Colab_Output/mobilenetv3/` — `best_head.h5`, `best_finetuned.h5`, `mobilenetv3_final.h5`; `FYP_Colab_Output/logs/` — phase CSVs, confusion matrix, classification report, summary.

---

## 8.5 ShuffleNetV2 (x1.0)

- **Framework:** PyTorch/torchvision (`torchvision.models.shufflenet_v2_x1_0`, `weights="IMAGENET1K_V1"`).
- **Why this model:** ShuffleNetV2 x1.0 is a very lightweight ImageNet-pretrained classifier (~2.3M parameters), roughly half of MobileNetV3-Large, making it an attractive candidate for low-end mobile deployment. It is included to compare accuracy-vs-size trade-offs.

### Hyperparameters

| Parameter | Value | Reason |
| :--- | :--- | :--- |
| Input size | 224×224 | Standard ImageNet input |
| Batch size | 32 | T4-friendly |
| Phase 1 epochs | 10 | Train `fc` head only |
| Phase 2 epochs | 20 | Fine-tune last stage |
| Phase 1 LR | `1e-3` | Fresh head |
| Phase 2 LR | `1e-4` | Low LR for fine-tuning (ShuffleNetV2 typically uses `1e-4`–`1e-5`) |
| Phase 1 trainable | `fc` only (~2,050 params) | Freeze entire backbone |
| Phase 2 unfrozen | `stage4` + `conv5` + `fc` | Unfreeze last stage only; ShuffleNetV2 has few layers and unfreezing all destroys features |
| Normalization | ImageNet mean/std (`[0.485,0.456,0.406]` / `[0.229,0.224,0.225]`) | Required for `IMAGENET1K_V1` weights |
| Loss | `CrossEntropyLoss` | 2-class classification |
| Optimizer | Adam | Standard |

- **Why not use `preprocess_input`:** `torchvision` weights expect standard ImageNet normalization, not Keras's MobileNetV3 preprocessing. Using the wrong normalization would break convergence.
- **Phase 2 unfreeze rationale:** Only `stage4`, `conv5`, and `fc` are unfrozen. The trainable count is checked with an `assert trainable_p2 > 100_000` to catch silent unfreeze failures (this was added after an earlier run where an incorrect layer-name match left only 2,050 trainable params and training finished in ~1 minute with no learning).
- **Metrics recorded:** The same `fit_with_logging` helper used for MobileNetV3, adapted to PyTorch. Per-epoch CSV columns: `epoch`, `train_loss`, `train_acc`, `val_loss`, `val_acc`, `cpu_ram_gb`, `gpu_mem_mb`, `time_sec`. Best model saved via `torch.save(model.state_dict(), ...)` whenever `val_acc` improves. Final test evaluation produces confusion matrix, classification report, and a one-row summary.
- **Artifacts:** `FYP_Colab_Output/shufflenetv2/` — `best_head.pth`, `best_finetuned.pth`, `shufflenetv2_final.pth`; `FYP_Colab_Output/logs/` — phase CSVs, confusion matrix, classification report, summary.

---

## 8.6 Custom Two-Layer CNN (from scratch)

- **Framework:** PyTorch (`nn.Module`).
- **Why this model:** A small from-scratch CNN serves as a baseline that does not rely on ImageNet pretraining. It tests whether a simple architecture can match transfer-learned models on this dataset, and it is the cheapest model to train and deploy.

### Original architecture (from the project code):

```text
Conv2d(3→32, k=3, p=1) → ReLU → MaxPool(2)
Conv2d(32→64, k=3, p=1) → ReLU → MaxPool(2)
Flatten → Linear(64*16*16 → 128) → ReLU → Dropout(0.3) → Linear(128 → 2)
```

- **Training input size decision:** The original code used 64×64 inputs. For a fair comparison with MobileNetV3 and ShuffleNetV2 (both 224×224), the input was raised to 224×224. However, at 224×224 the original `fc1` (`64*56*56 → 128`) contains ~25.7M parameters — 6× larger than MobileNetV3 — making training extremely slow on a T4 and risking VRAM limits.
- **Final architecture used (faster variant):** An `AdaptiveAvgPool2d((4,4))` was inserted after the second pooling layer, and `fc1` was changed to `Linear(64*4*4 → 128)` (~131K parameters). Total model parameters dropped from ~25.8M to ~28K, making each epoch ~100× faster on the fully-connected layer while preserving the two-conv architecture. Input size was set to 128×128 to further reduce compute within the Colab 2-hour session limit.

### Hyperparameters

| Parameter | Value | Reason |
| :--- | :--- | :--- |
| Input size | 128×128 | Fits 30 epochs in ~2h Colab T4; original 64×64 too small for fair comparison, 224×224 too slow with this head |
| Batch size | 32 | Same as other models |
| Phase 1 epochs | 10 | From-scratch training, but two-phase split kept for log-structure consistency |
| Phase 2 epochs | 20 | Continue training with lower LR |
| Phase 1 LR | `1e-3` | Standard Adam LR |
| Phase 2 LR | `1e-4` | Lower LR for continued training |
| Normalization | `mean/std = 0.5` | Free choice — no pretrained weights, so ImageNet stats are unnecessary |
| Loss | `CrossEntropyLoss` | 2-class classification |
| Optimizer | Adam | Standard |
| Online augmentation | None | Training set is already offline-augmented to 88k; adding online flip/rotation would double augmentation |
| Pooling | `AdaptiveAvgPool2d((4,4))` before `fc1` | Decouples FC input size from image size; cuts FC params from 25.7M to 131K |

- **Why two phases despite "from scratch":** A from-scratch CNN has no pretrained backbone to freeze. The two-phase split (10 + 20 epochs) is used only to keep total epochs = 30, matching MobileNetV3/ShuffleNetV2, and to keep the CSV log structure identical. The second phase simply continues training from the Phase 1 best checkpoint with a lower LR.
- **Metrics recorded:** Identical `fit_with_logging` helper. Per-epoch CSV with loss/accuracy/val/CPU/GPU/time; best model saved per phase; test-set confusion matrix + classification report; Excel workbook (`custom_cnn_all_metrics.xlsx`) with 5 sheets (`Summary`, `ConfusionMatrix`, `ClassificationReport`, `Phase1_History`, `Phase2_History`).
- **Artifacts:** `FYP_Colab_Output/custom_cnn/` — `best_phase1.pth`, `best_finetuned.pth`, `custom_cnn_final.pth`; `FYP_Colab_Output/logs/` — phase CSVs, confusion matrix, classification report, summary, Excel workbook.

---

## 8.7 YOLOv11n-cls and YOLOv8n-cls

- **Framework:** Ultralytics (`ultralytics` package), model names `yolo11n-cls.pt` and `yolov8n-cls.pt`.
- **Why classification (`-cls`) rather than detection:** The malaria task is image-level classification (`Parasitized` vs `Uninfected`), not bounding-box detection. The `-cls` variants are Ultralytics' dedicated image-classification models. Using detection (`-det`) would require bounding-box annotations that the NIH dataset does not provide.
- **Dataset format:** Ultralytics classification expects the same directory-based structure as the other classifiers (`train/`, `val/`, `test/` with class subfolders). No conversion is needed — the existing `malaria_final` folder was reused (renamed to `malaria_yolo` and zipped for Drive upload).
- **Why single-phase training (no freeze/fine-tune split):** YOLOv11n-cls is very small (~1.6M parameters) and ImageNet-pretrained with a single classification head. There is no large backbone that needs freezing; direct fine-tuning of all layers with a low LR is standard for Ultralytics classification models and avoids unnecessary complexity. The same logic applies to YOLOv8n-cls.

### Hyperparameters

| Parameter | Value | Reason |
| :--- | :--- | :--- |
| Model | `yolo11n-cls.pt` / `yolov8n-cls.pt` | ImageNet-pretrained nano classification models |
| Input size | 224×224 | Standard |
| Batch size | 32 | T4-friendly |
| Epochs | 30 | Single-phase direct fine-tuning |
| Optimizer | `AdamW` | Ultralytics default recommendation for fine-tuning |
| Initial LR (`lr0`) | `0.001` | Low LR for pretrained weights |
| Early stopping patience | 10 | Stop if val metric plateaus |
| Pretrained | `True` | Use ImageNet weights |
| Data | `malaria_yolo` directory | Same train/val/test class-folder structure |

### Training invocation:

```python
model = YOLO("yolo11n-cls.pt")
model.train(
    data=DATA_DIR, epochs=30, imgsz=224, batch=32, device=0,
    project=f"{DRIVE_OUT}/yolo11n_cls", name="train",
    exist_ok=True, pretrained=True, optimizer="AdamW",
    lr0=0.001, patience=10, save=True, plots=True,
)
```

### Metrics and artifact recording:

- Ultralytics writes training results, confusion matrix, and plots into `project/name/` (`FYP_Colab_Output/yolo11n_cls/train/`), with best and last weights at `weights/best.pt` and `weights/last.pt`.
- Because Ultralytics does not natively log per-epoch CPU/GPU memory, a background monitor thread was started before training: it samples `nvidia-smi --query-gpu=memory.used` and `psutil` process RSS every 10 seconds and writes `timestamp`, `cpu_ram_gb`, `gpu_mem_mb` to `colab_metrics.csv`.
- Test-set evaluation is done separately by loading `weights/best.pt`, iterating over each class subfolder of `test/` (Ultralytics `predict` does not recurse into class subfolders automatically), collecting `y_true` from the folder name and `y_pred` from `r.probs.top1`, then computing a 2×2 confusion matrix and per-class classification report (saved as CSV).
- A one-row `summary.csv` records `total_params`, `test_accuracy`, macro precision/recall/F1, epochs, batch size, and input size.

- **Known issue encountered:** `model.predict(source=test_dir)` raised `FileNotFoundError: No images found` because Ultralytics does not traverse class subfolders during `predict`; the fix is to iterate over each class folder separately or use `model.val(data=test_root)` for a quick accuracy check.
- **Artifacts:** `FYP_Colab_Output/yolo11n_cls/` and `FYP_Colab_Output/yolo8n_cls/` — `train/weights/best.pt`, `train/weights/last.pt`, Ultralytics plots and results, `colab_metrics.csv`, `confusion_matrix.csv`, `classification_report.csv`, `summary.csv`.

---

## 8.8 Common Metric-Logging Design Across All Models

To keep results comparable and report-ready, all models follow the same logging contract:

| Artifact | Contents |
| :--- | :--- |
| `phase1.csv` / `phase2.csv` (Keras/PyTorch) or `colab_metrics.csv` (YOLO) | Per-epoch loss, accuracy, `val_loss`, `val_accuracy`, `cpu_ram_gb`, `gpu_mem_mb`, `time_sec` |
| `confusion_matrix.csv` | 2×2 matrix on the test split |
| `classification_report.csv` | Per-class precision, recall, F1, support; macro and weighted averages |
| `summary.csv` | One row: model name, total params, test accuracy, macro/weighted P/R/F1, train/val/test counts, epochs, batch size |
| Model weights | Best checkpoint(s) per phase plus final model |

- **Why test-set evaluation is always post-hoc:** Keras/PyTorch epoch metrics track `val_loss`/`val_accuracy` only. Confusion matrix and per-class precision/recall/F1 are computed once after training on the untouched `test/` split, because they are evaluation artifacts, not training-time metrics, and computing them per epoch would add a full extra forward pass per epoch (expensive on 88k images).
- **Why memory metrics are recorded per epoch:** The FYP report needs GPU/VRAM and CPU RAM evidence for the deployment-feasibility argument. For Keras, a `MemoryUsageCallback` writes `cpu_ram_gb` (process RSS via `psutil`) and `gpu_mem_mb` (`nvidia-smi`) into the CSV via `CSVLogger`. For PyTorch, the same is done inside `fit_with_logging`. For YOLO, a background thread samples every 10 seconds since Ultralytics has no epoch callback.

---

## 8.9 Summary Table of Hyperparameters

| Model | Framework | Input | Batch | Phase 1 | Phase 2 | LR (P1 → P2) | Normalization | Pretrained |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| **MobileNetV3-Large** | Keras | 224×224 | 32 | 10 (head) | 20 (last 30 layers) | `1e-3 → 1e-5` | `mobilenet_v3.preprocess_input` | ImageNet |
| **ShuffleNetV2 x1.0** | PyTorch | 224×224 | 32 | 10 (`fc`) | 20 (`stage4+conv5+fc`) | `1e-3 → 1e-4` | ImageNet mean/std | ImageNet |
| **TwoLayerCNN** | PyTorch | 128×128 | 32 | 10 | 20 | `1e-3 → 1e-4` | `mean/std = 0.5` | None (scratch) |
| **YOLOv11n-cls** | Ultralytics | 224×224 | 32 | 30 (single phase) | — | `1e-3` (AdamW) | Ultralytics internal | ImageNet |
| **YOLOv8n-cls** | Ultralytics | 224×224 | 32 | 30 (single phase) | — | `1e-3` (AdamW) | Ultralytics internal | ImageNet |

---

## 8.10 Dataset Paths and Colab Session Notes

- The dataset zip (`malaria_final.zip`) is uploaded to Google Drive and unzipped to Colab local disk (`/content/malaria_final`) for faster I/O than reading from Drive mount. The zip contains a nested `malaria_final/` folder, so the actual path is `/content/malaria_final/malaria_final/...`; the unzip cell auto-detects this.
- All model weights and CSVs are saved to `/content/drive/MyDrive/FYP_Colab_Output/` so they persist across Colab session restarts. Colab local disk is ephemeral.
- Colab free tier provides a T4 GPU (16GB VRAM) and sessions are time-limited (~2 hours of active GPU use), which motivated the 128×128 + adaptive-pooling change for the custom CNN.