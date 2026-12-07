# FYP — AI-Powered Malaria & Dengue Diagnostic App

## Quick links

- Datasets: `01_datasets/`
- Training code: `02_training_code/`
- Model weights: `03_trained_models/`
- Results & TOPSIS: `04_results/`
- Mobile conversion: `05_deployment/`
- App source: `06_app/`
- Documentation: `07_Documentation/`

## Model inventory

| Task   | Model         | Framework     | Version | Metric   |
| ------ | ------------- | ------------- | ------- | -------- |
| Dengue | Random Forest | sklearn 1.9.1 | ...     | Acc 0.74 |
| Dengue | XGBoost       | 3.4.1         | ...     | Acc 0.71 |
| ...    | ...           | ...           | ...     | ...      |

## Environment

- Laptop: Python 3.14.7, sklearn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0
- Colab: Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1+cu130

## Status

- [x] Dengue: 4 models trained, benchmarked
- [x] Malaria: 3 classification models + YOLO workaround trained
- [x] Feature importance analyzed (RF)
- [x] Model conversion to TFLite/ONNX
- [x] Latency measurement on device
- [x] TOPSIS ranking
- [x] App integration
- [x] Deployment (web app)
- [ ] Add Yolo Modal for multi-cell malaria detection
- [ ] Deployment (Mobile App)
