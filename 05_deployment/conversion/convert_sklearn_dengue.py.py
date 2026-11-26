import joblib
import onnx
import numpy as np
from pathlib import Path
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType as SklFloatTensorType
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxMlFloatTensorType

# ---------- CONFIG ----------
MODEL_DIR  = Path(r"D:/FYP_Documents/03_trained_models/dengue")
OUTPUT_DIR = Path(r"D:/FYP_Documents/05_deployment/converted_models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SKLEARN_MODELS = {
    'RandomForest':       'RandomForest_model.joblib',
    'XGBoost':            'XGBoost_model.joblib',
    'LightGBM':           'LightGBM_model.joblib',
    'LogisticRegression': 'LogisticRegression_model.joblib',
}

# Features the model was trained on (Result + is_synthetic dropped)
# Verify with: len(joblib.load('Custom_Shallow_NN_scaler.joblib').mean_)
N_FEATURES = 13
# ----------------------------


def convert_model(model_name: str, model_path: Path):
    print(f"\n--- Converting {model_name} ---")
    model = joblib.load(model_path)
    print(f"  Loaded type: {type(model)}")

    if model_name in ('XGBoost', 'LightGBM'):
        initial_type = [('float_input', OnnxMlFloatTensorType([None, N_FEATURES]))]
    else:
        initial_type = [('float_input', SklFloatTensorType([None, N_FEATURES]))]

    try:
        if model_name == 'XGBoost':
            booster = model.get_booster()
            original_names = booster.feature_names
            if original_names is not None:
                booster.feature_names = [f'f{i}' for i in range(len(original_names))]
            onnx_model = onnxmltools.convert_xgboost(
                model, initial_types=initial_type, target_opset=12
            )
            booster.feature_names = original_names

        elif model_name == 'LightGBM':
            onnx_model = onnxmltools.convert_lightgbm(
                model, initial_types=initial_type, target_opset=12
            )

        else:
            onnx_model = convert_sklearn(
                model, initial_types=initial_type, target_opset=12
            )

        output_path = OUTPUT_DIR / f"{model_name}_dengue.onnx"
        with open(output_path, "wb") as f:
            f.write(onnx_model.SerializeToString())
        print(f"✅ Saved: {output_path}")

    except Exception as e:
        print(f"❌ Failed {model_name}: {e}")


if __name__ == "__main__":
    for name, filename in SKLEARN_MODELS.items():
        path = MODEL_DIR / filename
        if path.exists():
            convert_model(name, path)
        else:
            print(f"⚠️ File not found: {path}")
    print("\n--- sklearn/XGB/LGBM conversions finished ---")