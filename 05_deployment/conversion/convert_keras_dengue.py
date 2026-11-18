import numpy as np
import tensorflow as tf
import tf2onnx
import joblib
from pathlib import Path

# ---------- CONFIG ----------
MODEL_DIR  = Path(r"D:/FYP_Documents/Project/03_trained_models/dengue")
OUTPUT_DIR = Path(r"D:/FYP_Documents/Project/05_deployment/converted_models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KERAS_MODEL_FILE  = 'Custom_Shallow_NN_model.keras'
SCALER_FILE       = 'Custom_Shallow_NN_scaler.joblib'
FEATURES_FILE     = 'Custom_Shallow_NN_features.joblib'
OUTPUT_NAME       = 'CustomModel_dengue.onnx'
# ----------------------------


# 1. Load artifacts
keras_model = tf.keras.models.load_model(MODEL_DIR / KERAS_MODEL_FILE)
scaler      = joblib.load(MODEL_DIR / SCALER_FILE)
features    = joblib.load(MODEL_DIR / FEATURES_FILE)

n_features = len(scaler.mean_)
print(f"Loaded scaler: {n_features} features")
print(f"Feature names: {features}")

if len(features) != n_features:
    raise ValueError(
        f"Feature list length ({len(features)}) != scaler length ({n_features})"
    )

# 2. Build a wrapper that applies scaler then predicts
mean  = scaler.mean_.astype(np.float32)
scale = scaler.scale_.astype(np.float32)

class ScalerWrappedModel(tf.keras.Model):
    def __init__(self, base, mean, scale):
        super().__init__()
        self.base_model = base
        self.mean  = tf.constant(mean,  dtype=tf.float32)
        self.scale = tf.constant(scale, dtype=tf.float32)

    def call(self, inputs):
        scaled = (inputs - self.mean) / self.scale
        return self.base_model(scaled)

wrapped = ScalerWrappedModel(keras_model, mean, scale)

# 3. Convert
input_signature = [tf.TensorSpec([None, n_features], tf.float32, name='float_input')]

onnx_model, _ = tf2onnx.convert.from_keras(
    wrapped,
    input_signature=input_signature,
    opset=13,
    output_path=str(OUTPUT_DIR / OUTPUT_NAME)
)

print(f"✅ Saved: {OUTPUT_DIR / OUTPUT_NAME}")

# 4. Quick verification
import onnxruntime as rt
sess = rt.InferenceSession(str(OUTPUT_DIR / OUTPUT_NAME))
input_name = sess.get_inputs()[0].name

test_raw = np.random.rand(1, n_features).astype(np.float32)
onnx_out = sess.run(None, {input_name: test_raw})[0]
keras_out = wrapped(test_raw).numpy()

print(f"ONNX output : {onnx_out.flatten()}")
print(f"Keras output: {keras_out.flatten()}")
print(f"Max diff    : {np.max(np.abs(onnx_out - keras_out)):.6f}")