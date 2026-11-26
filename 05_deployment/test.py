# # import onnxruntime as rt

# # sess = rt.InferenceSession(r"D:/FYP_Documents/05_deployment/converted_models/LightGBM_dengue.onnx")
# # inp = sess.get_inputs()[0]
# # print("Input shape:", inp.shape)   # expect ['unk__X', 13]
# # print("Output names:", sess.get_outputs())



# # import joblib
# # import numpy as np

# # model = joblib.load(r"D:/FYP_Documents/03_trained_models/dengue/LightGBM_model.joblib")
# # features = joblib.load(r"D:/FYP_Documents/03_trained_models/dengue/Custom_Shallow_NN_features.joblib")
# # print("Trained on features:", features)

# # x = np.array([[1, 21, 13, 40, 20, 1, 4.5, 38, 75, 27, 30, 150000, 4000]])
# # print("LightGBM .joblib predict:", model.predict(x))
# # print("LightGBM .joblib proba:  ", model.predict_proba(x))



# # import onnxruntime as rt
# # import numpy as np

# # sess = rt.InferenceSession(r"D:/FYP_Documents/05_deployment/converted_models/CustomModel_dengue.onnx")
# # x = np.array([[1, 21, 13, 40, 20, 1, 4.5, 38, 75, 27, 30, 150000, 4000]], dtype=np.float32)
# # out = sess.run(None, {sess.get_inputs()[0].name: x})
# # print("CustomNN output:", out)

# # import pandas as pd
# # df = pd.read_csv(r"D:/FYP_Documents/01_datasets/processed/Dengue-Training-7000.csv")
# # df.columns = df.columns.str.strip()
# # print(df['Total Platelet Count(/cumm)'].describe())
# # print(df['Total WBC count(/cumm)'].describe())


# # import joblib
# # import onnxmltools
# # from onnxmltools.convert.common.data_types import FloatTensorType

# # # Load your retrained 13-feature LightGBM model
# # model = joblib.load(r"D:/FYP_Documents/03_trained_models/dengue/LightGBM_model.joblib")

# # # Convert with zipmap=False
# # onnx_model = onnxmltools.convert_lightgbm(
# #     model,
# #     initial_types=[("float_input", FloatTensorType([None, 13]))],
# #     zipmap=False   # <-- This is the critical line
# # )

# # with open(r"D:/FYP_Documents/05_deployment/converted_models/LightGBM_dengue.onnx", "wb") as f:
# #     f.write(onnx_model.SerializeToString())

# # print("Converted with zipmap=False")


# import joblib
# import onnxmltools
# from onnxmltools.convert.common.data_types import FloatTensorType as OnnxMlFloatTensorType
# from skl2onnx import convert_sklearn
# from skl2onnx.common.data_types import FloatTensorType as SklFloatTensorType
# from pathlib import Path

# # ---------- CONFIG ----------
# MODEL_DIR  = Path(r"D:/FYP_Documents/03_trained_models/dengue")
# OUTPUT_DIR = Path(r"D:/FYP_Documents/05_deployment/converted_models")
# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# N_FEATURES = 13
# # ----------------------------

# SKLEARN_MODELS = {
#     "RandomForest":       "RandomForest_model.joblib",
#     "XGBoost":            "XGBoost_model.joblib",
#     "LightGBM":           "LightGBM_model.joblib",
#     "LogisticRegression": "LogisticRegression_model.joblib",
# }

# for model_name, filename in SKLEARN_MODELS.items():
#     print(f"\n--- Converting {model_name} ---")
#     model_path = MODEL_DIR / filename
#     if not model_path.exists():
#         print(f"⚠️ File not found: {model_path}")
#         continue

#     model = joblib.load(model_path)

#     try:
#         if model_name in ("XGBoost", "LightGBM"):
#             # onnxmltools type for XGBoost / LightGBM
#             initial_type = [("float_input", OnnxMlFloatTensorType([None, N_FEATURES]))]
#             conv_options = {id(model): {"zipmap": False}}
#             if model_name == "XGBoost":
#                 # XGBoost needs feature names as f0, f1, ...
#                 booster = model.get_booster()
#                 original_names = booster.feature_names
#                 if original_names is not None:
#                     booster.feature_names = [f"f{i}" for i in range(len(original_names))]

#                 onnx_model = onnxmltools.convert_xgboost(
#                     model,
#                     initial_types=initial_type,
#                     zipmap=False,
#                 )
#                 booster.feature_names = original_names

#             else:  # LightGBM
#                 onnx_model = onnxmltools.convert_lightgbm(
#                     model,
#                     initial_types=initial_type,
#                     zipmap=False,
#                 )

#         else:
#             # sklearn models (RandomForest, LogisticRegression Pipeline)
#             initial_type = [("float_input", SklFloatTensorType([None, N_FEATURES]))]
#             onnx_model = convert_sklearn(
#                 model,
#                 initial_types=initial_type,
#                 options={"zipmap": False},   # critical
#             )

#         out_path = OUTPUT_DIR / f"{model_name}_dengue.onnx"
#         with open(out_path, "wb") as f:
#             f.write(onnx_model.SerializeToString())
#         print(f"✅ Saved: {out_path}")

#     except Exception as e:
#         print(f"❌ Failed {model_name}: {e}")

# print("\n--- Done ---")



import tf2onnx

onnx_model, _ = tf2onnx.convert.from_tflite(
    r"D:/FYP_Documents/05_deployment/converted_models/ShuffleNetV2_malaria.tflite",
    output_path=r"D:/FYP_Documents/05_deployment/converted_models/ShuffleNetV2_malaria.onnx"
)
print("Converted to ONNX")