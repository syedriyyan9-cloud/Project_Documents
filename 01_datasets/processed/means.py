# import pandas as pd

# df = pd.read_csv(r"D:\FYP_Documents\01_datasets\processed\Dengue-Training-7000.csv")
# # print(df.columns)

# print(df[["Monocytes(%)", "RDW-CV(%)", "MPV(fl)", "PDW(%)", "PCT(%)" ]].mean())



import joblib
scaler = joblib.load(r"D:\FYP_Documents\03_trained_models\dengue\Custom_Shallow_NN_scaler.joblib")
features = joblib.load(r"D:\FYP_Documents\03_trained_models\dengue\Custom_Shallow_NN_features.joblib")

for f in ['Monocytes(%)', 'RDW-CV(%)', 'MPV(fl)', 'PDW(%)', 'PCT(%)']:
    idx = features.index(f)
    print(f"{f}: {scaler.mean_[idx]:.4f}")