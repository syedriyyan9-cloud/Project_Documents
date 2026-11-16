# import pandas as pd

# file_path_xgboost_metrices = "Modals/xgboost/synthetic_data_plus_k_cross_folding/XGBoost_metrics.xlsx"
# file_path_random_forest_metrices = "Modals/random_forest/synthetic_data_plus_k_cross_folding/RandomForest_metrics.xlsx"
# file_path_logistic_regression_metrices = "Modals/logistic regression/synthetic_data_plus_k_cross_folding/LogisticRegression_metrics.xlsx"
# file_path_lightgbm_metrices = "Modals/lightgbm/synthetic_data_plus_k_cross_folding/LightGBM_metrics.xlsx"

# xgboost_df = pd.read_excel(file_path_xgboost_metrices)
# random_forest_df = pd.read_excel(file_path_random_forest_metrices) 
# logistic_regression_df = pd.read_excel(file_path_logistic_regression_metrices)
# lightgbm_df = pd.read_excel(file_path_lightgbm_metrices)

# print("XGBoost")
# print(xgboost_df.to_string())
# print("------------------------")

# print("Random Forest")
# print(random_forest_df.to_string())
# print("------------------------")

# print("Logistic Regression")
# print(logistic_regression_df.to_string())
# print("------------------------")

# print("LightGBM")
# print(lightgbm_df.to_string())
# print("------------------------")



# import pandas as pd
# from pathlib import Path


# ---------- FILE PATHS ----------
# file_path_xgboost_metrics = "Modals/xgboost/synthetic_data_plus_k_cross_folding/XGBoost_metrics.xlsx"

# file_path_random_forest_metrics = "Modals/random_forest/synthetic_data_plus_k_cross_folding/RandomForest_metrics.xlsx"

# file_path_logistic_regression_metrics = "Modals/logistic regression/synthetic_data_plus_k_cross_folding/LogisticRegression_metrics.xlsx"

# file_path_lightgbm_metrics = "Modals/lightgbm/synthetic_data_plus_k_cross_folding/LightGBM_metrics.xlsx"

# file_path_custom_neural_network = "Modals/dengue custom neural network/synthetic_data_plus_k_cross_folding/Custom_Shallow_NN_metrics.xlsx"

# # ---------- LOAD EXCEL FILES ----------
# xgboost_df = pd.read_excel(file_path_xgboost_metrics)
# random_forest_df = pd.read_excel(file_path_random_forest_metrics)
# logistic_regression_df = pd.read_excel(file_path_logistic_regression_metrics)
# lightgbm_df = pd.read_excel(file_path_lightgbm_metrics)
# customnn_df = pd.read_excel(file_path_custom_neural_network)


# # ---------- COMBINE ALL MODELS ----------
# combined_df = pd.concat(
#     [
#         xgboost_df,
#         random_forest_df,
#         logistic_regression_df,
#         lightgbm_df,
#         customnn_df
#     ],
#     ignore_index=True,
#     sort=False
# )


# # ---------- REORDER BY PERFORMANCE ----------
# combined_df.sort_values(
#     by='F1',
#     ascending=False,
#     inplace=True
# )


# # ---------- SAVE COMBINED EXCEL FILE ----------
# output_path = "Dengue_All_Models_Comparison.xlsx"

# combined_df.to_excel(
#     output_path,
#     index=False,
#     sheet_name='Model Comparison'
# )


# ---------- DISPLAY RESULTS ----------
# print("\nAll Models Comparison:\n")
# print(combined_df.to_string(index=False))

# print(f"\nCombined Excel file saved: {output_path}")


"""
Combine malaria model metrics from multiple Excel files into one master file.

Reads the 'Metrics' sheet from each input file and writes a combined
Excel + CSV next to the first input file's folder.
"""

# import pandas as pd
# from pathlib import Path

# # ---------- CONFIG: edit these paths ----------
# INPUT_FILES = {
#     'TwoLayerCNN':   (Path("D:/FYP_Documents/Project/Modals/CoLab_Custom_CNN/TwoLayerCNN_metrics.xlsx"),  'Metrics'),
#     'MobileNetV3':   (Path("D:/FYP_Documents/Project/Modals/CoLab_MobileNetV3/MobileNetV3_metrics.xlsx"),  'Metrics'),
#     'ShuffleNetV2':  (Path("D:/FYP_Documents/Project/Modals/CoLab_ShuffleNetV2/ShuffleNetV2_metrics.xlsx"),'Metrics'),
#     'YOLO11n':       (Path("D:/FYP_Documents/Project/Modals/CoLab_Yolo/YOLO_malaria_metrics.xlsx"),        'Overall'),
# }

# OUTPUT_DIR = Path("D:/FYP_Documents/Project")
# OUTPUT_BASENAME = 'malaria_models_combined'
# # -----------------------------------------------


# def load_metrics_sheet(path: Path, sheet='Metrics') -> pd.DataFrame:
#     """Read the given sheet from an Excel file and return as one-row DataFrame."""
#     if not path.exists():
#         raise FileNotFoundError(f"Missing file: {path}")

#     xls = pd.ExcelFile(path)
#     if sheet not in xls.sheet_names:
#         raise ValueError(
#             f"Sheet '{sheet}' not found in {path.name}. "
#             f"Available sheets: {xls.sheet_names}"
#         )
#     df = pd.read_excel(path, sheet_name=sheet)
#     return df


# def main():
#     frames = []
#     print("Reading input files...")
#     for model_name, (path, sheet) in INPUT_FILES.items():
#         df = load_metrics_sheet(path, sheet)
#         df['Model'] = model_name
#         frames.append(df)
#         print(f"  {model_name:15s} -> {path.name}  ({len(df.columns)} columns)")

#     combined = pd.concat(frames, ignore_index=True, sort=False)

#     cols = ['Model'] + [c for c in combined.columns if c != 'Model']
#     combined = combined[cols]

#     print(f"\nCombined shape: {combined.shape}")

#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
#     xlsx_path = OUTPUT_DIR / f'{OUTPUT_BASENAME}.xlsx'
#     csv_path  = OUTPUT_DIR / f'{OUTPUT_BASENAME}.csv'

#     combined.to_excel(xlsx_path, index=False, sheet_name='AllModels')
#     combined.to_csv(csv_path, index=False)

#     print(f"\nSaved: {xlsx_path}")
#     print(f"\nSaved: {csv_path}")
#     print("\nCombined metrics preview:")
#     print(combined.to_string(index=False))


# if __name__ == '__main__':
#     main()
import sklearn, imblearn, xgboost, lightgbm
print('sklearn:', sklearn.__version__)
print('imblearn:', imblearn.__version__)
print('xgboost:', xgboost.__version__)
print('lightgbm:', lightgbm.__version__)