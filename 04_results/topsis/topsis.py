import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(r"D:/FYP_Documents")

# ---------------- DENGUE ----------------
dengue_metrics = {}
for f in (BASE / "04_results/dengue").glob("*_metrics.xlsx"):
    name = f.stem.replace("_metrics", "")
    df = pd.read_excel(f, sheet_name="Metrics")
    dengue_metrics[name] = df.iloc[0]

dengue_lat = pd.read_csv(BASE / "04_results/deployment/latency_measurements_dengue_laptop.csv")
dengue_size = pd.read_csv(BASE / "04_results/deployment/model_sizes.csv")
dengue_size = dengue_size[dengue_size['task'] == 'dengue'].copy()
dengue_size['model_name'] = dengue_size['model_name'].str.replace('_dengue', '', regex=False)

dengue_rows = []
for name, m in dengue_metrics.items():
    lat = dengue_lat[dengue_lat['model_name'].str.startswith(name)]
    sz  = dengue_size[dengue_size['model_name'] == name]
    if lat.empty or sz.empty:
        print(f"⚠️ Skipping {name} — missing latency or size")
        continue
    dengue_rows.append({
        'Model': name,
        'Accuracy':  float(m['Accuracy']),
        'F1':        float(m['F1']),
        'AUC':       float(m['AUC']),
        'Latency_ms': float(lat.iloc[0]['mean_ms']),
        'Size_MB':    float(sz.iloc[0]['size_mb']),
    })
dengue_df = pd.DataFrame(dengue_rows)

# ---------------- MALARIA ----------------
malaria_metrics = {}
for f in (BASE / "04_results/malaria").glob("*_metrics.xlsx"):
    if 'YOLO' in f.name:
        continue
    name = f.stem.replace("_metrics", "")
    df = pd.read_excel(f, sheet_name="Metrics")
    malaria_metrics[name] = df.iloc[0]

malaria_lat = pd.read_csv(BASE / "04_results/deployment/latency_measurements_malaria_phone.csv")
malaria_size = pd.read_csv(BASE / "04_results/deployment/model_sizes.csv")
malaria_size = malaria_size[malaria_size['task'] == 'malaria'].copy()
malaria_size['model_name'] = malaria_size['model_name'].str.replace('_malaria', '', regex=False)

malaria_rows = []
for name, m in malaria_metrics.items():
    lat = malaria_lat[malaria_lat['model_name'] == name]
    sz  = malaria_size[malaria_size['model_name'] == name]
    if lat.empty or sz.empty:
        print(f"⚠️ Skipping {name} — missing latency or size")
        continue
    malaria_rows.append({
        'Model': name,
        'Accuracy':  float(m['Accuracy']),
        'F1':        float(m['F1']),
        'AUC':       float(m['AUC']),
        'Latency_ms': float(lat.iloc[0]['mean_ms']),
        'Size_MB':    float(sz.iloc[0]['size_mb']),
    })
malaria_df = pd.DataFrame(malaria_rows)


# ---------------- TOPSIS ----------------
def topsis(df, weights, benefit_cols, cost_cols):
    """
    df: DataFrame with 'Model' + criterion columns
    weights: dict {criterion: weight} (must sum to 1)
    benefit_cols: criteria where higher is better
    cost_cols: criteria where lower is better
    """
    criteria = list(weights.keys())
    X = df[criteria].values.astype(float)
    w = np.array([weights[c] for c in criteria])

    # 1. Vector normalization
    norm = np.sqrt((X ** 2).sum(axis=0))
    R = X / norm

    # 2. Weighted normalized matrix
    V = R * w

    # 3. Ideal best / worst
    ideal_best  = np.zeros(len(criteria))
    ideal_worst = np.zeros(len(criteria))
    for i, c in enumerate(criteria):
        if c in benefit_cols:
            ideal_best[i]  = V[:, i].max()
            ideal_worst[i] = V[:, i].min()
        else:  # cost
            ideal_best[i]  = V[:, i].min()
            ideal_worst[i] = V[:, i].max()

    # 4. Distances
    S_best  = np.sqrt(((V - ideal_best) ** 2).sum(axis=1))
    S_worst = np.sqrt(((V - ideal_worst) ** 2).sum(axis=1))

    # 5. Closeness coefficient
    C = S_worst / (S_best + S_worst)

    out = df.copy()
    out['TOPSIS_Score'] = C
    out = out.sort_values('TOPSIS_Score', ascending=False).reset_index(drop=True)
    out['Rank'] = out.index + 1
    return out


# Weights — justify these in your report
DENGUE_WEIGHTS  = {'Accuracy': 0.35, 'F1': 0.25, 'AUC': 0.15, 'Latency_ms': 0.15, 'Size_MB': 0.10}
MALARIA_WEIGHTS = {'Accuracy': 0.35, 'F1': 0.25, 'AUC': 0.15, 'Latency_ms': 0.15, 'Size_MB': 0.10}

# Save inputs
dengue_df.to_csv(BASE / "04_results/topsis/dengue_topsis_input.csv", index=False)
malaria_df.to_csv(BASE / "04_results/topsis/malaria_topsis_input.csv", index=False)

# Run TOPSIS
dengue_ranked  = topsis(dengue_df,  DENGUE_WEIGHTS,
                        benefit_cols=['Accuracy', 'F1', 'AUC'],
                        cost_cols=['Latency_ms', 'Size_MB'])
malaria_ranked = topsis(malaria_df, MALARIA_WEIGHTS,
                        benefit_cols=['Accuracy', 'F1', 'AUC'],
                        cost_cols=['Latency_ms', 'Size_MB'])

# Write results
with pd.ExcelWriter(BASE / "04_results/topsis/dengue_topsis.xlsx", engine='openpyxl') as w:
    dengue_df.to_excel(w,     sheet_name='Input',      index=False)
    dengue_ranked.to_excel(w, sheet_name='TOPSIS_Ranked', index=False)

with pd.ExcelWriter(BASE / "04_results/topsis/malaria_topsis.xlsx", engine='openpyxl') as w:
    malaria_df.to_excel(w,     sheet_name='Input',      index=False)
    malaria_ranked.to_excel(w, sheet_name='TOPSIS_Ranked', index=False)

print("\n===== DENGUE TOPSIS =====")
print(dengue_ranked[['Rank', 'Model', 'Accuracy', 'F1', 'AUC', 'Latency_ms', 'Size_MB', 'TOPSIS_Score']].to_string(index=False))

print("\n===== MALARIA TOPSIS =====")
print(malaria_ranked[['Rank', 'Model', 'Accuracy', 'F1', 'AUC', 'Latency_ms', 'Size_MB', 'TOPSIS_Score']].to_string(index=False))