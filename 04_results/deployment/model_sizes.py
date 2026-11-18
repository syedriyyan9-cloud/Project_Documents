from pathlib import Path

CONVERTED = Path(r"D:/FYP_Documents/05_deployment/converted_models")
rows = []
for f in sorted(CONVERTED.glob('*')):
    size_b = f.stat().st_size
    rows.append({
        'model_name': f.stem,
        'task': 'malaria' if 'malaria' in f.name else 'dengue',
        'format': f.suffix.lstrip('.'),
        'size_bytes': size_b,
        'size_mb': round(size_b / 1024 / 1024, 3),
    })

import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(r"D:/FYP_Documents/04_results/deployment/model_sizes.csv", index=False)
print(df.to_string(index=False))