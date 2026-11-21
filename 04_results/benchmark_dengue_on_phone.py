import onnxruntime as rt
import numpy as np
import time
import pandas as pd
from pathlib import Path

CONVERTED = Path(r"D:/FYP_Documents/05_deployment/converted_models")
N_FEATURES = 18
N_RUNS = 100

results = []
for f in sorted(CONVERTED.glob("*_dengue.onnx")):
    sess = rt.InferenceSession(str(f))
    inp_name = sess.get_inputs()[0].name

    x = np.random.rand(1, N_FEATURES).astype(np.float32)
    # Warm-up
    for _ in range(10):
        sess.run(None, {inp_name: x})

    times = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: x})
        times.append((time.perf_counter() - t0) * 1000)

    results.append({
        'model_name': f.stem,
        'mean_ms': round(np.mean(times), 3),
        'std_ms': round(np.std(times), 3),
        'runs': N_RUNS,
    })

df = pd.DataFrame(results)
df.to_csv(r"D:/FYP_Documents/04_results/deployment/latency_measurements_dengue_laptop.csv", index=False)
print(df.to_string(index=False))