import onnxruntime as rt
import numpy as np
from pathlib import Path

OUTPUT_DIR = Path(r"D:/FYP_Documents/05_deployment/converted_models")
N_FEATURES = 18

for f in sorted(OUTPUT_DIR.glob("*.onnx")):
    sess = rt.InferenceSession(str(f))
    inp = sess.get_inputs()[0]
    test = np.random.rand(1, N_FEATURES).astype(np.float32)
    out = sess.run(None, {inp.name: test})

    # out is always a list; each element may be ndarray or list
    shapes = []
    for o in out:
        arr = np.asarray(o)
        shapes.append(arr.shape)

    print(f"{f.name:40s} in={inp.shape}  out_shapes={shapes}")