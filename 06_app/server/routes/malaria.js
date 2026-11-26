const express = require("express");
const multer = require("multer");
const fs = require("fs/promises");
const path = require("path");
const ort = require("onnxruntime-node");
const sharp = require("sharp");

const router = express.Router();
const upload = multer({ dest: "uploads/" });

// ============================================================
// ACTIVE MODEL — uncomment exactly ONE
// ============================================================
const ACTIVE_MODEL = "TwoLayerCNN";
// const ACTIVE_MODEL = "ShuffleNetV2";
// const ACTIVE_MODEL = "MobileNetV3";
// ============================================================

const MODELS = {
  TwoLayerCNN: {
    file: "TwoLayerCNN_malaria.onnx",
    inputSize: 64,
    // PyTorch export: input may be NCHW or NHWC depending on conversion.
    // We auto-detect from session input shape at runtime.
    normalize: (px) => px / 127.5 - 1.0, // [-1, 1], matches mean/std=0.5
  },
  ShuffleNetV2: {
    file: "ShuffleNetV2_malaria.onnx",
    inputSize: 224,
    normalize: (px) => px / 127.5 - 1.0,
  },
  MobileNetV3: {
    file: "MobileNetV3_malaria.onnx",
    inputSize: 224,
    normalize: (px) => px / 127.5 - 1.0,
  },
};

const MODEL_CONFIG = MODELS[ACTIVE_MODEL];
const MODEL_PATH = path.join(__dirname, "..", "models", MODEL_CONFIG.file);

// ImageFolder alphabetical order
const CLASSES = ["Parasitized", "Uninfected"];

async function getSession(req) {
  const cacheKey = `${ACTIVE_MODEL}MalariaSession`;
  if (!req.app.locals[cacheKey]) {
    req.app.locals[cacheKey] = await ort.InferenceSession.create(MODEL_PATH);
    console.log(`Loaded Malaria model: ${ACTIVE_MODEL} (${MODEL_CONFIG.file})`);
    console.log("  Input shape:", req.app.locals[cacheKey].inputNames);
    console.log(
      "  Input meta :",
      req.app.locals[cacheKey].inputMetadata ?? "n/a",
    );
  }
  return req.app.locals[cacheKey];
}

/**
 * Convert raw RGB bytes to Float32 tensor data in the layout the model expects.
 * @param {Buffer} rawRGB - flat RGB bytes (H*W*3)
 * @param {number} size - H = W = size
 * @param {string} layout - "NCHW" or "NHWC"
 * @param {function} normalize - pixel value transform
 * @returns {Float32Array}
 */
function buildTensorData(rawRGB, size, layout, normalize) {
  const total = size * size;
  const out = new Float32Array(total * 3);

  if (layout === "NCHW") {
    // [1, 3, H, W] — channel-first
    for (let i = 0; i < total; i++) {
      out[0 * total + i] = normalize(rawRGB[i * 3 + 0]); // R
      out[1 * total + i] = normalize(rawRGB[i * 3 + 1]); // G
      out[2 * total + i] = normalize(rawRGB[i * 3 + 2]); // B
    }
  } else {
    // [1, H, W, 3] — channel-last
    for (let i = 0; i < total * 3; i++) {
      out[i] = normalize(rawRGB[i]);
    }
  }
  return out;
}

router.post("/predict/malaria", upload.single("image"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No image uploaded" });

    const size = MODEL_CONFIG.inputSize;

    // 1. Resize image to model input, output raw RGB bytes
    const rawRGB = await sharp(req.file.path)
      .resize(size, size, { fit: "fill" })
      .removeAlpha()
      .raw()
      .toBuffer();

    // 2. Load session and detect input layout
    const session = await getSession(req);
    const dims = session.inputMetadata[0].shape; // e.g. [1, 3, 64, 64]
    const isNCHW = dims.length === 4 && Number(dims[1]) === 3;
    const layout = isNCHW ? "NCHW" : "NHWC";

    // 3. Build tensor data in correct layout
    const tensorData = buildTensorData(
      new Uint8Array(rawRGB),
      size,
      layout,
      MODEL_CONFIG.normalize,
    );

    const shape = isNCHW ? [1, 3, size, size] : [1, size, size, 3];
    const inputTensor = new ort.Tensor("float32", tensorData, shape);

    // 4. Run inference
    const feeds = { [session.inputNames[0]]: inputTensor };
    const outputs = await session.run(feeds);

    // 5. Parse output — typically [1, 2] with softmax probs
    const outArr = outputs[session.outputNames[0]].data;
    const probs = [Number(outArr[0]), Number(outArr[1])];

    // Apply softmax if outputs are logits (sum far from 1)
    const sum = probs[0] + probs[1];
    let finalProbs = probs;
    if (Math.abs(sum - 1.0) > 0.01) {
      // Apply softmax
      const maxP = Math.max(...probs);
      const exps = probs.map((p) => Math.exp(p - maxP));
      const sumExp = exps[0] + exps[1];
      finalProbs = exps.map((e) => e / sumExp);
    }

    const predIdx = finalProbs[0] > finalProbs[1] ? 0 : 1;
    const label = CLASSES[predIdx];
    const confidence = finalProbs[predIdx];

    return res.json({
      model: ACTIVE_MODEL,
      input_layout: layout,
      prediction: {
        label,
        confidence: Number(confidence.toFixed(4)),
        probabilities: {
          Parasitized: Number(finalProbs[0].toFixed(4)),
          Uninfected: Number(finalProbs[1].toFixed(4)),
        },
      },
    });
  } catch (error) {
    return res.status(500).json({ error: error.message });
  } finally {
    if (req.file?.path) await fs.unlink(req.file.path).catch(() => {});
  }
});

module.exports = router;
