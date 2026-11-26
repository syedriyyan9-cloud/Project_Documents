const express = require("express");
const multer = require("multer");
const fs = require("fs/promises");
const path = require("path");
const ort = require("onnxruntime-node");
const { PDFParse } = require("pdf-parse");

const router = express.Router();
const upload = multer({ dest: "uploads/" });

// ============================================================
// ACTIVE MODEL — uncomment exactly ONE of the two lines below
// ============================================================
// const ACTIVE_MODEL = "LightGBM"; // LightGBM_dengue.onnx
// const ACTIVE_MODEL = "RandomForest"; // RandomForest_dengue.onnx
// const ACTIVE_MODEL = "LogisticRegression"; // LogisticRegression_dengue.onnx
const ACTIVE_MODEL = "CustomModel"; // CustomModel_dengue.onnx
// ============================================================

const MODELS = {
  LightGBM: {
    file: "LightGBM_dengue.onnx",
    // LightGBM (zipmap=False) → output[1].data = [p0, p1]
    parseProbability: (outputs, session) => {
      const probArr = outputs[session.outputNames[1]].data;
      return Number(probArr[1]);
    },
  },

  XGBoost: {
    file: "XGBoost_dengue.onnx",
    // XGBoost (zipmap=False) → output[1].data = [p0, p1], same as LightGBM
    parseProbability: (outputs, session) => {
      const probArr = outputs[session.outputNames[1]].data;
      return Number(probArr[1]);
    },
  },

  RandomForest: {
    file: "RandomForest_dengue.onnx",
    // sklearn RandomForest via skl2onnx → output[1].data = [p0, p1]
    parseProbability: (outputs, session) => {
      const probArr = outputs[session.outputNames[1]].data;
      return Number(probArr[1]);
    },
  },

  LogisticRegression: {
    file: "LogisticRegression_dengue.onnx",
    // sklearn Pipeline (StandardScaler + LR) → output[1].data = [p0, p1]
    parseProbability: (outputs, session) => {
      const probArr = outputs[session.outputNames[1]].data;
      return Number(probArr[1]);
    },
  },

  CustomModel: {
    file: "CustomModel_dengue.onnx",
    // Keras sigmoid → single output tensor with shape [1, 1]
    parseProbability: (outputs, session) => {
      const out = outputs[session.outputNames[0]].data;
      return Number(out[0]);
    },
  },
};

const MODEL_CONFIG = MODELS[ACTIVE_MODEL];
const MODEL_PATH = path.join(__dirname, "..", "models", MODEL_CONFIG.file);

const FEATURE_ORDER = [
  "Gender",
  "Age",
  "Hemoglobin(g/dl)",
  "Neutrophils(%)",
  "Lymphocytes(%)",
  "Eosinophils(%)",
  "RBC",
  "HCT(%)",
  "MCV(fl)",
  "MCH(pg)",
  "MCHC(g/dl)",
  "Total Platelet Count(/cumm)",
  "Total WBC count(/cumm)",
];

const SCALE_FACTORS = {
  "Total Platelet Count(/cumm)": 1000,
  "Total WBC count(/cumm)": 1000,
};

const PATTERNS = {
  Age: /(?:Age|Years?)[^\d]*?(\d{1,3}(?:\.\d+)?)/i,
  "Hemoglobin(g/dl)":
    /(?:H(?:a)?emoglobin|Hgb|Hb)\b[^\d\n]*?(\d{1,2}(?:\.\d+)?)/i,
  "Neutrophils(%)": /(?:Neutrophils?|Neut\.?)[^\d]*?(\d{1,3}(?:\.\d+)?)/i,
  "Lymphocytes(%)": /(?:Lymphocytes?|Lymph\.?)[^\d]*?(\d{1,3}(?:\.\d+)?)/i,
  "Eosinophils(%)": /(?:Eosinophils?|Eos\.?)[^\d]*?(\d{1,3}(?:\.\d+)?)/i,
  RBC: /(?:RBC|Red\s*Blood\s*Cells?|Erythrocytes?)[^\d]*?(\d{1,2}(?:\.\d+)?)/i,
  "HCT(%)": /(?:HCT|Hematocrit|PCV)[^\d]*?(\d{1,3}(?:\.\d+)?)/i,
  "MCV(fl)": /(?:MCV)[^\d]*?(\d{1,3}(?:\.\d+)?)/i,
  "MCH(pg)": /(?:MCH(?!C))[^\d]*?(\d{1,3}(?:\.\d+)?)/i,
  "MCHC(g/dl)": /(?:MCHC)[^\d]*?(\d{1,3}(?:\.\d+)?)/i,
  "Total Platelet Count(/cumm)":
    /(?:Platelet|PLT)s?\s*(?:Count)?[^\d]*?(\d{1,6}(?:\.\d+)?)/i,
  "Total WBC count(/cumm)":
    /(?:WBC|White\s*Blood\s*Cells?|Leukocytes?)[^\d]*?(\d{1,6}(?:\.\d+)?)/i,
};

function extractGender(text) {
  // Check for full words or standalone M/F (case-insensitive)
  if (/\b(?:female|f)\b/i.test(text)) return 0;
  if (/\b(?:male|m)\b/i.test(text)) return 1;

  // Fallback for attached labels without spaces (e.g., "Sex:M" or "Gender:F")
  const m = text.match(/(?:Sex|Gender)\s*[:：]?\s*([MF])\b/i);
  if (m) return m[1].toUpperCase() === "M" ? 1 : 0;

  return NaN;
}

function extractFeatures(text) {
  const vector = [];
  const missing = [];
  for (const feature of FEATURE_ORDER) {
    let value = NaN;
    if (feature === "Gender") {
      value = extractGender(text);
    } else if (PATTERNS[feature]) {
      const match = text.match(PATTERNS[feature]);
      if (match) value = parseFloat(match[1]);
    }
    if (!isNaN(value) && feature in SCALE_FACTORS) {
      value *= SCALE_FACTORS[feature];
    }
    if (isNaN(value)) missing.push(feature);
    vector.push(value);
  }
  return { vector, missing };
}

async function getSession(req) {
  const cacheKey = `${ACTIVE_MODEL}Session`;
  if (!req.app.locals[cacheKey]) {
    req.app.locals[cacheKey] = await ort.InferenceSession.create(MODEL_PATH);
    console.log(`Loaded Dengue model: ${ACTIVE_MODEL} (${MODEL_CONFIG.file})`);
  }
  return req.app.locals[cacheKey];
}

router.post("/predict/dengue", upload.single("report"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No file uploaded" });

    const buffer = await fs.readFile(req.file.path);
    const parser = new PDFParse({ data: buffer });
    const pdfData = await parser.getText();
    await parser.destroy();

    const { vector, missing } = extractFeatures(pdfData.text);

    if (missing.length > 0) {
      return res.status(422).json({
        error: "Could not extract required features from PDF",
        missing_features: missing,
        hint: "Check PDF label text and adjust PATTERNS regex.",
      });
    }

    const session = await getSession(req);
    const inputTensor = new ort.Tensor(
      "float32",
      Float32Array.from(vector),
      [1, 13],
    );
    const outputs = await session.run({ [session.inputNames[0]]: inputTensor });

    const probability = MODEL_CONFIG.parseProbability(outputs, session);

    let label;
    if (probability >= 0.65) label = "positive";
    else if (probability <= 0.35) label = "negative";
    else label = "inconclusive";

    const confidence = probability >= 0.5 ? probability : 1 - probability;

    return res.json({
      model: ACTIVE_MODEL,
      extracted: Object.fromEntries(
        FEATURE_ORDER.map((f, i) => [f, vector[i]]),
      ),
      prediction: {
        label,
        probability: Number(probability.toFixed(4)),
        confidence: Number(confidence.toFixed(4)),
      },
    });
  } catch (error) {
    return res.status(500).json({ error: error.message });
  } finally {
    if (req.file?.path) await fs.unlink(req.file.path).catch(() => {});
  }
});

module.exports = router;
