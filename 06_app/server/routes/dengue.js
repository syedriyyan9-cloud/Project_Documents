const express = require("express");
const multer = require("multer");
const fs = require("fs/promises");
const path = require("path");
const ort = require("onnxruntime-node");
const { extractLabResults } = require("../utils/pdfTableExtractor");

const router = express.Router();
const upload = multer({ dest: "uploads/" });

// ============================================================
const ACTIVE_MODEL = "LightGBM";
// const ACTIVE_MODEL = "CustomModel";
// const ACTIVE_MODEL = "LogisticRegression";
// const ACTIVE_MODEL = "RandomForest";
// const ACTIVE_MODEL = "XGBoost";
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

// Maps human-readable test names in PDFs to your model's feature names.
// This is where you adapt to different labs' naming conventions.
const FEATURE_ALIASES = {
  Gender: [/\bgender\b/i, /\bsex\b/i],
  Age: [/\bage\b/i],
  "Hemoglobin(g/dl)": [/h(?:a)?emoglobin/i, /\bhb\b/i, /\bhgb\b/i],
  "Neutrophils(%)": [/neutrophil/i, /\bneut\b/i],
  "Lymphocytes(%)": [/lymphocyte/i, /\blymph\b/i],
  "Eosinophils(%)": [/eosinophil/i, /\beos\b/i],
  RBC: [/\brbc\b/i, /red blood cell/i, /erythrocyte/i],
  "HCT(%)": [/\bhct\b/i, /hematocrit/i, /\bpcv\b/i],
  "MCV(fl)": [/\bmcv\b/i],
  "MCH(pg)": [/\bmch\b/i],
  "MCHC(g/dl)": [/\bmchc\b/i],
  "Total Platelet Count(/cumm)": [/platelet/i, /\bplt\b/i],
  "Total WBC count(/cumm)": [/\bwbc\b/i, /white blood cell/i, /leukocyte/i],
};

const SCALE_FACTORS = {
  "Total Platelet Count(/cumm)": 1000,
  "Total WBC count(/cumm)": 1000,
};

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

function findFeatureValue(feature, extractedResults, rawText) {
  const aliases = FEATURE_ALIASES[feature];

  // Special case: Gender is not numeric, search raw text
  if (feature === "Gender") {
    // 1. Check for explicit labels first (e.g., "Gender: M" or "Sex: Female")
    const m = rawText.match(/(?:sex|gender)\s*[:：]?\s*(female|male|f|m)\b/i);
    if (m) return m[1].toLowerCase().startsWith("f") ? 0 : 1;

    // 2. Fallback to standalone words (grouped properly with parentheses)
    if (/\b(female|f)\b/i.test(rawText)) return 0;
    if (/\b(male|m)\b/i.test(rawText)) return 1;

    return NaN;
  }

  // Try matching extracted table results by test name
  for (const [testName, value] of Object.entries(extractedResults)) {
    for (const alias of aliases) {
      if (alias.test(testName)) {
        return value;
      }
    }
  }

  // Fallback: regex on raw text if table extraction missed this feature
  const patterns = {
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
  const match = rawText.match(patterns[feature]);
  return match ? parseFloat(match[1]) : NaN;
}

async function getSession(req) {
  const cacheKey = `${ACTIVE_MODEL}Session`;
  if (!req.app.locals[cacheKey]) {
    req.app.locals[cacheKey] = await ort.InferenceSession.create(MODEL_PATH);
    console.log(`Loaded Dengue model: ${ACTIVE_MODEL}`);
  }
  return req.app.locals[cacheKey];
}

router.post("/predict/dengue", upload.single("report"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No file uploaded" });

    const buffer = await fs.readFile(req.file.path);

    // Stage 1: table-aware extraction
    const extracted = await extractLabResults(buffer);
    if (extracted.error) {
      return res.status(422).json({ error: extracted.error });
    }

    // Stage 2: map to features
    const rawText = await (async () => {
      // For Gender fallback, we still need raw text
      const {
        extractTextWithCoords,
        groupIntoRows,
      } = require("../utils/pdfTableExtractor");
      const { pages } = await extractTextWithCoords(buffer);
      return pages
        .map((p) =>
          groupIntoRows(p.items)
            .map((r) => r.map((i) => i.str).join(" "))
            .join("\n"),
        )
        .join("\n");
    })();

    const vector = [];
    const missing = [];
    for (const feature of FEATURE_ORDER) {
      let value = findFeatureValue(feature, extracted.results, rawText);
      if (!isNaN(value) && feature in SCALE_FACTORS) {
        value *= SCALE_FACTORS[feature];
      }
      if (isNaN(value)) missing.push(feature);
      vector.push(value);
    }

    if (missing.length > 0) {
      return res.status(422).json({
        error: "Could not extract required features from PDF",
        missing_features: missing,
        extracted_from_pdf: extracted.results,
        detected_columns: extracted.columns,
        result_column: extracted.resultColumn,
        hint: "Add aliases for missing features in FEATURE_ALIASES.",
      });
    }

    // Stage 3: ONNX inference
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

    return res.json({
      model: ACTIVE_MODEL,
      extraction: {
        latest_date_column_used: extracted.latestDateColumn,
        date_columns: extracted.dateColumns,
        raw_results: extracted.results,
        columns_detected: extracted.columns,
        result_column_used: extracted.resultColumn,
        raw_results: extracted.results,
      },
      extracted: Object.fromEntries(
        FEATURE_ORDER.map((f, i) => [f, vector[i]]),
      ),
      prediction: {
        label,
        probability: Number(probability.toFixed(4)),
        confidence: Number(
          (probability >= 0.5 ? probability : 1 - probability).toFixed(4),
        ),
      },
    });
  } catch (error) {
    return res.status(500).json({ error: error.message });
  } finally {
    if (req.file?.path) await fs.unlink(req.file.path).catch(() => {});
  }
});

module.exports = router;
