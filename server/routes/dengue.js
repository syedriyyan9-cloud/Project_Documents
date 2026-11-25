const express = require("express");
const multer = require("multer");
const fs = require("fs/promises");
const { PDFParse } = require("pdf-parse");

const router = express.Router();
const upload = multer({ dest: "uploads/" });

const FEATURE_ORDER = [
  "Gender",
  "Age",
  "Hemoglobin(g/dl)",
  "Neutrophils(%)",
  "Lymphocytes(%)",
  "Monocytes(%)",
  "Eosinophils(%)",
  "RBC",
  "HCT(%)",
  "MCV(fl)",
  "MCH(pg)",
  "MCHC(g/dl)",
  "RDW-CV(%)",
  "Total Platelet Count(/cumm)",
  "MPV(fl)",
  "PDW(%)",
  "PCT(%)",
  "Total WBC count(/cumm)",
];

// Features your PDF actually provides
const PDF_FEATURES = new Set([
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
]);

// Imputation values for features NOT in the PDF.
// MUST come from the training set (use scaler.mean_ from Custom_Shallow_NN_scaler.joblib).
// Replace these placeholders with your actual training means.
const IMPUTE_DEFAULTS = {
  "Monocytes(%)": 0, // ← replace with training-set mean
  "RDW-CV(%)": 0, // ← replace
  "MPV(fl)": 0, // ← replace
  "PDW(%)": 0, // ← replace
  "PCT(%)": 0, // ← replace
};

const PATTERNS = {
  Age: /(?:Age|Years?)[^\d]*?(\d{1,3}(?:\.\d+)?)/i,
  "Hemoglobin(g/dl)": /(?:Hemoglobin|Hgb|Hb)[^\d]*?(\d{1,2}(?:\.\d+)?)/i,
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
  const head = text.slice(0, 300);
  if (/female/i.test(head)) return 0;
  if (/\bmale\b/i.test(head)) return 1;
  return NaN;
}

function extractFeatures(text) {
  const vector = [];
  const missing = [];
  const imputed = [];

  for (const feature of FEATURE_ORDER) {
    let value = NaN;

    if (feature === "Gender") {
      value = extractGender(text);
    } else if (PATTERNS[feature]) {
      const match = text.match(PATTERNS[feature]);
      if (match) value = parseFloat(match[1]);
    }

    if (isNaN(value)) {
      if (feature in IMPUTE_DEFAULTS) {
        value = IMPUTE_DEFAULTS[feature];
        imputed.push(feature);
      } else {
        missing.push(feature);
      }
    }

    vector.push(value);
  }

  return { vector, missing, imputed };
}

router.post("/predict/dengue", upload.single("report"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No file uploaded" });

    const buffer = await fs.readFile(req.file.path);
    const parser = new PDFParse({ data: buffer });
    const textResult = await parser.getText();
    const rawText = textResult.text;

    const { vector, missing, imputed } = extractFeatures(rawText);

    if (missing.length > 0) {
      return res.status(422).json({
        error: "Could not extract required features from PDF",
        missing_features: missing,
        extracted: Object.fromEntries(
          FEATURE_ORDER.map((f, i) => [f, vector[i]]),
        ),
        hint: "Check the PDF label text and adjust PATTERNS regex for missing features.",
      });
    }

    // TODO: ONNX inference with `vector` (next step)

    return res.json({
      message: "PDF parsed successfully",
      extracted: Object.fromEntries(
        FEATURE_ORDER.map((f, i) => [f, vector[i]]),
      ),
      feature_vector: vector,
      imputed_features: imputed,
      prediction: null,
    });
  } catch (error) {
    return res.status(500).json({ error: error.message });
  } finally {
    if (req.file?.path) await fs.unlink(req.file.path).catch(() => {});
  }
});

module.exports = router;
