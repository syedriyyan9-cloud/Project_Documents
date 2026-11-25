const express = require("express");
const multer = require("multer");

const router = express.Router();
const upload = multer({ dest: "uploads/" });

router.post("/predict/malaria", upload.single("image"), (req, res) => {
  if (!req.file) return res.status(400).json({ error: "No image uploaded" });

  // Placeholder: return a fake prediction
  res.json({
    prediction: "Parasitized",
    confidence: 0.95,
    note: "This is a placeholder. TFLite inference to be added.",
  });
});

module.exports = router;
