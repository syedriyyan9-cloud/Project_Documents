// server/routes/gradcam.js
const express = require("express");
const multer = require("multer");
const fs = require("fs/promises");
const axios = require("axios");
const FormData = require("form-data");

const router = express.Router();
const upload = multer({ dest: "uploads/" });

const GRADCAM_URL = process.env.GRADCAM_URL || "http://localhost:8000";
// In production on Render, set GRADCAM_URL to the deployed FastAPI service URL.

router.post("/gradcam/malaria", upload.single("image"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No image uploaded" });

    const modelName = req.body.model || "shufflenetv2";
    const targetClass = req.body.target_class || "1";

    // Forward the uploaded image to the FastAPI Grad-CAM service
    const form = new FormData();
    form.append("file", await fs.readFile(req.file.path), {
      filename: req.file.originalname || "image.png",
      contentType: req.file.mimetype || "image/png",
    });
    form.append("model_name", modelName);
    form.append("target_class", targetClass);

    const response = await axios.post(`${GRADCAM_URL}/gradcam`, form, {
      headers: form.getHeaders(),
      maxBodyLength: Infinity,
      timeout: 180000, // cold start can be slow on Render free tier
    });

    return res.json(response.data);
  } catch (error) {
    const detail =
      error.response?.data?.detail ||
      error.response?.data?.error ||
      error.message;
    return res.status(500).json({ error: detail });
  } finally {
    if (req.file?.path) await fs.unlink(req.file.path).catch(() => {});
  }
});

module.exports = router;
