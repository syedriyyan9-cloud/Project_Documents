import { useState } from "react";
import { predictMalaria, predictMalariaGradcam } from "../api";

export default function MalariaUpload() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Grad-CAM state
  const [gradcamModel, setGradcamModel] = useState("shufflenetv2");
  const [gradcamResult, setGradcamResult] = useState(null);
  const [gradcamLoading, setGradcamLoading] = useState(false);
  const [gradcamError, setGradcamError] = useState(null);

  const handleFile = (f) => {
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
    setGradcamResult(null);
    setGradcamError(null);
  };

  const handleSubmit = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await predictMalaria(file);
      setResult(res.data);
    } catch (e) {
      setError(e.response?.data?.error || e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleGradcam = async () => {
    if (!file) return;
    setGradcamLoading(true);
    setGradcamError(null);
    try {
      const res = await predictMalariaGradcam(file, gradcamModel, 1);
      setGradcamResult(res.data);
    } catch (e) {
      setGradcamError(e.response?.data?.error || e.message);
    } finally {
      setGradcamLoading(false);
    }
  };

  return (
    <div className="card">
      <h2>Malaria — Blood Smear Image</h2>
      <input
        type="file"
        accept="image/*"
        onChange={(e) => handleFile(e.target.files[0])}
      />
      {preview && (
        <img
          src={preview}
          alt="preview"
          style={{ maxWidth: 200, marginTop: 10 }}
        />
      )}
      <button onClick={handleSubmit} disabled={!file || loading}>
        {loading ? "Analyzing..." : "Predict Malaria"}
      </button>
      {error && <p className="error">{error}</p>}
      {result && (
        <div className="result">
          <p>
            <strong>Model:</strong> {result.model}
          </p>
          <p>
            <strong>Prediction:</strong> {result.prediction.label}
          </p>
          <p>
            <strong>Confidence:</strong>{" "}
            {(result.prediction.confidence * 100).toFixed(1)}%
          </p>
          <p>
            Parasitized:{" "}
            {(result.prediction.probabilities.Parasitized * 100).toFixed(1)}%
          </p>
          <p>
            Uninfected:{" "}
            {(result.prediction.probabilities.Uninfected * 100).toFixed(1)}%
          </p>
        </div>
      )}

      {/* ============ Grad-CAM section ============ */}
      <hr style={{ margin: "16px 0" }} />
      <h3>Explainability (Grad-CAM)</h3>
      <label>
        Model:{" "}
        <select
          value={gradcamModel}
          onChange={(e) => setGradcamModel(e.target.value)}
        >
          <option value="shufflenetv2">ShuffleNetV2</option>
          <option value="twolayercnn">TwoLayerCNN</option>
          <option value="yolo11n_cls">YOLOv11n-cls</option>
          <option value="yolo8n_cls">YOLOv8n-cls</option>
          {/* MobileNetV3 needs a PyTorch .pth; omit until re-exported */}
        </select>
      </label>
      <button onClick={handleGradcam} disabled={!file || gradcamLoading}>
        {gradcamLoading ? "Generating Grad-CAM..." : "View Grad-CAM"}
      </button>
      {gradcamError && <p className="error">{gradcamError}</p>}
      {gradcamResult && (
        <div className="gradcam-result">
          <img
            src={`data:image/jpeg;base64,${gradcamResult.heatmap_base64}`}
            alt="Grad-CAM heatmap"
            style={{ maxWidth: 300, marginTop: 10, borderRadius: 6 }}
          />
          <p style={{ fontSize: 12, color: "#555" }}>
            Red/yellow = regions the model used for the prediction. Bounding
            boxes: {gradcamResult.bounding_boxes?.length ?? 0}
          </p>
        </div>
      )}
    </div>
  );
}
