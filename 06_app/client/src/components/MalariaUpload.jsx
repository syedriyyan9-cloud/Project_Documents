import { useState } from "react";
import { predictMalaria } from "../api";

export default function MalariaUpload() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFile = (f) => {
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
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
    </div>
  );
}
