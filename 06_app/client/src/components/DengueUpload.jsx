import { useState } from "react";
import { predictDengue } from "../api";

export default function DengueUpload() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleSubmit = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await predictDengue(file);
      setResult(res.data);
    } catch (e) {
      setError(e.response?.data?.error || e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="card">
      <h2>Dengue — CBC Report</h2>
      <input
        type="file"
        accept=".pdf"
        onChange={(e) => setFile(e.target.files[0])}
      />
      <button onClick={handleSubmit} disabled={!file || loading}>
        {loading ? "Analyzing..." : "Predict Dengue"}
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
          <details>
            <summary>Extracted features</summary>
            <pre>{JSON.stringify(result.extracted, null, 2)}</pre>
          </details>
        </div>
      )}
    </div>
  );
}
