import axios from "axios";

const API = axios.create({
  baseURL: "https://project-dengue-malaria-detection.onrender.com/api",
  // baseURL: "http://localhost:5000/api",
});

export const predictDengue = (file) => {
  const form = new FormData();
  form.append("report", file);
  return API.post("/predict/dengue", form);
};

export const predictMalaria = (file) => {
  const form = new FormData();
  form.append("image", file);
  return API.post("/predict/malaria", form);
};

export const sendChat = (messages) => API.post("/chat", { messages });
export const predictMalariaGradcam = (
  file,
  model = "shufflenetv2",
  targetClass = 1,
) => {
  const form = new FormData();
  form.append("image", file);
  form.append("model", model);
  form.append("target_class", String(targetClass));
  return API.post("/gradcam/malaria", form);
};
