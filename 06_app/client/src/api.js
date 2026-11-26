import axios from "axios";

const API = axios.create({
  baseURL: "http://localhost:5000/api",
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
