const express = require("express");
const cors = require("cors");
require("dotenv").config();

const dengueRouter = require("./routes/dengue");
const malariaRouter = require("./routes/malaria");
const chatbotRouter = require("./routes/chatbot");
const gradcamRouter = require("./routes/gradcam");

const app = express();
const PORT = process.env.PORT || 5000;

app.use(cors());
app.use(express.json());

app.get("/api/health", (req, res) => {
  res.json({ status: "ok", message: "Server is running" });
});

app.use("/api", dengueRouter);
app.use("/api", malariaRouter);
app.use("/api", gradcamRouter);
app.use("/api", chatbotRouter);

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
});
