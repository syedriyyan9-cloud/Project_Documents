const express = require("express");
const cors = require("cors");
const dotenv = require("dotenv");
const dengueRouter = require("./routes/dengue.js");
const malariaRouter = require("./routes/malaria.js");

dotenv.config();

const app = express();
const PORT = process.env.PORT || 5000;

app.use(cors());
app.use(express.json());
app.use("/api", dengueRouter);
app.use("/api", malariaRouter);

// Health check endpoint, used to verify the server is running
app.get("/api/health", (req, res) => {
  res.json({ status: "ok", message: "Server is running" });
});

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
});
