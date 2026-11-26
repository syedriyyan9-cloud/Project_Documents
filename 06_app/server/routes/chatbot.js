const express = require("express");
const OpenAI = require("openai");

const router = express.Router();

const openai = new OpenAI({
  apiKey: process.env.GROQ_API_KEY,
  baseURL: "https://api.groq.com/openai/v1",
});

const SYSTEM_PROMPT = `You are a helpful medical assistant for a dengue and malaria screening app.
You can answer general questions about symptoms, prevention, and the CBC markers used by the app.
Do NOT provide a medical diagnosis. If the user describes symptoms, advise them to consult a doctor
and suggest they use the app's upload features (CBC PDF for dengue, blood smear image for malaria).
Keep replies concise (under 150 words).`;

router.post("/chat", async (req, res) => {
  try {
    const { messages } = req.body;

    if (!Array.isArray(messages) || messages.length === 0) {
      return res.status(400).json({ error: "messages array is required" });
    }

    // Basic validation — each message must have role + content
    for (const m of messages) {
      if (!m.role || !m.content) {
        return res
          .status(400)
          .json({ error: "Each message needs role and content" });
      }
    }

    const chatMessages = [
      { role: "system", content: SYSTEM_PROMPT },
      ...messages,
    ];

    const completion = await openai.chat.completions.create({
      model: "openai/gpt-oss-20b", // was "llama-3.1-8b-instant"
      messages: chatMessages,
      temperature: 0.7,
      max_tokens: 300,
    });

    const reply = completion.choices[0].message;
    return res.json({ message: reply });
  } catch (error) {
    console.error("Chatbot error:", error.message);
    return res.status(500).json({ error: error.message });
  }
});

module.exports = router;
