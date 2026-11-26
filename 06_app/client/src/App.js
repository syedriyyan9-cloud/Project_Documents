import DengueUpload from "./components/DengueUpload.jsx";
import MalariaUpload from "./components/MalariaUpload.jsx";
import Chatbot from "./components/ChatBot.jsx";
import "./App.css";

export default function App() {
  return (
    <div style={{ maxWidth: 800, margin: "0 auto", padding: 20 }}>
      <h1>Malaria & Dengue Screening App</h1>
      <DengueUpload />
      <MalariaUpload />
      <Chatbot />
    </div>
  );
}
