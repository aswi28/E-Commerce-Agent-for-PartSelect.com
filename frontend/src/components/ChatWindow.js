import React, { useState, useEffect, useRef } from "react";
import "./ChatWindow.css";
import { getAIMessage, endSession } from "../api/api";
import MessageRenderer from "./MessageRenderer.js";  
import { useParams, useNavigate } from "react-router-dom";

function ChatWindow() {
  const { sessionId: sessionIdFromUrl } = useParams();
  const navigate = useNavigate();

  const storedSession = localStorage.getItem("session_id");
  const SESSION_ID = sessionIdFromUrl || storedSession;

  useEffect(() => {
    if (!SESSION_ID) navigate("/");
  }, [SESSION_ID, navigate]);

  const defaultMessage = [
    {
      role: "assistant",
      content: {
        type: "plaintext",
        message:
          "Welcome to Part Select. What do you want me to look for you today?"
      }
    }
  ];

  const [messages, setMessages] = useState(defaultMessage);
  const [input, setInput] = useState("");
  const [chatEnded, setChatEnded] = useState(false);
  const [loading, setLoading] = useState(false);

  // Auto-scroll
  const bottomRef = useRef(null);
  const scrollToBottom = () => bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  useEffect(scrollToBottom, [messages]);

  // ---- SEND MESSAGE ----
  const handleSend = async (text) => {
    if (!text.trim() || chatEnded || !SESSION_ID) return;

    setLoading(true);
    setMessages((prev) => [
      ...prev,
      { role: "user", content: { type: "plaintext", message: text } }
    ]);

    setInput("");

    const response = await getAIMessage({ session_id: SESSION_ID, message: text });

    let parsed = response.content;

    if (typeof parsed === "string") {
      try {
        parsed = JSON.parse(parsed);
      } catch (_) {
        parsed = { type: "plaintext", message: parsed };
      }
    }

    setMessages((prev) => [
      ...prev,
      { role: "assistant", content: parsed }
    ]);

    if (response.done) {
      setChatEnded(true);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: {
            type: "plaintext",
            message: "Chat has ended. Start a new session on the home page."
          }
        }
      ]);
    }

    setLoading(false);
  };

  // ---- END CHAT ----
  const handleEndChatClick = async () => {
    if (!SESSION_ID) return;

    await endSession(SESSION_ID);
    localStorage.removeItem("session_id");

    setChatEnded(true);
    navigate("/");
  };

  return (
    <div className="messages-container">
      
      {/* MESSAGE LIST */}
      {messages.map((msg, idx) => (
        <div key={idx} className={`${msg.role}-message-container`}>
          <div className={`message ${msg.role}-message`}>
            <MessageRenderer message={msg.content} />
          </div>
        </div>
      ))}

      <div ref={bottomRef} />

      {/* INPUT BAR */}
      <div className="input-area">
        <input
          value={input}
          disabled={chatEnded || loading}
          placeholder={
            chatEnded
              ? "Chat has ended."
              : "Ask about fridge/dishwasher parts, troubleshooting, compatibility."
          }
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleSend(input)}
        />

        <button onClick={() => handleSend(input)} disabled={loading || chatEnded}>
          {loading ? "Sending..." : "Send"}
        </button>

        <button
          style={{ marginLeft: "8px", backgroundColor: "#777" }}
          onClick={handleEndChatClick}
        >
          End Chat
        </button>
      </div>
    </div>
  );
}

export default ChatWindow;
