
import React, { useState } from "react";
import "./agentstart.css";
import { startSession } from "../api/api";

export default function AgentStart() {
  const [loading, setLoading] = useState(false);

  const handleStart = async () => {
    setLoading(true);
    const res = await startSession();
    console.log(res);
    if (res.success) {
      window.location.href = `/chat/${res.session_id}`;

    } else {
      alert("Failed to start agent.");
    }

    setLoading(false);
  };

  return (
    <div className="start-container">
      <div className="start-card">
        <h2 className="start-title">PartSelect Agent</h2>
        <p className="start-subtitle">Click below to begin the agent.</p>

        <button
          onClick={handleStart}
          disabled={loading}
          className="start-button"
        >
          {loading ? "Starting..." : "Start Agent"}
        </button>
      </div>
    </div>
  );
}
