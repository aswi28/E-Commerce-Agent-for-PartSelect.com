import React from "react";
import CompletenessSuggestions from "./CompletenessSuggestions.js";
import CorrectnessSuggestions from "./CorrectnessSugesstions.js";
import AgentOutputRenderer from "./AgentOutputRender.js";
import "./MessageRenderer.css";

export default function MessageRenderer({ message }) {
  if (!message || typeof message !== "object") {
    return <p>{String(message)}</p>;
  }

  switch (message.type) {
    case "list_actions_completeness":
      return <CompletenessSuggestions data={message.data} />;

    case "list_actions_correctness":
      return <CorrectnessSuggestions data={message.data} />;

    case "agent_output":
      return <AgentOutputRenderer payload={message} />;

    case "plaintext":
    default:
      return <p className="assistant-text">{message.message}</p>;
  }
}
