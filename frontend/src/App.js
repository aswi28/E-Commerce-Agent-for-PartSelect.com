// App.js
import React from "react";
import { BrowserRouter as Router, Routes, Route } from "react-router-dom";

import AgentStart from "./components/agentstart";
import ChatWindow from "./components/ChatWindow";
import NotFound from "./components/NotFound";  // optional but recommended

export default function App() {
  return (
    <Router>
      <Routes>
        {/* Home / Start Page */}
        <Route path="/" element={<AgentStart />} />

        {/* Chat Window */}
        <Route path="/chat/:sessionId" element={<ChatWindow />} />

        {/* Catch-all route */}
        <Route path="*" element={<NotFound />} />
      </Routes>
    </Router>
  );
}
