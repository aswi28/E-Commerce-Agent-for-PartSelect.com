import React from "react";
import ProductGrid from "./ProductGrid.js";
import PDFDownloadCard from "./PDFDownload.js";
import "./AgentOutput.css";

export default function AgentOutputRenderer({ payload }) {
  const { message, data, phase } = payload;

  // Ignore execution-phase messages
  if (phase === "tool_calls") return null;

  // Try parsing message as JSON (LLM might send JSON strings)
  let parsedMessage = message;
  try {
    parsedMessage = JSON.parse(message);
  } catch (_) {}

  // CASE 1: PDF DOWNLOAD
  if (data?.pdf_path) {
    return <PDFDownloadCard path={data.pdf_path} />;
  }

  // CASE 2: PRODUCT LIST
  if (data?.results && Array.isArray(data.results)) {
    return <ProductGrid products={data.results} />;
  }

  // CASE 3: FINAL TEXT RESPONSE
  return (
    <div className="agent-final-text">
      {typeof parsedMessage === "string"
        ? parsedMessage
        : JSON.stringify(parsedMessage, null, 2)}
    </div>
  );
}
