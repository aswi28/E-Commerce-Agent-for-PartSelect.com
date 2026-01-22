import React from "react";
import "./AgentOutput.css";

export default function PDFDownloadCard({ path }) {
  return (
    <div className="pdf-card">
      <p>Your product catalog is ready.</p>
      <a href={path} download>
        <button className="download-btn">Download PDF</button>
      </a>
    </div>
  );
}
