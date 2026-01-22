// src/components/NotFound.js
import React from "react";
import { Link } from "react-router-dom";

export default function NotFound() {
  return (
    <div style={{ padding: "40px", textAlign: "center" }}>
      <h2>404 — Page Not Found</h2>
      <p>The page you’re looking for doesn’t exist.</p>
      <Link to="/" style={{ color: "#0077cc" }}>
        Back to Home
      </Link>
    </div>
  );
}
