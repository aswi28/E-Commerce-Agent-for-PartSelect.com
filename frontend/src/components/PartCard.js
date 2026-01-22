import React from "react";
import "./AgentOutput.css";

export default function PartCard({ part }) {
  return (
    <div className="part-card">
      <h3 className="part-title">{part.name || part.model}</h3>

      {part.price && (
        <p className="part-price">${part.price}</p>
      )}

      <div className="part-meta">
        {part.model && <p>Model: {part.model}</p>}
        {part.rating && <p>Rating: ⭐ {part.rating}</p>}
        {part.availability && <p>Status: {part.availability}</p>}
        {part.part_number && <p>Part #: {part.part_number}</p>}
      </div>
    </div>
  );
}
