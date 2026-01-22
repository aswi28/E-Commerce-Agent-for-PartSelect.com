import React from "react";
import PartCard from "./PartCard.js";
import "./AgentOutput.css";

export default function ProductGrid({ products }) {
  if (!products || !products.length) {
    return <p>No products found.</p>;
  }

  return (
    <div className="product-grid">
      {products.map((item, index) => (
        <PartCard key={index} part={item} />
      ))}
    </div>
  );
}

