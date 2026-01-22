import React from "react";
import "./Suggestions.css";

export default function CorrectnessSuggestions({ data }) {
  if (!data?.suggestions?.length) return null;
  console.log("inside correctness suggestions")
  const title = data.usermessage;
  const suggestions = data.suggestions; 

  return (
    <div className="suggestion-box correctness">
      <div className="suggestion-title">
        {title}
      </div>

      <div className="suggestions-container">
        {suggestions.map((item, index) => (
          <div key={index} className="suggestion-pill">
            {item}
          </div>
        ))}
      </div>
    </div>
  );
}