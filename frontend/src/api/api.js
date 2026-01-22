// src/api/api.js

const BASE_URL = process.env.REACT_APP_BACKEND_URL;

// Start a new agent session
export async function startSession() {
  try {
    const res = await fetch(`${BASE_URL}/start_session`, {
      method: "POST",
    });

    if (!res.ok) {
      throw new Error(`HTTP error ${res.status}`);
    }

    const data = await res.json();
    // { success, session_id, message }
    if (data.success && data.session_id) {
      // Store for later tabs/routes
      localStorage.setItem("session_id", data.session_id);
    }

    return data;
  } catch (err) {
    console.error("Start session failed:", err);
    return { success: false };
  }
}


// Send a user message to the agent graph
export const getAIMessage = async (userQuery) => {
  try {
    const res = await fetch(`${BASE_URL}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: userQuery.session_id,
        message: userQuery.message,
      }),
    });

    if (!res.ok) {
      throw new Error(`HTTP error ${res.status}`);
    }

    const data = await res.json();
    console.log(data)
    return {
      role: "assistant",
      content: data.reply || "",
      done: data.done || false,
    };

  } catch (error) {
    console.error("Error calling backend:", error);
    return {
      role: "assistant",
      content: "Unable to reach the backend.",
      done: false,
    };
  }
};


// End an existing session
export async function endSession(session_id) {
  try {
    const res = await fetch(`${BASE_URL}/end_session`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id }),
    });

    if (!res.ok) {
      throw new Error(`HTTP error ${res.status}`);
    }

    return await res.json();
  } catch (err) {
    console.error("End session failed:", err);
    return { success: false };
  }
}
