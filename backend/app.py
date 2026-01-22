
import uuid
from typing import Optional, List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, BaseMessage
from langgraph.types import Command
from graph import graph  

import json
# ============================================================
# ---------------------- FASTAPI APP -------------------------
# ============================================================

app = FastAPI()

# Allow your React frontend (localhost:3000) to talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost:3000"] if you want to restrict
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# --------------------- Pydantic Models ----------------------
# ============================================================

class StartSessionResponse(BaseModel):
    success: bool
    session_id: str
    message: Optional[str] = None  # initial assistant message (if any)


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    success: bool
    reply: dict          # now structured JSON
    done: bool = False  
    messages: Optional[List[dict]] = None



class EndSessionRequest(BaseModel):
    session_id: str


# ============================================================
# --------------------- Helper Functions ---------------------
# ============================================================

def _initial_state() -> dict:
    """Initial AgentState for a new conversation."""
    return {
        "messages": [],
        "is_complete_query": False,
        "is_correct_query": False,
        "plan": None,
        "query": None,
        "tool_calls": None,
        
    }

def _serialize_messages(msgs):
    """Convert LangChain HumanMessage/AIMessage objects into dicts for Pydantic."""
    out = []
    for m in msgs:
        role = getattr(m, "role", None)
        content = getattr(m, "content", "")

        out.append({
            "role": role,
            "content": content
        })

    return out

def _extract_assistant_reply(state: dict) -> dict:
    """
    Extract the LAST assistant message from state['messages']
    and convert its content (string) into structured JSON.
    """
    msgs = state.get("messages", [])
    if not msgs:
        return {"type": "plaintext", "message": ""}

    for m in reversed(msgs):
        if isinstance(m, AIMessage):
            raw = m.content 
            try:
                parsed = json.loads(raw) 
                return parsed
            except Exception:
                return {"type": "plaintext", "message": raw}

    return {"type": "plaintext", "message": ""}







@app.post("/start_session", response_model=StartSessionResponse)
def start_session():
    """
    Create a new session_id and run the graph until the first interrupt.

    Frontend:
      - call this when user clicks "Start Agent"
      - store returned session_id in localStorage
      - then navigate to /chat and use that session_id for /chat calls
    """
    session_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}

 
    result = graph.invoke(_initial_state(), config=config)


    initial_msg = None
    if "__interrupt__" in result:
       
        intr = result["__interrupt__"][0]
        initial_msg = str(getattr(intr, "value", ""))

    return StartSessionResponse(
        success=True,
        session_id=session_id,
        message=initial_msg,
    )
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    session_id = req.session_id
    config = {"configurable": {"thread_id": session_id}}
    if graph.checkpointer.get(config) is None:
        return ChatResponse(success=False, reply={}, done=True, messages=[])
    result = graph.invoke(Command(resume=req.message), config=config)
    print(result)
    structured_reply = _extract_assistant_reply(result)

    return ChatResponse(
        success=True,
        reply=structured_reply,
        done=False
    )




@app.post("/end_session")
def end_session(req: EndSessionRequest):
    """
    End chat session and delete its state from MemorySaver.
    """
    session_id = req.session_id

    # Delete all checkpoints for this thread
    try:
        graph.checkpointer.delete(session_id)
    except Exception as e:
        # If the session doesn't exist, we simply ignore and return success
        print(f"Could not delete checkpoint for session {session_id}: {e}")

    return {"success": True, "session_id": session_id}

