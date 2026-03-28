from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from agent.graph import app as agent_app

api = FastAPI(
    title="FinSight API",
    description="Intelligent Financial Research Assistant powered by LangGraph and RAG",
    version="1.0.0"
)

class ChatRequest(BaseModel):
    question: str
    thread_id: Optional[str] = "default"

class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list
    thread_id: str

@api.get("/health")
def health():
    return {"status": "healthy", "service": "FinSight API"}


@api.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        result = agent_app.invoke(
            {"question": request.question},
            config={"configurable": {"thread_id": request.thread_id}}
        )
        return ChatResponse(
            question=request.question,
            answer=result["answer"],
            sources=result.get("sources", []),
            thread_id=request.thread_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:api", host="0.0.0.0", port=8000, reload=True)