
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.rag_service import ask_runbook_question

router = APIRouter(prefix="/ask", tags=["RAG Assistant"])


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        description="Ask a question about uploaded DevOps runbooks"
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of relevant chunks to retrieve"
    )


@router.post("/")
def ask_question(request: AskRequest):
    try:
        result = ask_runbook_question(
            question=request.question,
            top_k=request.top_k
        )

        return result

    except Exception as error:
        print("RAG question error:", str(error))

        raise HTTPException(
            status_code=500,
            detail="Failed to generate an answer"
        )
