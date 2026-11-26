
from fastapi import FastAPI

from app.api.documents import router as documents_router
from app.api.search import router as search_router
from app.api.ask import router as ask_router


app = FastAPI(
    title="DevOps Runbook Assistant",
    description="AI-powered DevOps Knowledge Assistant",
    version="1.0.0"
)


@app.get("/")
def home():
    return {"message": "DevOps Runbook Assistant"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


# Register document upload routes
app.include_router(documents_router)

# Register semantic search routes
app.include_router(search_router)

# Register RAG assistant routes
app.include_router(ask_router)
