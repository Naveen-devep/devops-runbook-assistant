
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.vector_store_service import search_similar_chunks


router = APIRouter(
    prefix="/search",
    tags=["Search"]
)


class SearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        description="Question or search text"
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of relevant chunks to retrieve"
    )


@router.post("/")
def search_documents(request: SearchRequest):

    try:
        # Step 1: Search ChromaDB
        results = search_similar_chunks(
            query=request.query,
            top_k=request.top_k
        )

        # Step 2: Prepare response
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        retrieved_chunks = []

        # Step 3: Format retrieved chunks
        for index, text in enumerate(documents):

            retrieved_chunks.append({
                "rank": index + 1,
                "text": text,
                "metadata": metadatas[index],
                "distance": distances[index]
            })

        # Step 4: Return search results
        return {
            "query": request.query,
            "total_results": len(retrieved_chunks),
            "results": retrieved_chunks
        }

    except Exception as error:

        print("Document search error:", str(error))

        raise HTTPException(
            status_code=500,
            detail="Document search failed"
        )
