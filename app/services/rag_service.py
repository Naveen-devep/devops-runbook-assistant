
from app.services.vector_store_service import search_similar_chunks
from app.services.llm_service import generate_answer


def ask_runbook_question(question: str, top_k: int = 3):
    """
    Retrieve relevant runbook chunks from ChromaDB
    and generate an answer using OpenAI.
    """

    # Step 1: Retrieve relevant chunks from ChromaDB
    results = search_similar_chunks(
        query=question,
        top_k=top_k
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    # Step 2: Check whether relevant documents were found
    if not documents:
        return {
            "question": question,
            "answer": "No relevant information was found in the uploaded runbooks.",
            "sources": []
        }

    # Step 3: Prepare context for the OpenAI model
    context_parts = []
    sources = []

    for index, document_text in enumerate(documents):
        metadata = metadatas[index]

        context_parts.append(
            f"Source {index + 1}:\n{document_text}"
        )

        sources.append({
            "rank": index + 1,
            "document_id": metadata.get("document_id"),
            "chunk_index": metadata.get("chunk_index"),
            "distance": distances[index]
        })

    context = "\n\n".join(context_parts)

    # Step 4: Generate an answer using OpenAI
    answer = generate_answer(
        question=question,
        context=context
    )

    # Step 5: Return the answer and source information
    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }
