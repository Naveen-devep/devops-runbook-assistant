
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, UploadFile, File, HTTPException
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models import Document, DocumentChunk

from app.services.document_service import (
    extract_document_text,
    clean_text
)

from app.services.chunking_service import chunk_text

from app.services.vector_store_service import (
    store_document_chunks,
    delete_document_chunks
)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

# Backend directory
BACKEND_DIR = Path(__file__).resolve().parents[2]

# Upload directory
UPLOAD_DIR = BACKEND_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
ALLOWED_EXTENSIONS = {".pdf", ".md"}
MAX_FILE_SIZE = 10 * 1024 * 1024

CHUNK_SIZE = 550
CHUNK_OVERLAP = 50


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    file_path = None
    document_id = uuid4()
    db: Session = SessionLocal()

    vectors_attempted = False

    try:
        # Step 1: Validate filename
        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="Filename is required"
            )

        # Step 2: Validate extension
        extension = Path(file.filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Only PDF and Markdown files are allowed"
            )

        # Step 3: Generate unique filename
        saved_filename = f"{document_id}{extension}"
        file_path = UPLOAD_DIR / saved_filename

        # Step 4: Save uploaded file
        file_size = 0

        with file_path.open("wb") as destination:

            while True:
                file_data = await file.read(1024 * 1024)

                if not file_data:
                    break

                file_size += len(file_data)

                if file_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File size exceeds 10 MB"
                    )

                destination.write(file_data)

        # Step 5: Extract document text
        extracted_text = extract_document_text(file_path)

        # Step 6: Clean extracted text
        cleaned_text = clean_text(extracted_text)

        if not cleaned_text:
            raise HTTPException(
                status_code=422,
                detail="No readable text found"
            )

        # Step 7: Generate overlapping chunks
        chunks = chunk_text(
            cleaned_text,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="Unable to generate document chunks"
            )

        # Step 8: Prepare document database record
        document = Document(
            id=document_id,
            filename=file.filename,
            file_path=str(file_path),
            file_type=extension.lstrip("."),
            file_size=file_size,
            total_characters=len(cleaned_text),
            total_chunks=len(chunks),
            status="processed"
        )

        db.add(document)

        # Step 9: Prepare chunk database records
        for item in chunks:

            document_chunk = DocumentChunk(
                document_id=document_id,
                chunk_index=item["chunk_index"],
                start_char=item["start_char"],
                end_char=item["end_char"],
                chunk_text=item["text"]
            )

            db.add(document_chunk)

        # Step 10: Generate embeddings and store vectors
        vectors_attempted = True

        stored_vectors = store_document_chunks(
            document_id=str(document_id),
            chunks=chunks
        )

        # Step 11: Save PostgreSQL records
        db.commit()

        # Step 12: Return upload results
        return {
            "message": "Document uploaded and processed successfully",
            "document_id": str(document_id),
            "filename": file.filename,
            "file_size": file_size,
            "extracted_characters": len(extracted_text),
            "cleaned_characters": len(cleaned_text),
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "total_chunks": len(chunks),
            "database_status": "saved",
            "vector_database_status": "saved",
            "stored_vectors": stored_vectors,
            "chunks_preview": [
                {
                    "chunk_index": item["chunk_index"],
                    "start_char": item["start_char"],
                    "end_char": item["end_char"],
                    "text": item["text"][:200]
                }
                for item in chunks[:3]
            ]
        }

    except HTTPException:
        db.rollback()

        if vectors_attempted:
            try:
                delete_document_chunks(str(document_id))
            except Exception as cleanup_error:
                print("Vector cleanup error:", str(cleanup_error))

        if file_path:
            file_path.unlink(missing_ok=True)

        raise

    except Exception as error:
        db.rollback()

        if vectors_attempted:
            try:
                delete_document_chunks(str(document_id))
            except Exception as cleanup_error:
                print("Vector cleanup error:", str(cleanup_error))

        if file_path:
            file_path.unlink(missing_ok=True)

        print("Document upload error:", str(error))

        raise HTTPException(
            status_code=500,
            detail="Document processing or database saving failed"
        )

    finally:
        db.close()
        await file.close()
