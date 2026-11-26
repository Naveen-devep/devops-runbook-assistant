
import uuid

from sqlalchemy import (
    Column,
    String,
    Text,
    BigInteger,
    Integer,
    DateTime,
    ForeignKey,
    UniqueConstraint,
    Index,
    func
)

from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from app.database import Base


# ==========================================
# DOCUMENTS TABLE
# ==========================================

class Document(Base):

    __tablename__ = "documents"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )

    filename = Column(
        String(255),
        nullable=False
    )

    file_path = Column(
        Text,
        nullable=True
    )

    file_type = Column(
        String(20),
        nullable=True
    )

    file_size = Column(
        BigInteger,
        nullable=True
    )

    total_characters = Column(
        Integer,
        nullable=True
    )

    total_chunks = Column(
        Integer,
        default=0
    )

    status = Column(
        String(30),
        default="uploaded"
    )

    created_at = Column(
        DateTime,
        server_default=func.now()
    )

    # Relationship with document_chunks table
    chunks = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True
    )

    __table_args__ = (
        Index("idx_documents_filename", "filename"),
    )


# ==========================================
# DOCUMENT CHUNKS TABLE
# ==========================================

class DocumentChunk(Base):

    __tablename__ = "document_chunks"

    id = Column(
        BigInteger,
        primary_key=True,
        autoincrement=True
    )

    document_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "documents.id",
            ondelete="CASCADE",
            name="fk_document"
        ),
        nullable=False
    )

    chunk_index = Column(
        Integer,
        nullable=False
    )

    start_char = Column(
        Integer,
        nullable=True
    )

    end_char = Column(
        Integer,
        nullable=True
    )

    chunk_text = Column(
        Text,
        nullable=False
    )

    created_at = Column(
        DateTime,
        server_default=func.now()
    )

    # Relationship with documents table
    document = relationship(
        "Document",
        back_populates="chunks"
    )

    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "chunk_index",
            name="unique_document_chunk"
        ),

        Index(
            "idx_chunks_document_id",
            "document_id"
        ),

        Index(
            "idx_chunks_document_index",
            "document_id",
            "chunk_index"
        ),
    )
