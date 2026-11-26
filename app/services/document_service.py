
from pathlib import Path
import pymupdf
import re


def extract_pdf_text(file_path: Path) -> str:
    """Extract text from all pages of a PDF."""

    extracted_pages = []

    with pymupdf.open(file_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            page_text = page.get_text("text")

            if page_text.strip():
                extracted_pages.append(page_text)

    return "\n".join(extracted_pages)


def extract_markdown_text(file_path: Path) -> str:
    """Extract text from a Markdown file."""

    return file_path.read_text(encoding="utf-8")


def extract_document_text(file_path: Path) -> str:
    """Identify document format and extract its content."""

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return extract_pdf_text(file_path)

    elif extension == ".md":
        return extract_markdown_text(file_path)

    else:
        raise ValueError("Unsupported document format")

def clean_text(text: str) -> str:
    """
    Clean extracted document text before chunking.
    """

    # Normalize Windows and Mac line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove null characters
    text = text.replace("\x00", "")

    # Remove trailing spaces from each line
    lines = [line.rstrip() for line in text.split("\n")]

    text = "\n".join(lines)

    # Replace excessive blank lines with maximum two
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
