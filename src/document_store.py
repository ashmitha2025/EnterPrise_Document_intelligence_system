
import json
import re
import uuid
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "data" / "uploads"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def create_chunks(text, filename, chunk_size=1000, overlap=150):

    chunks = []

    # Split text using the page markers added by ocr_processor.py
    pages = re.split(r"\n--- Page (\d+) ---\n", text)

    page_sections = []

    # The first part may contain text before the first page marker.
    if pages[0].strip():
        page_sections.append((1, pages[0].strip()))

    for index in range(1, len(pages), 2):
        page_number = int(pages[index])
        page_text = pages[index + 1].strip()

        if page_text:
            page_sections.append((page_number, page_text))

    for page_number, page_text in page_sections:

        start = 0

        while start < len(page_text):

            end = start + chunk_size
            chunk_text = page_text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "chunk_id": len(chunks) + 1,
                    "document_name": filename,
                    "page_number": page_number,
                    "text": chunk_text
                })

            if end >= len(page_text):
                break

            start = end - overlap

    return chunks


def save_document(result, filename, pdf_path):

    document_id = str(uuid.uuid4())

    chunks = create_chunks(
        result["extracted_text"],
        filename
    )

    record = {
        "document_id": document_id,
        "file_name": filename,
        "stored_pdf_path": str(pdf_path),
        "processed_at": datetime.now().isoformat(timespec="seconds"),
        "document_type": result["document_type"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "extracted_text": result["extracted_text"],
        "extracted_information": result["extracted_information"],
        "chunks": chunks
    }

    json_path = PROCESSED_DIR / f"{document_id}.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(record, file, indent=4, ensure_ascii=False)

    return record


def load_documents():

    documents = []

    for json_path in PROCESSED_DIR.glob("*.json"):

        try:
            with open(json_path, "r", encoding="utf-8") as file:
                record = json.load(file)

            documents.append(record)

        except (json.JSONDecodeError, OSError) as error:
            print(f"Could not load {json_path.name}: {error}")

    documents.sort(
        key=lambda item: item.get("processed_at", ""),
        reverse=True
    )

    return documents
