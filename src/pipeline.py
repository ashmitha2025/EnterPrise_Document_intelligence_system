
from pathlib import Path

from ocr_processor import process_pdf
from text_cleaning import clean_text
from document_classifier import predict_document
from information_extraction import (
    extract_information,
    save_extracted_information
)


def process_document(pdf_path):

    # 1. Extract text and perform OCR when needed
    extraction_result = process_pdf(pdf_path)
    extracted_text = extraction_result["text"]

    if not extracted_text.strip():
        raise ValueError("No text could be extracted.")

    # 2. Clean text
    cleaned_text = clean_text(extracted_text)

    # 3. Classify document
    classification_result = predict_document(cleaned_text)

    # 4. Extract fields based on predicted category
    extracted_information = extract_information(
        extracted_text,
        classification_result["document_type"]
    )

    # 5. Save extracted information
    saved_path = save_extracted_information(
        extracted_information,
        filename=Path(pdf_path).stem + "_fields.json"
    )

    return {
        "file": str(pdf_path),
        "document_type": classification_result["document_type"],
        "confidence": classification_result["confidence"],
        "probabilities": classification_result["probabilities"],
        "extracted_text": extracted_text,
        "extracted_information": extracted_information,
        "saved_fields_path": saved_path
    }


if __name__ == "__main__":

    project_dir = Path(__file__).resolve().parent.parent
    pdf_path = project_dir / "sample_documents" / "PYYTHON.pdf"

    result = process_document(pdf_path)

    print("\n" + "=" * 45)
    print("DOCUMENT CLASSIFICATION")
    print("=" * 45)

    print("Type:", result["document_type"])
    print("Confidence:", round(result["confidence"], 4))

    print("\nPROBABILITIES")

    for label, probability in result["probabilities"].items():
        print(f"{label}: {probability:.4f}")

    print("\nEXTRACTED INFORMATION")

    for key, value in result["extracted_information"]["fields"].items():
        print(f"{key}: {value}")

    if "total_validation" in result["extracted_information"]:
        print("\nTOTAL VALIDATION")
        print(result["extracted_information"]["total_validation"])

    print("\nSaved fields:", result["saved_fields_path"])
