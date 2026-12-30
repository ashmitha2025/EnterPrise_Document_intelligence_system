
import pymupdf
import cv2
import numpy as np
import os
import pytesseract


def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    processed = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    return processed


def process_pdf(pdf_path):

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]

    output_folder = os.path.join("output", pdf_name)
    os.makedirs(output_folder, exist_ok=True)

    text_output_path = os.path.join(
        output_folder, "extracted_text.txt"
    )

    all_text = []

    try:
        with pymupdf.open(pdf_path) as pdf:

            print("Total pages:", pdf.page_count)

            for page_number, page in enumerate(pdf, start=1):

                print(f"\nProcessing page {page_number}...")

                # First try native PDF text extraction
                extracted_text = page.get_text("text").strip()

                if extracted_text:
                    print("Native text found.")

                else:
                    print("No native text. Running OCR...")

                    pixmap = page.get_pixmap(
                        dpi=300,
                        alpha=False
                    )

                    image_bytes = pixmap.tobytes("png")

                    image_array = np.frombuffer(
                        image_bytes, dtype=np.uint8
                    )

                    image = cv2.imdecode(
                        image_array, cv2.IMREAD_COLOR
                    )

                    if image is None:
                        print("Could not render page.")
                        continue

                    processed_image = preprocess_image(image)

                    extracted_text = pytesseract.image_to_string(
                        processed_image
                    ).strip()

                all_text.append(
                    f"\n--- Page {page_number} ---\n{extracted_text}"
                )

        full_text = "\n".join(all_text)

        with open(text_output_path, "w", encoding="utf-8") as file:
            file.write(full_text)

        print("\nPDF processing completed!")
        print("Extracted characters:", len(full_text))

        return {
            "text": full_text,
            "text_path": text_output_path,
            "image_paths": []
        }

    except Exception as e:
        print("Error processing PDF:", e)
        raise


if __name__ == "__main__":

    pdf_path = "../sample_documents/PYYTHON.pdf"

    result = process_pdf(pdf_path)

    print("\nExtracted text preview:")
    print(result["text"][:1000])
