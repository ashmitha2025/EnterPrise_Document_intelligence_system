
import pymupdf
import cv2
import numpy as np
import os


def preprocess_image(image):

    # 1. Convert BGR image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Apply adaptive thresholding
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
        print("PDF file not found!")
        return None

    # Create output folder using the PDF filename
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]

    output_folder = os.path.join("output", pdf_name)
    image_folder = os.path.join(output_folder, "processed_images")

    os.makedirs(image_folder, exist_ok=True)

    text_output_path = os.path.join(
        output_folder, "extracted_text.txt"
    )

    image_paths = []

    try:

        with pymupdf.open(pdf_path) as pdf:

            total_pages = pdf.page_count

            print("Total pages:", total_pages)

            with open(text_output_path, "w", encoding="utf-8") as text_file:

                for page_number, page in enumerate(pdf, start=1):

                    print(f"\nProcessing page {page_number}...")

                    # PHASE 1: Extract embedded/selectable text
                    extracted_text = page.get_text("text")

                    if extracted_text.strip():
                        print("Native text found")
                    else:
                        print("No native text found")

                    text_file.write(
                        f"\n--- Page {page_number} ---\n"
                    )
                    text_file.write(extracted_text)

                    # PHASE 2: Render the entire PDF page as an image
                    pixmap = page.get_pixmap(
                        dpi=200,
                        alpha=False
                    )

                    # Convert rendered image bytes into an OpenCV image
                    image_bytes = pixmap.tobytes("png")

                    image_array = np.frombuffer(
                        image_bytes, dtype=np.uint8
                    )

                    image = cv2.imdecode(
                        image_array, cv2.IMREAD_COLOR
                    )

                    if image is None:
                        print("Could not render page as an image")
                        continue

                    # Preprocess the page image
                    processed_image = preprocess_image(image)

                    # Save using a unique page number
                    image_name = f"page_{page_number:03d}.png"

                    image_path = os.path.join(
                        image_folder, image_name
                    )

                    cv2.imwrite(image_path, processed_image)

                    image_paths.append(image_path)

                    print("Processed image saved:", image_path)

        print("\nPDF processing completed!")
        print("Extracted text:", text_output_path)
        print("Processed images:", len(image_paths))

        return {
            "text_path": text_output_path,
            "image_paths": image_paths
        }

    except Exception as e:
        print("Error processing PDF:", e)
        return None


if __name__ == "__main__":

    pdf_path = "../sample_documents/PYYTHON.pdf"

    result = process_pdf(pdf_path)

    if result is not None:

        print("\nFiles ready for the next phase:")

        print("Text file:", result["text_path"])

        for image in result["image_paths"]:
            print("Image:", image)

