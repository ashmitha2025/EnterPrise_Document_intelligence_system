
import pymupdf
import os


def extract_pdf_text(pdf_path):

    if not os.path.exists(pdf_path):
        print("PDF file not found!")
        return

    extracted_pages = []

    try:
        with pymupdf.open(pdf_path) as pdf:

            total_pages = pdf.page_count

            print("Total pages:", total_pages)

            for page_number, page in enumerate(pdf, start=1):

                text = page.get_text("text")

                if text.strip():
                    print(f"\nPage {page_number}: Text extracted")
                else:
                    print(f"\nPage {page_number}: No text found")

                extracted_pages.append(text)

        return extracted_pages

    except Exception as e:
        print("Error while processing PDF:", e)
        return None


def save_extracted_text(pages, output_path):

    if pages is None:
        return

    with open(output_path, "w", encoding="utf-8") as file:

        for page_number, text in enumerate(pages, start=1):

            file.write(f"\n--- Page {page_number} ---\n")
            file.write(text)

    print("\nExtracted text saved successfully!")


if __name__ == "__main__":

    pdf_path = "../sample_documents/PYYTHON.pdf"

    pages = extract_pdf_text(pdf_path)

    if pages is not None:
        save_extracted_text(pages, "extracted_text.txt")
