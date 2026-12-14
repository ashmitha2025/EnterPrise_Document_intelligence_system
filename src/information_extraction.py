
import re
import json

from text_cleaning import clean_text


def find_value(pattern, text, flags=re.IGNORECASE):
    match = re.search(pattern, text, flags)
    return match.group(1).strip() if match else None


def extract_invoice_fields(raw_text):

    text = clean_text(raw_text)
    lines = text.splitlines()

    fields = {}

    # 1. Invoice number
    fields["invoice_number"] = find_value(
        r"^\s*Invoice(?:[ \t]+Number)?"
        r"[ \t]*(?:#|:|No\.?)[ \t]*"
        r"([A-Z0-9][A-Z0-9-]*)\s*$",
        text,
        re.IGNORECASE | re.MULTILINE
    )

    # 2. Receipt number
    fields["receipt_number"] = find_value(
        r"^\s*Receipt[ \t]*(?:#|No\.?|Number)"
        r"[ \t]*[:\-]?[ \t]*"
        r"([A-Z0-9][A-Z0-9-]*)\s*$",
        text,
        re.IGNORECASE | re.MULTILINE
    )

    # 3. Invoice date / Date paid
    fields["date"] = find_value(
        r"(?:Invoice Date|Date Paid|Date)"
        r"[ \t]*[:\-]?[ \t]*"
        r"([A-Za-z]+\s+\d{1,2},?\s+\d{4}"
        r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})",
        text
    )

    # 4. Amount paid: same-line format
    amount = find_value(
        r"Amount[ \t]+paid[ \t]*[:\-]?[ \t]*"
        r"\$?([\d,]+(?:\.\d{1,2})?)",
        text
    )

    # 5. Amount paid: value on next line
    if amount is None:
        amount = find_value(
            r"Amount[ \t]+paid[^\n]*\n[ \t]*"
            r"\$?([\d,]+(?:\.\d{1,2})?)",
            text
        )

    fields["amount_paid"] = amount

    # 6. Subtotal
    fields["subtotal"] = find_value(
        r"Subtotal[ \t]*[:\-]?[ \t]*\$?"
        r"([\d,]+(?:\.\d{1,2})?)",
        text
    )

    # 7. GST
    fields["gst"] = find_value(
        r"\bGST[ \t]*[:\-]?[ \t]*\$?"
        r"([\d,]+(?:\.\d{1,2})?)",
        text
    )

    # 8. Grand total
    fields["grand_total"] = find_value(
        r"Grand Total[ \t]*[:\-]?[ \t]*\$?"
        r"([\d,]+(?:\.\d{1,2})?)",
        text
    )

    # 9. Payment method
    payment = re.search(
        r"\b(MasterCard|Visa|American Express|Discover|UPI)"
        r"(?:[ \t]*[-–—][ \t]*(\d{4}))?",
        text,
        re.IGNORECASE
    )

    fields["payment_method"] = (
        payment.group(1) if payment else None
    )

    fields["card_last_four"] = (
        payment.group(2) if payment else None
    )

    # 10. Customer name
    fields["customer_name"] = find_value(
        r"^\s*Customer[ \t]*:[ \t]*(.+?)\s*$",
        text,
        re.IGNORECASE | re.MULTILINE
    )

    return fields


if __name__ == "__main__":

    raw_text = """
ABC Technologies Pvt Ltd
TAX INVOICE
Invoice Number: ABC2026-105
Invoice Date: 09-12-2026
Customer: Rahul Sharma
Subtotal: 15000.00
GST: 2700.00
Grand Total: 17700.00
Payment Method: UPI
    """

    result = extract_invoice_fields(raw_text)

    print("Extracted fields:")

    for key, value in result.items():
        print(key, ":", value)

        def validate_totals(fields):

            subtotal = fields.get("subtotal")
            gst = fields.get("gst")
            grand_total = fields.get("grand_total")

            if subtotal and gst and grand_total:

                calculated = (
                    float(subtotal.replace(",", "")) +
                    float(gst.replace(",", ""))
                )

                actual = float(grand_total.replace(",", ""))

                if abs(calculated - actual) < 0.01:
                    print("Total validation passed")
                else:
                    print("Total mismatch detected")

    with open(
        "extracted_fields.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(result, file, indent=4)

    

    print("\nFields saved successfully!")
