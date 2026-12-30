
import re
import json
from pathlib import Path

from text_cleaning import clean_text


# --------------------------------------------------
# COMMON HELPER FUNCTIONS
# --------------------------------------------------

def find_value(pattern, text, flags=re.IGNORECASE | re.MULTILINE):
    match = re.search(pattern, text, flags)
    return match.group(1).strip() if match else None


def find_amount(pattern, text):
    value = find_value(pattern, text)
    return value.replace(",", "") if value else None


def find_date(text):
    return find_value(
        r"\b("
        r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
        r"|"
        r"[A-Za-z]+\s+\d{1,2},?\s+\d{4}"
        r")\b",
        text
    )


def extract_labeled_name(label, text):
    return find_value(
        rf"^\s*{label}\s*[:\-]\s*(.+?)\s*$",
        text
    )


# --------------------------------------------------
# 1. INVOICE EXTRACTION
# --------------------------------------------------

def extract_invoice_fields(raw_text):

    text = clean_text(raw_text)

    fields = {}

    fields["invoice_number"] = find_value(
        r"^\s*Invoice(?:\s+Number)?\s*"
        r"(?:#|:|No\.?)\s*([A-Z0-9][A-Z0-9/-]*)",
        text
    )

    fields["invoice_date"] = find_value(
        r"(?:Invoice Date|Date)\s*[:\-]?\s*"
        r"(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
        r"[A-Za-z]+\s+\d{1,2},?\s+\d{4})",
        text
    )

    fields["vendor_name"] = extract_labeled_name(
        "Vendor(?: Name)?|Supplier(?: Name)?",
        text
    )

    fields["customer_name"] = extract_labeled_name(
        "Customer(?: Name)?|Bill To",
        text
    )

    fields["subtotal"] = find_amount(
        r"\bSubtotal\s*[:\-]?\s*\$?\s*([\d,]+(?:\.\d{1,2})?)",
        text
    )

    fields["tax"] = find_amount(
        r"\b(?:GST|VAT|Tax)\s*[:\-]?\s*\$?\s*"
        r"([\d,]+(?:\.\d{1,2})?)",
        text
    )

    fields["grand_total"] = find_amount(
        r"\b(?:Grand Total|Total Due|Invoice Total)\s*"
        r"[:\-]?\s*\$?\s*([\d,]+(?:\.\d{1,2})?)",
        text
    )

    fields["payment_method"] = find_value(
        r"\bPayment Method\s*[:\-]?\s*([A-Za-z ]+)",
        text
    )

    return fields


# --------------------------------------------------
# 2. RECEIPT EXTRACTION
# --------------------------------------------------

def extract_receipt_fields(raw_text):

    text = clean_text(raw_text)

    fields = {}

    fields["merchant_name"] = extract_labeled_name(
        "Merchant|Store|Shop|Business Name",
        text
    )

    fields["receipt_number"] = find_value(
        r"\bReceipt\s*(?:Number|No\.?|#)\s*[:\-]?\s*"
        r"([A-Z0-9/-]+)",
        text
    )

    fields["date"] = find_value(
        r"(?:Transaction Date|Date|Purchase Date)\s*"
        r"[:\-]?\s*"
        r"(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
        r"[A-Za-z]+\s+\d{1,2},?\s+\d{4})",
        text
    )

    fields["subtotal"] = find_amount(
        r"\bSubtotal\s*[:\-]?\s*\$?\s*"
        r"([\d,]+(?:\.\d{1,2})?)",
        text
    )

    fields["tax"] = find_amount(
        r"\b(?:GST|VAT|Tax)\s*[:\-]?\s*\$?\s*"
        r"([\d,]+(?:\.\d{1,2})?)",
        text
    )

    fields["total_amount"] = find_amount(
        r"\b(?:Grand Total|Total Amount|Total|Amount Paid)\s*"
        r"[:\-]?\s*\$?\s*([\d,]+(?:\.\d{1,2})?)",
        text
    )

    payment = re.search(
        r"\b(Visa|MasterCard|American Express|Discover|"
        r"UPI|Cash|Debit Card|Credit Card)\b"
        r"(?:\s*[-–—]?\s*(?:ending in\s*)?(\d{4}))?",
        text,
        re.IGNORECASE
    )

    fields["payment_method"] = (
        payment.group(1) if payment else None
    )

    fields["card_last_four"] = (
        payment.group(2) if payment else None
    )

    return fields


# --------------------------------------------------
# 3. CONTRACT EXTRACTION
# --------------------------------------------------

def extract_contract_fields(raw_text):

    text = clean_text(raw_text)

    fields = {}

    fields["contract_title"] = find_value(
        r"^\s*((?:SERVICE|EMPLOYMENT|LEASE|"
        r"PARTNERSHIP|CONFIDENTIALITY|"
        r"PURCHASE|MASTER)\s+AGREEMENT)\s*$",
        text
    )

    fields["effective_date"] = find_value(
        r"(?:Effective Date|Commencement Date|"
        r"Agreement Date)\s*[:\-]?\s*"
        r"(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
        r"[A-Za-z]+\s+\d{1,2},?\s+\d{4})",
        text
    )

    fields["expiry_date"] = find_value(
        r"(?:Expiration Date|Expiry Date|"
        r"Termination Date|End Date)\s*[:\-]?\s*"
        r"(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
        r"[A-Za-z]+\s+\d{1,2},?\s+\d{4})",
        text
    )

    fields["party_1"] = find_value(
        r"(?:between|by and between)\s+"
        r"(.+?)\s+(?:and|,)\s+",
        text
    )

    fields["party_2"] = find_value(
        r"\band\s+([A-Z][A-Za-z0-9 &.,'-]+?)"
        r"\s*,?\s*(?:hereinafter|referred to as|"
        r"\(the\s+)",
        text
    )

    fields["governing_law"] = find_value(
        r"(?:governed by the laws of|"
        r"governing law\s*[:\-]?)\s*"
        r"([^.\n]+)",
        text
    )

    # Capture clause headings when they appear in the document.
    clause_names = [
        "Confidentiality",
        "Termination",
        "Liability",
        "Indemnification",
        "Payment Terms",
        "Intellectual Property",
        "Dispute Resolution",
        "Governing Law"
    ]

    fields["clauses_found"] = [
        clause for clause in clause_names
        if re.search(rf"\b{re.escape(clause)}\b", text, re.IGNORECASE)
    ]

    return fields


# --------------------------------------------------
# 4. BUSINESS REPORT EXTRACTION
# --------------------------------------------------

def extract_report_fields(raw_text):

    text = clean_text(raw_text)

    fields = {}

    fields["company_name"] = extract_labeled_name(
        "Company Name|Company",
        text
    )

    fields["reporting_period"] = find_value(
        r"(?:Reporting Period|Financial Year|"
        r"Fiscal Year)\s*[:\-]?\s*([^\n]+)",
        text
    )

    fields["revenue"] = find_amount(
        r"\b(?:Total Revenue|Revenue|Net Sales)\s*"
        r"[:\-]?\s*(?:USD|INR|\$|₹)?\s*"
        r"([\d,]+(?:\.\d{1,2})?)",
        text
    )

    fields["expenses"] = find_amount(
        r"\b(?:Total Expenses|Operating Expenses|Expenses)\s*"
        r"[:\-]?\s*(?:USD|INR|\$|₹)?\s*"
        r"([\d,]+(?:\.\d{1,2})?)",
        text
    )

    fields["net_profit"] = find_amount(
        r"\b(?:Net Profit|Net Income|Profit After Tax)\s*"
        r"[:\-]?\s*(?:USD|INR|\$|₹)?\s*"
        r"([\d,]+(?:\.\d{1,2})?)",
        text
    )

    fields["operating_profit"] = find_amount(
        r"\b(?:Operating Profit|Operating Income)\s*"
        r"[:\-]?\s*(?:USD|INR|\$|₹)?\s*"
        r"([\d,]+(?:\.\d{1,2})?)",
        text
    )

    fields["employee_count"] = find_value(
        r"\b(?:Number of Employees|Employee Count|"
        r"Total Employees)\s*[:\-]?\s*([\d,]+)",
        text
    )

    return fields


# --------------------------------------------------
# 5. TOTAL VALIDATION
# --------------------------------------------------

def validate_totals(fields):

    subtotal = fields.get("subtotal")
    tax = fields.get("tax")

    total = (
        fields.get("grand_total")
        or fields.get("total_amount")
    )

    if not all([subtotal, tax, total]):
        return {
            "checked": False,
            "valid": None,
            "message": "Insufficient values for total validation."
        }

    calculated = float(subtotal) + float(tax)
    actual = float(total)

    valid = abs(calculated - actual) < 0.01

    return {
        "checked": True,
        "valid": valid,
        "calculated_total": calculated,
        "actual_total": actual,
        "message": (
            "Total validation passed."
            if valid else "Total mismatch detected."
        )
    }


# --------------------------------------------------
# 6. MAIN EXTRACTION FUNCTION
# --------------------------------------------------

def extract_information(raw_text, document_type):

    document_type = document_type.lower().strip()

    extractors = {
        "invoice": extract_invoice_fields,
        "receipt": extract_receipt_fields,
        "contract": extract_contract_fields,
        "report": extract_report_fields
    }

    if document_type not in extractors:
        raise ValueError(
            f"Unsupported document type: {document_type}"
        )

    fields = extractors[document_type](raw_text)

    result = {
        "document_type": document_type,
        "fields": fields
    }

    if document_type in ["invoice", "receipt"]:
        result["total_validation"] = validate_totals(fields)

    return result


# --------------------------------------------------
# 7. SAVE EXTRACTED INFORMATION
# --------------------------------------------------

def save_extracted_information(result, filename="extracted_fields.json"):

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / filename

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    return str(output_path)
