
from document_classifier import predict_document

sample_texts = [
    """
    INVOICE
    Invoice Number: INV-2026-102
    Date: 15 December 2026
    Customer: ABC Technologies
    Subtotal: 50000
    GST: 9000
    Grand Total: 59000
    Payment Terms: Net 30 days
    """,

    """
    RECEIPT
    Transaction Date: 20 December 2026
    Store: ABC Supermarket
    Total Amount: 1250
    Payment Method: Card
    Thank you for shopping.
    """,

    """
    THIS AGREEMENT is made between the parties.
    The parties agree to the following terms and conditions.
    Confidentiality, obligations, termination and governing law
    shall be governed by the provisions of this agreement.
    """,

    """
    ANNUAL BUSINESS REPORT
    The company reported its annual financial performance.
    Revenue increased during the reporting period.
    The report discusses operational performance, business
    strategy, sustainability and future growth.
    """
]

for i, text in enumerate(sample_texts, start=1):
    result = predict_document(text)

    print(f"\nDocument {i}")
    print("Predicted type:", result["document_type"])
    print("Confidence:", round(result["confidence"], 4))
    print("Probabilities:", result["probabilities"])
