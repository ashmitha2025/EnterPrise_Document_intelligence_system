
import streamlit as st
import os
import json
from pathlib import Path
from uuid import uuid4

from pipeline import process_document
from document_store import save_document, load_documents, UPLOAD_DIR
from semantic_search import add_document_chunks, search_documents

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DocuMind | Document Intelligence",
    page_icon="📄",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .app-title {
        font-size: 32px;
        font-weight: 700;
        color: #172554;
    }

    .app-subtitle {
        color: #64748b;
        font-size: 14px;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e2e8f0;
        padding: 16px;
        border-radius: 10px;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
    
    [data-testid="stMetric"] {
    background-color: #1e293b !important;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 12px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: #cbd5e1 !important;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: #ffffff !important;
    }

    [data-testid="stMetricValue"] p {
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "results" not in st.session_state:
    st.session_state.results = load_documents()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("📄 DocuMind")

    st.caption("Enterprise Document Intelligence")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Document Processing",
            "Processed Documents",
            "Document Search"
        ]
    )

    st.divider()

    st.caption("Supported document categories")

    st.markdown("""
    - 📑 Invoice
    - 🧾 Receipt
    - 📃 Contract
    - 📊 Business Report
    """)


# --------------------------------------------------
# DOCUMENT PROCESSING PAGE
# --------------------------------------------------

if page == "Document Processing":

    st.markdown(
        '<div class="app-title">Document Processing</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="app-subtitle">'
        'Upload documents to automatically extract, classify and analyze information.'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload one or multiple PDF documents."
    )

    if uploaded_files:

        st.info(f"{len(uploaded_files)} document(s) selected.")

        
        if st.button("Process Documents", type="primary"):

            progress = st.progress(0)
            status = st.empty()

            for index, uploaded_file in enumerate(uploaded_files):

                status.write(
                    f"Processing {uploaded_file.name}..."
                )

                stored_path = None

                try:
                    # Save original PDF permanently
                    unique_name = (
                        f"{uuid4().hex}_{Path(uploaded_file.name).name}"
                    )

                    stored_path = UPLOAD_DIR / unique_name

                    with open(stored_path, "wb") as file:
                        file.write(uploaded_file.getvalue())

                    # Run existing processing pipeline
                    result = process_document(str(stored_path))

                    # Save document and extracted information
                    saved_record = save_document(
                        result,
                        uploaded_file.name,
                        stored_path
                    )

                    st.session_state.results.insert(
                        0, saved_record
                    )

                    # Generate semantic embeddings
                    try:
                        chunk_count = add_document_chunks(
                            saved_record
                        )

                        st.success(
                            f"{uploaded_file.name}: "
                            f"{chunk_count} chunks indexed."
                        )

                    except Exception as indexing_error:
                        st.warning(
                            f"Document saved, but semantic indexing "
                            f"failed: {indexing_error}"
                        )

                except Exception as error:

                    st.error(
                        f"Failed to process {uploaded_file.name}: {error}"
                    )

                    # Remove incomplete upload if processing failed
                    if stored_path and stored_path.exists():
                        stored_path.unlink()

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )

            status.success("Document processing completed!")


    # --------------------------------------------------
    # DISPLAY PROCESSING RESULTS
    # --------------------------------------------------

    if st.session_state.results:

        st.divider()

        st.subheader("Processing Results")

        successful = [
            result for result in st.session_state.results
            if "error" not in result
        ]

        failed = len(st.session_state.results) - len(successful)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Documents",
            len(st.session_state.results)
        )

        col2.metric(
            "Successfully Processed",
            len(successful)
        )

        col3.metric(
            "Failed",
            failed
        )

        for index, result in enumerate(st.session_state.results):

            filename = result["file_name"]

            with st.expander(
                f"📄 {filename}",
                expanded=(index == 0)
            ):

                if "error" in result:

                    st.error(result["error"])
                    continue

                # Classification
                col1, col2 = st.columns(2)

                col1.metric(
                    "Document Type",
                    result["document_type"].title()
                )

                col2.metric(
                    "Confidence",
                    f"{result['confidence']:.2%}"
                )

                st.write("**Classification probabilities**")

                for label, probability in result["probabilities"].items():

                    st.write(
                        f"{label.title()}: {probability:.2%}"
                    )

                    st.progress(float(probability))

                st.divider()

                # Extracted information
                st.write("**Extracted Information**")

                fields = result["extracted_information"]["fields"]

                if fields:

                    st.json(fields)

                validation = result["extracted_information"].get(
                    "total_validation"
                )

                if validation:

                    st.write("**Total Validation**")
                    st.json(validation)

                # Download extracted JSON
                json_data = json.dumps(
                    result["extracted_information"],
                    indent=4,
                    ensure_ascii=False
                )

                st.download_button(
                    label="Download Extracted Information",
                    data=json_data,
                    file_name=f"{Path(filename).stem}_fields.json",
                    mime="application/json",
                    key=f"download_{index}"
                )

                # Extracted text
                st.write("**Extracted Text Preview**")

                with st.expander("View extracted text"):

                    st.text(
                        result["extracted_text"][:5000]
                    )

                st.download_button(
                    label="Download Full Extracted Text",
                    data=result["extracted_text"],
                    file_name=f"{Path(filename).stem}_extracted.txt",
                    mime="text/plain",
                    key=f"text_{index}"
                )


# --------------------------------------------------
# PROCESSED DOCUMENTS PAGE
# --------------------------------------------------

elif page == "Processed Documents":

    st.title("Processed Documents")

    if not st.session_state.results:

        st.info("No documents have been processed in this session.")

    else:

        for result in st.session_state.results:

            if "error" in result:
                st.error(
                    f"{result['file_name']}: {result['error']}"
                )
            else:

                st.write(
                    f"**{result['file_name']}**"
                )

                st.write(
                    f"Category: {result['document_type'].title()}"
                )

                st.write(
                    f"Confidence: {result['confidence']:.2%}"
                )

                st.divider()


# --------------------------------------------------
# DOCUMENT SEARCH PAGE
# --------------------------------------------------

elif page == "Document Search":

    st.title("Document Search & Q&A")

    st.caption(
        "Search for relevant information across your processed documents."
    )

    query = st.text_input(
        "Enter your search query",
        placeholder="Example: What does the document say about revenue?"
    )

    top_k = st.selectbox(
        "Number of results",
        [3, 5, 10],
        index=1
    )

    if st.button("Search Documents", type="primary"):

        if not query.strip():

            st.warning("Please enter a search query.")

        else:

            with st.spinner("Searching documents..."):

                try:
                    results = search_documents(query, top_k)

                    if not results:

                        st.info(
                            "No indexed documents found. "
                            "Please process a document first."
                        )

                    else:

                        st.subheader(
                            f"Found {len(results)} relevant passages"
                        )

                        for index, result in enumerate(results, start=1):

                            with st.container(border=True):

                                st.markdown(
                                    f"**Result {index}: "
                                    f"{result['document_name']}**"
                                )

                                col1, col2 = st.columns(2)

                                col1.caption(
                                    f"Page: {result['page_number']}"
                                )

                                col2.caption(
                                    f"Similarity: "
                                    f"{result['similarity']:.2%}"
                                )

                                st.write(result["text"])

                except Exception as error:

                    st.error(f"Search failed: {error}")
