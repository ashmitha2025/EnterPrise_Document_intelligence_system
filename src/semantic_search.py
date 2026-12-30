
import json
import numpy as np

from pathlib import Path
from functools import lru_cache
from fastembed import TextEmbedding


# Project-level storage paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

VECTOR_PATH = DATA_DIR / "semantic_vectors.npz"
METADATA_PATH = DATA_DIR / "semantic_metadata.json"


# Load the embedding model only once
@lru_cache(maxsize=1)
def get_embedding_model():

    return TextEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )


def generate_embeddings(texts):

    model = get_embedding_model()

    embeddings = list(model.embed(texts))

    return np.array(embeddings, dtype=np.float32)


def add_document_chunks(document):

    chunks = document["chunks"]

    if not chunks:
        return 0

    # Avoid adding the same document twice
    existing_metadata = []

    if METADATA_PATH.exists():

        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            existing_metadata = json.load(file)

    document_id = document["document_id"]

    if any(
        item["document_id"] == document_id
        for item in existing_metadata
    ):
        return 0

    texts = [chunk["text"] for chunk in chunks]

    new_vectors = generate_embeddings(texts)

    # Normalize vectors for cosine similarity
    norms = np.linalg.norm(new_vectors, axis=1, keepdims=True)
    new_vectors = new_vectors / np.maximum(norms, 1e-12)

    metadata_entries = []

    for chunk in chunks:

        metadata_entries.append({
            "document_id": document_id,
            "document_name": chunk["document_name"],
            "page_number": chunk["page_number"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"]
        })

    # Append to existing vector index
    if VECTOR_PATH.exists():

        existing_vectors = np.load(VECTOR_PATH)["vectors"]

        all_vectors = np.vstack([
            existing_vectors,
            new_vectors
        ])

    else:
        all_vectors = new_vectors

    all_metadata = existing_metadata + metadata_entries

    np.savez_compressed(
        VECTOR_PATH,
        vectors=all_vectors
    )

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(
            all_metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    return len(chunks)


def search_documents(query, top_k=5):

    if not query.strip():
        return []

    if not VECTOR_PATH.exists() or not METADATA_PATH.exists():
        return []

    # Load stored vectors and metadata
    vectors = np.load(VECTOR_PATH)["vectors"]

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if len(vectors) == 0:
        return []

    # BGE query representation
    query_text = (
        "Represent this sentence for searching relevant passages: "
        + query
    )

    query_vector = generate_embeddings([query_text])[0]

    query_vector = query_vector / max(
        np.linalg.norm(query_vector),
        1e-12
    )

    # Cosine similarity
    similarities = vectors @ query_vector

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:

        result = metadata[int(index)].copy()

        result["similarity"] = float(similarities[index])

        results.append(result)

    return results
