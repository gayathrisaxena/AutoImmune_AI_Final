import os
import json
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# =========================================================
# PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

KNOWLEDGE_BASE = (
    BASE_DIR
    / "data"
    / "knowledge_base"
)

VECTORSTORE_DIR = (
    BASE_DIR
    / "vectorstore"
    / "autoimmune_knowledge"
)

VECTORSTORE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# EMBEDDING MODEL
# =========================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("\nLoading embedding model...")

model = SentenceTransformer(
    MODEL_NAME
)

print("Embedding model loaded.")


# =========================================================
# PDF EXTRACTION
# =========================================================

def extract_pdf_text(pdf_path):

    reader = PdfReader(
        str(pdf_path)
    )

    pages = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        text = page.extract_text()

        if text and text.strip():

            pages.append({
                "page_number": page_number,
                "text": text.strip()
            })

    return pages


# =========================================================
# TEXT CHUNKING
# =========================================================

def create_chunks(
    pages,
    chunk_size=800,
    chunk_overlap=150
):

    chunks = []

    for page in pages:

        text = page["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "text": chunk_text,
                    "page_number": page["page_number"]
                })

            start += (
                chunk_size
                - chunk_overlap
            )

    return chunks


# =========================================================
# DISCOVER KNOWLEDGE DOCUMENTS
# =========================================================

def discover_documents():

    documents = []

    categories = [
        "guidelines",
        "research",
        "patient_education"
    ]

    for category in categories:

        category_path = (
            KNOWLEDGE_BASE
            / category
        )

        if not category_path.exists():

            continue

        for pdf_path in category_path.glob(
            "*.pdf"
        ):

            documents.append({
                "path": pdf_path,
                "category": category
            })

    return documents


# =========================================================
# MAIN INGESTION PIPELINE
# =========================================================

def build_knowledge_base():

    print("\n")
    print("=" * 60)
    print("AUTOIMMUNE AI — KNOWLEDGE BASE INGESTION")
    print("=" * 60)

    documents = discover_documents()

    if not documents:

        print(
            "\nERROR: No PDF documents found."
        )

        print(
            f"Expected PDFs inside: {KNOWLEDGE_BASE}"
        )

        return

    print(
        f"\nFound {len(documents)} knowledge documents."
    )

    all_chunks = []

    # -----------------------------------------------------
    # PROCESS EACH DOCUMENT
    # -----------------------------------------------------

    for index, document in enumerate(
        documents,
        start=1
    ):

        pdf_path = document["path"]

        category = document["category"]

        print("\n" + "-" * 60)

        print(
            f"[{index}/{len(documents)}] "
            f"{pdf_path.name}"
        )

        print(
            f"Category: {category}"
        )

        pages = extract_pdf_text(
            pdf_path
        )

        print(
            f"Pages extracted: {len(pages)}"
        )

        chunks = create_chunks(
            pages
        )

        print(
            f"Chunks created: {len(chunks)}"
        )

        # Add document metadata
        for chunk in chunks:

            chunk["source"] = (
                pdf_path.name
            )

            chunk["category"] = (
                category
            )

            chunk["path"] = str(
                pdf_path
            )

        all_chunks.extend(
            chunks
        )

    # -----------------------------------------------------
    # CHECK
    # -----------------------------------------------------

    if not all_chunks:

        print(
            "\nERROR: No usable text was extracted."
        )

        return

    print("\n" + "=" * 60)

    print(
        f"TOTAL CHUNKS: {len(all_chunks)}"
    )

    print("=" * 60)

    # -----------------------------------------------------
    # CREATE EMBEDDINGS
    # -----------------------------------------------------

    print(
        "\nCreating dense embeddings..."
    )

    texts = [
        chunk["text"]
        for chunk in all_chunks
    ]

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    # -----------------------------------------------------
    # NORMALIZE
    # -----------------------------------------------------

    faiss.normalize_L2(
        embeddings
    )

    # -----------------------------------------------------
    # CREATE FAISS INDEX
    # -----------------------------------------------------

    dimension = embeddings.shape[1]

    print(
        f"\nEmbedding dimension: {dimension}"
    )

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(
        embeddings
    )

    # -----------------------------------------------------
    # SAVE FAISS INDEX
    # -----------------------------------------------------

    index_path = (
        VECTORSTORE_DIR
        / "knowledge.index"
    )

    faiss.write_index(
        index,
        str(index_path)
    )

    # -----------------------------------------------------
    # SAVE METADATA
    # -----------------------------------------------------

    metadata_path = (
        VECTORSTORE_DIR
        / "metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_chunks,
            file,
            indent=2,
            ensure_ascii=False
        )

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 60)

    print(
        "KNOWLEDGE BASE CREATED SUCCESSFULLY"
    )

    print("=" * 60)

    print(
        f"\nDocuments: {len(documents)}"
    )

    print(
        f"Chunks: {len(all_chunks)}"
    )

    print(
        f"Embedding dimension: {dimension}"
    )

    print(
        f"\nFAISS index:"
        f"\n{index_path}"
    )

    print(
        f"\nMetadata:"
        f"\n{metadata_path}"
    )

    print(
        "\nAutoImmune AI knowledge base is ready."
    )


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    build_knowledge_base()