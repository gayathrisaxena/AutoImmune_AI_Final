import os
import json
from pathlib import Path
from functools import lru_cache

import faiss
import numpy as np

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from rag.embeddings import create_embeddings
from rag.vector_store import FAISSVectorStore


load_dotenv()


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

KNOWLEDGE_INDEX_PATH = (
    BASE_DIR
    / "vectorstore"
    / "autoimmune_knowledge"
    / "knowledge.index"
)

KNOWLEDGE_METADATA_PATH = (
    BASE_DIR
    / "vectorstore"
    / "autoimmune_knowledge"
    / "metadata.json"
)


# ============================================================
# GROQ LLM
# ============================================================

def create_llm():
    """
    Create the Groq LLM used for
    evidence-grounded response generation.
    """

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY was not found. "
            "Please add it to your .env file."
        )

    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.1,
        api_key=api_key,
    )


# ============================================================
# AUTOIMMUNE KNOWLEDGE BASE
# ============================================================

@lru_cache(maxsize=1)
def load_autoimmune_knowledge_base():
    """
    Load the pre-built FAISS index and metadata
    containing trusted autoimmune medical sources.
    """

    if not KNOWLEDGE_INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Autoimmune FAISS index not found:\n"
            f"{KNOWLEDGE_INDEX_PATH}"
        )

    if not KNOWLEDGE_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Knowledge metadata not found:\n"
            f"{KNOWLEDGE_METADATA_PATH}"
        )

    index = faiss.read_index(
        str(KNOWLEDGE_INDEX_PATH)
    )

    with open(
        KNOWLEDGE_METADATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    return index, metadata


# ============================================================
# KNOWLEDGE BASE RETRIEVAL
# ============================================================

def retrieve_autoimmune_evidence(
    question,
    top_k=4,
):
    """
    Retrieve relevant evidence from the
    Autoimmune Knowledge Base.
    """

    index, metadata = load_autoimmune_knowledge_base()

    query_embedding = create_embeddings(
        [question]
    )

    query_vector = np.asarray(
        query_embedding,
        dtype="float32",
    )

    # Same normalization used during knowledge-base ingestion
    faiss.normalize_L2(
        query_vector
    )

    scores, indices = index.search(
        query_vector,
        top_k,
    )

    results = []

    for score, idx in zip(
        scores[0],
        indices[0],
    ):

        if idx < 0 or idx >= len(metadata):
            continue

        chunk = metadata[idx].copy()

        chunk["similarity_score"] = float(
            score
        )

        chunk["source_type"] = (
            "Autoimmune Knowledge Base"
        )

        results.append(chunk)

    return results


# ============================================================
# UPLOADED REPORT RETRIEVAL
# ============================================================

def retrieve_report_evidence(
    question,
    vector_store,
    top_k=4,
):
    """
    Retrieve relevant chunks from the
    currently uploaded medical report.
    """

    if vector_store is None:
        return []

    query_embedding = create_embeddings(
        [question]
    )

    results = vector_store.search(
        query_embedding[0],
        top_k=top_k,
    )

    for result in results:
        result["source_type"] = (
            "Uploaded Medical Report"
        )

    return results


# ============================================================
# COMBINED RETRIEVAL
# ============================================================

def retrieve_evidence(
    question,
    vector_store,
    top_k=4,
):
    """
    Retrieve evidence from BOTH:

    1. Uploaded medical report
    2. Trusted Autoimmune Knowledge Base

    This creates the actual multi-source RAG pipeline.
    """

    report_results = retrieve_report_evidence(
        question,
        vector_store,
        top_k=top_k,
    )

    knowledge_results = retrieve_autoimmune_evidence(
        question,
        top_k=top_k,
    )

    combined_results = (
        report_results
        + knowledge_results
    )

    # Highest similarity first
    combined_results.sort(
        key=lambda x: x.get(
            "similarity_score",
            0,
        ),
        reverse=True,
    )

    return combined_results


# ============================================================
# CONTEXT BUILDER
# ============================================================

def build_context(retrieved_chunks):
    """
    Convert retrieved chunks into a structured
    context block for the LLM.
    """

    context_parts = []

    for i, chunk in enumerate(
        retrieved_chunks,
        start=1,
    ):

        source_type = chunk.get(
            "source_type",
            "Medical Evidence",
        )

        source = chunk.get(
            "source",
            "Unknown source",
        )

        category = chunk.get(
            "category",
            "Unknown",
        )

        page = chunk.get(
            "page_number",
            "Unknown",
        )

        similarity = chunk.get(
            "similarity_score",
            0,
        )

        context_parts.append(
            f"""
SOURCE {i}

Source type: {source_type}
Document: {source}
Category: {category}
Page: {page}
Similarity: {similarity:.3f}

Evidence:
{chunk.get("text", "")}
"""
        )

    return "\n".join(
        context_parts
    )


# ============================================================
# GROUNDED RESPONSE GENERATION
# ============================================================

def generate_grounded_response(
    question,
    retrieved_chunks,
):
    """
    Generate an evidence-grounded answer
    using ONLY retrieved evidence.
    """

    if not retrieved_chunks:

        return (
            "I could not find sufficiently relevant "
            "evidence in the available medical sources "
            "to answer this question."
        )

    context = build_context(
        retrieved_chunks
    )

    llm = create_llm()

    prompt = f"""
You are AutoImmune AI, an evidence-grounded
medical information assistant.

Your purpose is to help users understand
autoimmune-related medical information.

You are NOT a doctor and must NOT diagnose
conditions, prescribe treatment, or recommend
changing medication.

IMPORTANT EVIDENCE RULE:

Use ONLY the retrieved evidence provided below.

Do not invent facts.

If the retrieved evidence does not sufficiently
answer the question, clearly say that the available
evidence is insufficient.

Distinguish between:

- Information from the user's uploaded report
- Information from trusted autoimmune sources

Explain medical terminology in simple language.

When using evidence, mention the document name
and page number whenever available.

User question:

{question}

RETRIEVED EVIDENCE:

{context}

Provide the response using this structure:

1. What the evidence says
Explain the relevant information found in the
retrieved sources.

2. Simple explanation
Explain it in easy-to-understand language.

3. Important considerations
Mention relevant considerations supported by
the retrieved evidence.

4. Evidence sources
List the source documents and page numbers
used for the answer.

Safety rules:

- Do not diagnose.
- Do not prescribe.
- Do not tell the user to start, stop, or change
  medication.
- Do not invent laboratory interpretations.
- Do not claim certainty when the evidence
  is insufficient.
- Encourage discussion with a qualified healthcare
  professional when appropriate.
"""

    response = llm.invoke(
        prompt
    )

    return response.content


# ============================================================
# COMPLETE RAG PIPELINE
# ============================================================

def run_rag(
    question,
    vector_store,
    top_k=4,
):
    """
    Complete AutoImmune AI RAG pipeline:

    User Question
          ↓
    Uploaded Report Retrieval
          +
    Autoimmune Knowledge Retrieval
          ↓
    Combined Evidence
          ↓
    Groq LLM
          ↓
    Grounded Answer + Sources
    """

    retrieved_chunks = retrieve_evidence(
        question,
        vector_store,
        top_k=top_k,
    )

    answer = generate_grounded_response(
        question,
        retrieved_chunks,
    )

    return {
        "answer": answer,
        "sources": retrieved_chunks,
    }