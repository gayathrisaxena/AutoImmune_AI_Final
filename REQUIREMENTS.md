# AutoImmune AI
## Requirements Document

### 1. Project Title

AutoImmune AI: A RAG-Powered Clinical Decision Support System for Autoimmune Patients

---

## 2. Project Overview

AutoImmune AI is an evidence-grounded medical information platform designed to help users understand autoimmune-related medical reports and retrieve relevant biomedical evidence.

The system uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from an indexed medical knowledge base before generating a response.

The system is designed for educational and information-support purposes. It does not diagnose medical conditions, prescribe treatment, or replace a qualified healthcare professional.

---

## 3. Problem Statement

Medical reports and autoimmune-related information can be difficult for patients to understand because they often contain complex terminology and large amounts of clinical information.

General-purpose AI systems may generate responses without providing transparent evidence from trusted documents.

There is therefore a need for an evidence-grounded system that can:

- Process medical documents.
- Retrieve relevant information.
- Provide source-aware explanations.
- Help users understand complex medical information.
- Make the retrieved evidence visible to the user.

---

## 4. Project Objective

The objective of AutoImmune AI is to build an interactive RAG-based system that retrieves relevant medical evidence from a curated knowledge base and uses that evidence to generate understandable, grounded responses.

---

## 5. Target Users

The system is designed primarily for:

- Patients seeking help understanding medical information.
- Students learning about autoimmune and biomedical topics.
- Users preparing questions for discussions with healthcare professionals.
- Researchers exploring indexed autoimmune-related evidence.

---

## 6. Proposed Solution

AutoImmune AI implements a Retrieval-Augmented Generation pipeline.

The system follows these major stages:

Medical PDFs
→ PDF Text Extraction
→ Text Chunking
→ Embedding Generation
→ FAISS Vector Index
→ Semantic Similarity Retrieval
→ Retrieved Evidence
→ Groq LLM
→ Grounded Response

The retrieved evidence is displayed to improve transparency and allow users to inspect the sources used by the system.

---

# 7. Functional Requirements

## FR-01: Medical PDF Upload

The system shall allow users to upload supported medical PDF documents through the Streamlit interface.

## FR-02: PDF Processing

The system shall extract text from uploaded PDF documents.

## FR-03: Document Chunking

The system shall divide extracted document text into smaller chunks suitable for semantic retrieval.

## FR-04: Embedding Generation

The system shall convert document chunks into numerical vector embeddings using a Sentence Transformer embedding model.

## FR-05: Vector Storage

The system shall store document embeddings in a FAISS vector index.

## FR-06: Semantic Retrieval

The system shall convert a user question into an embedding and retrieve the most relevant document chunks using similarity search.

## FR-07: Evidence Display

The system shall display retrieved evidence including available source/page information and similarity scores.

## FR-08: Grounded Response Generation

The system shall provide retrieved evidence as context to the Groq LLM before generating the response.

## FR-09: Medical Information Explanation

The system shall explain retrieved information in simple and understandable language.

## FR-10: AI Assistant

The system shall provide an AI Assistant interface for asking questions against the indexed biomedical knowledge base.

## FR-11: Evidence Explorer

The system shall allow users to inspect retrieved evidence and understand which sources contributed to a response.

## FR-12: Medication Knowledge

The system shall provide a dedicated interface for exploring medication-related information from the available knowledge base.

## FR-13: Research Exploration

The system shall provide a Live Research interface for exploring relevant evidence and research information.

## FR-14: Doctor Discussion Support

The system shall provide a section for preparing informed questions and discussion points for healthcare professionals.

## FR-15: History

The system shall maintain relevant interaction history within the application session.

## FR-16: Safety Notice

The system shall clearly communicate that the application provides educational and evidence-grounded information and does not replace professional medical advice.

---

# 8. Non-Functional Requirements

## NFR-01: Usability

The application shall provide an intuitive and interactive Streamlit-based user interface.

## NFR-02: Performance

The system should retrieve relevant document chunks efficiently using vector similarity search.

## NFR-03: Reliability

The system shall handle missing documents, empty retrieval results, and invalid inputs gracefully.

## NFR-04: Security

API keys and other sensitive credentials shall not be hardcoded into the source code.

Sensitive credentials shall be stored using environment variables.

## NFR-05: Maintainability

The application shall use modular Python components for PDF processing, embeddings, vector storage, retrieval, and response generation.

## NFR-06: Scalability

The architecture should allow additional medical documents and knowledge sources to be indexed in the future.

## NFR-07: Transparency

The system should expose retrieved evidence and source information so that users can inspect the basis of generated responses.

---

# 9. Data Requirements

The system uses:

### Primary Data

- Autoimmune-related medical guidelines.
- Patient education documents.
- Biomedical/medical research documents.
- Medical reports uploaded by users.

### Current Knowledge Base Categories

- Clinical guidelines.
- Autoimmune/lupus guidance.
- Patient education.
- Biomedical research.

### User Input

- Medical PDF reports.
- Natural-language questions.

---

# 10. External API Requirements

### Groq API

The Groq API is used for grounded response generation.

The API key shall be stored as an environment variable:

GROQ_API_KEY

The API key must not be committed to GitHub.

---

# 11. Technology Stack

## Programming Language

- Python

## User Interface

- Streamlit

## Document Processing

- PyPDF

## Embeddings

- Sentence Transformers

## Vector Database

- FAISS

## Large Language Model

- Groq Llama model

## Environment Management

- Python virtual environment
- python-dotenv

## Version Control

- Git
- GitHub

---

# 12. AI/ML Concepts Used

The project uses the following AI/ML concepts:

- Retrieval-Augmented Generation (RAG)
- Natural Language Processing
- Text chunking
- Dense embeddings
- Semantic similarity
- Vector search
- FAISS indexing
- Large Language Models
- Grounded generation

---

# 13. RAG Pipeline

The complete RAG workflow is:

### Step 1: Document Ingestion

Medical PDFs are collected and processed.

### Step 2: Text Extraction

Text is extracted from the documents.

### Step 3: Chunking

Large documents are divided into smaller meaningful chunks.

### Step 4: Embedding

Each chunk is converted into a dense numerical vector using Sentence Transformers.

### Step 5: FAISS Indexing

The embeddings are stored in a FAISS vector index.

### Step 6: User Query

The user enters a medical question.

### Step 7: Query Embedding

The question is converted into an embedding using the same embedding model.

### Step 8: Similarity Search

FAISS compares the query embedding with indexed document embeddings and retrieves the most relevant chunks.

### Step 9: Context Construction

The retrieved chunks are combined into contextual evidence.

### Step 10: Grounded Generation

The retrieved context is passed to the Groq LLM.

### Step 11: Final Response

The LLM generates an answer based on the retrieved evidence.

### Step 12: Evidence Presentation

The application displays the retrieved sources, page information, and similarity scores where available.

---

# 14. Safety Requirements

AutoImmune AI is an informational support system.

The application shall:

- Avoid claiming to diagnose a patient.
- Avoid prescribing or changing medication.
- Avoid presenting generated information as a substitute for professional medical advice.
- Encourage appropriate discussion with qualified healthcare professionals.
- Clearly communicate the limitations of AI-generated information.

---

# 15. Success Criteria

The project will be considered successfully implemented when:

- Medical PDFs can be processed successfully.
- Documents can be converted into embeddings.
- FAISS can index the embeddings.
- User questions can trigger semantic retrieval.
- Relevant evidence can be displayed.
- Retrieved evidence can be passed to the LLM.
- The LLM can generate a grounded response.
- Users can inspect retrieved sources.
- The Streamlit interface functions correctly.
- The complete workflow can be demonstrated live.

---

# 16. Future Scope

Potential future enhancements include:

- Hybrid keyword + semantic retrieval.
- Retrieval reranking.
- Larger medical knowledge bases.
- More advanced evaluation metrics.
- Improved citation and evidence tracking.
- Multilingual medical explanations.
- Additional biomedical data sources.
- User authentication and secure cloud deployment.
- Automated document quality checks.
- More advanced medical-domain evaluation.

---

# 17. Project Deliverables

The final project submission will include:

- Working AutoImmune AI application.
- Source code.
- GitHub repository.
- README documentation.
- Requirements document.
- Project presentation.
- Architecture diagram.
- Dataset/API details.
- 15–20 minute demo video.