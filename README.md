# AutoImmune AI

## RAG-Powered Clinical Decision Support System for Autoimmune Patients

AutoImmune AI is an evidence-grounded medical information platform that uses Retrieval-Augmented Generation (RAG) to help users understand medical reports and retrieve relevant biomedical evidence.

The system retrieves relevant information from a medical knowledge base before generating an explanation.

> **Medical Safety:** AutoImmune AI provides educational and informational support. It does not diagnose diseases, prescribe medication, or replace a qualified healthcare professional.

---

## 1. Problem Statement

Medical reports and biomedical information can be difficult for patients and non-medical users to understand.

AI systems can also generate unsupported information when they answer questions without retrieving reliable evidence.

AutoImmune AI addresses this problem by retrieving relevant medical evidence before generating an answer.

---

## 2. Project Objective

The main objectives of AutoImmune AI are:

- Understand medical PDF reports
- Retrieve relevant biomedical evidence
- Use semantic search to find relevant information
- Generate evidence-grounded explanations
- Display retrieved sources and similarity scores
- Provide an interactive user interface
- Maintain medical safety boundaries

---

## 3. RAG Architecture

The project follows this pipeline:

Medical PDF  
↓  
PDF Text Extraction  
↓  
Text Chunking  
↓  
Sentence Transformer Embeddings  
↓  
FAISS Vector Store  
↓  
User Question  
↓  
Query Embedding  
↓  
Semantic Similarity Search  
↓  
Relevant Evidence  
↓  
Groq LLM  
↓  
Grounded Answer

---

## 4. Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| PDF Processing | PyPDF |
| Embeddings | Sentence Transformers |
| Vector Store | FAISS |
| LLM | Groq |
| Environment Variables | python-dotenv |

---

## 5. Main Features

### Report Analyzer

Users can upload a medical PDF and ask questions about the report.

### AI Assistant

Users can ask questions using the indexed biomedical knowledge base.

### Evidence Explorer

Users can inspect retrieved evidence, page numbers, and similarity scores.

### Medication Knowledge

Provides a section for exploring medication-related information.

### Live Research

Provides a section for exploring research and biomedical information.

### Doctor Discussion

Helps users prepare questions for discussion with healthcare professionals.

### History

Displays previous interactions during the application session.

---

## 6. RAG Components

### PDF Processing

Medical PDF documents are processed and their text is extracted.

### Text Chunking

Large documents are divided into smaller chunks so that relevant information can be retrieved efficiently.

### Embeddings

The text chunks are converted into numerical vectors using Sentence Transformers.

### FAISS

FAISS stores the vector representations and performs similarity search.

When a user asks a question, the question is converted into an embedding and compared with the stored vectors.

### LLM Generation

The retrieved evidence is passed to the Groq LLM.

The LLM generates an explanation using the retrieved evidence.

---

## 7. Evidence Transparency

The application displays retrieved evidence including:

- Source
- Page number
- Similarity score
- Retrieved text

This allows users to understand what evidence was used to generate the response.

---

## 8. Project Structure

```text
AutoImmune_AI/
│
├── app.py
├── requirements.txt
├── README.md
├── REQUIREMENTS.md
├── .env
│
├── data/
│   └── knowledge_base/
│       ├── guidelines/
│       ├── patient_education/
│       └── research/
│
├── rag/
│   ├── __init__.py
│   ├── embeddings.py
│   ├── knowledge_ingest.py
│   ├── pdf_processor.py
│   ├── rag_chain.py
│   └── vector_store.py
│
├── services/
├── utils/
└── vectorstore/