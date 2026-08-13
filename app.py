import streamlit as st
from pathlib import Path
import io

import faiss
import numpy as np
from pypdf import PdfReader

from rag.embeddings import create_embeddings
from rag.rag_chain import run_rag


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AutoImmune AI",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SESSION STATE
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "uploaded_report" not in st.session_state:
    st.session_state.uploaded_report = None

if "report_vector_store" not in st.session_state:
    st.session_state.report_vector_store = None

if "report_result" not in st.session_state:
    st.session_state.report_result = None

if "history" not in st.session_state:
    st.session_state.history = []


# ============================================================
# UPLOADED REPORT VECTOR STORE
# ============================================================

class UploadedReportVectorStore:
    """Temporary FAISS vector store built from the uploaded PDF."""

    def __init__(self, uploaded_file):
        self.documents = []

        pdf_bytes = uploaded_file.getvalue()
        reader = PdfReader(io.BytesIO(pdf_bytes))

        chunk_size = 1200
        overlap = 200

        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()

            if not text:
                continue

            start = 0
            while start < len(text):
                end = start + chunk_size
                chunk = text[start:end].strip()

                if chunk:
                    self.documents.append({
                        "text": chunk,
                        "source": uploaded_file.name,
                        "page_number": page_number,
                        "chunk_id": len(self.documents),
                    })

                if end >= len(text):
                    break

                start = max(end - overlap, start + 1)

        if not self.documents:
            raise ValueError(
                "No readable text was found in the uploaded PDF."
            )

        texts = [item["text"] for item in self.documents]
        embeddings = create_embeddings(texts)

        self.embeddings = np.asarray(embeddings, dtype="float32")

        if self.embeddings.ndim == 1:
            self.embeddings = self.embeddings.reshape(1, -1)

        faiss.normalize_L2(self.embeddings)

        self.index = faiss.IndexFlatIP(
            self.embeddings.shape[1]
        )
        self.index.add(self.embeddings)

    def search(self, query_embedding, top_k=4):
        query_vector = np.asarray(
            query_embedding,
            dtype="float32"
        )

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        faiss.normalize_L2(query_vector)

        k = min(top_k, len(self.documents))
        scores, indices = self.index.search(
            query_vector,
            k
        )

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue

            item = self.documents[index].copy()
            item["similarity_score"] = float(score)
            results.append(item)

        return results


# ============================================================
# SIMPLE PROFESSIONAL CSS
# ============================================================

st.markdown(
    """
    <style>

    /* =====================================================
       GLOBAL APP
       ===================================================== */

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    body {
        background-color: #f5f7fb;
    }

    /* =====================================================
       SIDEBAR
       ===================================================== */

    [data-testid="stSidebar"] {
        background-color: #0b132b !important;
    }

    [data-testid="stSidebar"] > div:first-child {
        background-color: #0b132b !important;
    }

    /* Sidebar normal text */
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {
        color: #f8fafc !important;
    }

    /* Brand */
    .brand-title {
        color: #ffffff !important;
        font-size: 23px !important;
        font-weight: 800 !important;
        margin-top: 5px;
    }

    .brand-subtitle {
        color: #cbd5e1 !important;
        font-size: 13px !important;
        margin-top: 5px;
    }

    /* =====================================================
       SIDEBAR NAVIGATION BUTTONS
       ===================================================== */

    [data-testid="stSidebar"] button {
        width: 100% !important;
        min-height: 46px !important;

        background-color: #ffffff !important;
        color: #172033 !important;

        border: 1px solid #dbe3ee !important;
        border-radius: 10px !important;

        margin-top: 5px !important;
        margin-bottom: 5px !important;

        transition: all 0.2s ease !important;
    }

    /* Button text */
    [data-testid="stSidebar"] button p {
        color: #172033 !important;
        font-weight: 600 !important;
        font-size: 14px !important;
    }

    [data-testid="stSidebar"] button span {
        color: #172033 !important;
    }

    [data-testid="stSidebar"] button div {
        color: #172033 !important;
    }

    /* Hover */
    [data-testid="stSidebar"] button:hover {
        background-color: #eaf2ff !important;
        border-color: #7c9cff !important;
        color: #172033 !important;
        transform: translateX(3px);
    }

    [data-testid="stSidebar"] button:hover p,
    [data-testid="stSidebar"] button:hover span,
    [data-testid="stSidebar"] button:hover div {
        color: #172033 !important;
    }

    /* =====================================================
       STATUS CARD
       ===================================================== */

    .status-card {
        background: #10243a;
        border: 1px solid #29445f;
        border-radius: 14px;
        padding: 16px;
        margin-top: 25px;
        color: white !important;
    }

    .status-card * {
        color: white !important;
    }

    .status-online {
        color: #86efac !important;
        font-weight: 700;
    }

    /* =====================================================
       HERO SECTION
       ===================================================== */

    .hero-card {
        background: linear-gradient(
            135deg,
            #eef6ff 0%,
            #ffffff 100%
        );

        border: 1px solid #dce8f5;
        border-radius: 24px;

        padding: 42px;
        margin-bottom: 35px;

        box-shadow: 0 12px 35px rgba(15, 23, 42, 0.06);
    }

    .hero-title {
        color: #111827;
        font-size: 42px;
        font-weight: 800;
        line-height: 1.15;
        margin-bottom: 15px;
    }

    .hero-description {
        color: #64748b;
        font-size: 17px;
        line-height: 1.7;
        max-width: 850px;
    }

    /* =====================================================
       FEATURE CARDS
       ===================================================== */

    .feature-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 18px;

        padding: 25px;

        min-height: 190px;

        box-shadow: 0 8px 25px rgba(15, 23, 42, 0.05);

        transition: all 0.2s ease;
    }

    .feature-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 14px 35px rgba(15, 23, 42, 0.10);
        border-color: #cbd5e1;
    }

    .feature-icon {
        font-size: 30px;
        margin-bottom: 12px;
    }

    .feature-title {
        color: #172033;
        font-size: 20px;
        font-weight: 750;
        margin-bottom: 10px;
    }

    .feature-text {
        color: #64748b;
        font-size: 14px;
        line-height: 1.6;
    }

    /* =====================================================
       RAG PIPELINE
       ===================================================== */

    .rag-pipeline {
        background: #0f172a;
        border-radius: 18px;

        padding: 25px 30px;
        margin-top: 30px;
        margin-bottom: 30px;

        color: white;

        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.12);
    }

    .rag-title {
        color: white;
        font-size: 22px;
        font-weight: 750;
        margin-bottom: 15px;
    }

    .rag-flow {
        color: #e2e8f0;
        font-size: 15px;
        font-weight: 600;
        line-height: 2;
    }

    /* =====================================================
       SECTION HEADINGS
       ===================================================== */

    .section-title {
        color: #172033;
        font-size: 28px;
        font-weight: 750;
        margin-top: 30px;
        margin-bottom: 18px;
    }

    /* =====================================================
       EVIDENCE CARDS
       ===================================================== */

    .evidence-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;

        padding: 18px;
        margin-bottom: 12px;

        box-shadow: 0 5px 18px rgba(15, 23, 42, 0.04);
    }

    .evidence-title {
        color: #172033;
        font-weight: 700;
        font-size: 15px;
    }

    .evidence-meta {
        color: #64748b;
        font-size: 13px;
        margin-top: 5px;
    }

    /* =====================================================
       ANSWER CARD
       ===================================================== */

    .answer-card {
        background: #ffffff;
        border: 1px solid #dbeafe;
        border-left: 5px solid #4f7cff;

        border-radius: 14px;

        padding: 25px;
        margin-top: 20px;

        line-height: 1.7;
    }

    /* =====================================================
       MEDICAL SAFETY
       ===================================================== */

    .safety-card {
        background: #fff7ed;
        border: 1px solid #fed7aa;

        border-radius: 12px;

        padding: 16px;

        color: #9a3412;
        font-size: 13px;

        margin-top: 25px;
    }

    /* =====================================================
       BUTTONS
       ===================================================== */

    .stButton > button {
        border-radius: 10px !important;
        font-weight: 650 !important;
        min-height: 42px !important;
        transition: all 0.2s ease !important;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
    }

    /* =====================================================
       FILE UPLOADER
       ===================================================== */

    [data-testid="stFileUploader"] {
        background: #ffffff;
        border-radius: 14px;
    }

    /* =====================================================
       METRICS
       ===================================================== */

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 15px;
    }

    /* =====================================================
       MOBILE / SMALL SCREEN
       ===================================================== */

    @media (max-width: 900px) {

        .hero-title {
            font-size: 32px;
        }

        .hero-card {
            padding: 28px;
        }

        .feature-card {
            min-height: auto;
        }
    }

    </style>
    """,
    unsafe_allow_html=True
)
# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🧬 AutoImmune AI")

    st.caption(
        "Evidence-Grounded Medical Intelligence"
    )

    st.divider()

    if st.button(
        "🏠 Dashboard",
        use_container_width=True,
    ):
        st.session_state.page = "Dashboard"
        st.rerun()

    if st.button(
        "📄 Report Analyzer",
        use_container_width=True,
    ):
        st.session_state.page = "Report Analyzer"
        st.rerun()

    if st.button(
        "💬 AI Assistant",
        use_container_width=True,
    ):
        st.session_state.page = "AI Assistant"
        st.rerun()

    if st.button(
        "💊 Medication Knowledge",
        use_container_width=True,
    ):
        st.session_state.page = "Medication Knowledge"
        st.rerun()

    if st.button(
        "🔬 Live Research",
        use_container_width=True,
    ):
        st.session_state.page = "Live Research"
        st.rerun()

    if st.button(
        "📚 Evidence Explorer",
        use_container_width=True,
    ):
        st.session_state.page = "Evidence Explorer"
        st.rerun()

    if st.button(
        "🩺 Doctor Discussion",
        use_container_width=True,
    ):
        st.session_state.page = "Doctor Discussion"
        st.rerun()

    if st.button(
        "🕘 History",
        use_container_width=True,
    ):
        st.session_state.page = "History"
        st.rerun()

    st.divider()

    st.success("● RAG ENGINE ONLINE")

    st.caption(
        "FAISS + Embeddings + LLM"
    )


# ============================================================
# HERO
# ============================================================

def hero(title, subtitle, label):

    st.markdown(
        f"""
<div class="hero">
<div style="color:#15803d;font-weight:800;font-size:13px;">
{label}
</div>

<div class="hero-title">
{title}
</div>

<div class="hero-subtitle">
{subtitle}
</div>
</div>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# PIPELINE
# ============================================================

def show_pipeline():

    st.markdown(
        """
<div class="pipeline">

<h3>🔗 RAG Pipeline</h3>

<p style="font-size:17px;">
📄 Medical PDF
&nbsp; → &nbsp;
✂️ Chunking
&nbsp; → &nbsp;
🧠 Embeddings
&nbsp; → &nbsp;
🔎 FAISS
&nbsp; → &nbsp;
📚 Evidence
&nbsp; → &nbsp;
🤖 LLM
&nbsp; → &nbsp;
💡 Answer
</p>

</div>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# DASHBOARD
# ============================================================

def dashboard():

    hero(
        "AutoImmune AI",
        (
            "An evidence-grounded AI platform for analyzing "
            "medical reports, retrieving relevant biomedical "
            "evidence, and supporting informed healthcare discussions."
        ),
        "EVIDENCE-GROUNDED AI",
    )

    st.subheader("What would you like to do?")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            "### 📄 Analyze a Report"
        )

        st.write(
            "Upload a medical PDF and ask questions "
            "about its contents."
        )

        if st.button(
            "Open Report Analyzer →",
            use_container_width=True,
        ):
            st.session_state.page = "Report Analyzer"
            st.rerun()

    with col2:

        st.markdown(
            "### 💬 AI Assistant"
        )

        st.write(
            "Ask questions using the indexed biomedical "
            "knowledge base."
        )

        if st.button(
            "Open AI Assistant →",
            use_container_width=True,
        ):
            st.session_state.page = "AI Assistant"
            st.rerun()

    with col3:

        st.markdown(
            "### 📚 Evidence Explorer"
        )

        st.write(
            "See the sources and evidence retrieved "
            "by the RAG system."
        )

        if st.button(
            "Explore Evidence →",
            use_container_width=True,
        ):
            st.session_state.page = "Evidence Explorer"
            st.rerun()

    show_pipeline()

    st.subheader("System Architecture")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Retrieval",
            "FAISS",
        )

    with c2:
        st.metric(
            "Generation",
            "LLM",
        )

    with c3:
        st.metric(
            "Architecture",
            "RAG",
        )

    with c4:
        st.metric(
            "Evidence",
            "Grounded",
        )

    st.markdown(
        """
<div class="warning-box">
⚕️ <b>Medical Safety:</b>
AutoImmune AI provides educational and evidence-grounded
information. It does not replace a qualified healthcare
professional or provide a medical diagnosis.
</div>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# REPORT ANALYZER
# ============================================================

def report_analyzer():

    hero(
        "Medical Report Analyzer",
        (
            "Upload a medical PDF and ask questions about "
            "the report using retrieval-augmented generation."
        ),
        "RAG REPORT ANALYSIS",
    )

    uploaded_file = st.file_uploader(
        "📤 Upload your medical PDF",
        type=["pdf"],
    )

    if uploaded_file is None:
        st.info("Upload a PDF to begin.")
        return

    st.success(f"Uploaded: {uploaded_file.name}")

    # --------------------------------------------------------
    # Build a temporary FAISS store for this report
    # --------------------------------------------------------

    file_signature = (
        uploaded_file.name,
        len(uploaded_file.getvalue()),
    )

    if (
        st.session_state.get("report_file_signature")
        != file_signature
    ):
        try:
            with st.spinner(
                "Processing PDF, creating chunks and embeddings..."
            ):
                st.session_state.report_vector_store = (
                    UploadedReportVectorStore(uploaded_file)
                )
                st.session_state.report_file_signature = file_signature
                st.session_state.report_result = None

            st.success(
                "Report processed successfully. FAISS retrieval is ready."
            )

        except Exception as e:
            st.error("Could not process the uploaded PDF.")
            st.exception(e)
            return

    vector_store = st.session_state.report_vector_store

    st.divider()

    # --------------------------------------------------------
    # Report information
    # --------------------------------------------------------

    st.subheader("📄 Report Information")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Document", uploaded_file.name)

    with col2:
        st.metric(
            "Indexed Chunks",
            len(vector_store.documents),
        )

    st.divider()

    # --------------------------------------------------------
    # Ask question
    # --------------------------------------------------------

    st.subheader("❓ Ask a question about your report")

    question = st.text_input(
        "Question",
        placeholder=(
            "Example: What are the main findings in this report?"
        ),
    )

    if st.button(
        "🔎 Analyze Report",
        type="primary",
        use_container_width=True,
    ):

        if not question.strip():
            st.warning("Please enter a question.")
            return

        try:
            with st.spinner(
                "Retrieving evidence and generating answer..."
            ):
                # IMPORTANT: pass the vector store, not UploadedFile.
                # Keep the existing run_rag signature unchanged.
                result = run_rag(
                    question,
                    vector_store,
                )

            st.session_state.report_result = result

            # ----------------------------------------------------
            # Answer
            # ----------------------------------------------------

            st.subheader("🧠 AI Answer")

            if isinstance(result, dict):
                answer = result.get(
                    "answer",
                    result.get("response", str(result)),
                )

                st.markdown(
                    f"""
                    <div class="answer-card">
                    {answer}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # ------------------------------------------------
                # Retrieved evidence
                # ------------------------------------------------

                sources = result.get("sources", [])

                if sources:
                    st.subheader("📚 Retrieved Evidence")

                    for i, source in enumerate(
                        sources,
                        start=1,
                    ):
                        with st.expander(f"Evidence {i}"):
                            if isinstance(source, dict):
                                st.write(
                                    source.get(
                                        "text",
                                        source.get(
                                            "content",
                                            str(source),
                                        ),
                                    )
                                )

                                metadata = []

                                if source.get("source"):
                                    metadata.append(
                                        f"Source: {source['source']}"
                                    )

                                if source.get("page_number"):
                                    metadata.append(
                                        f"Page: {source['page_number']}"
                                    )

                                if "similarity_score" in source:
                                    metadata.append(
                                        "Similarity: "
                                        f"{source['similarity_score']:.3f}"
                                    )

                                if metadata:
                                    st.caption(" | ".join(metadata))
                            else:
                                st.write(source)

            else:
                st.write(result)

            # ----------------------------------------------------
            # Session history
            # ----------------------------------------------------

            answer_text = (
                result.get("answer", result.get("response", str(result)))
                if isinstance(result, dict)
                else str(result)
            )

            st.session_state.history.append({
                "question": question,
                "answer": answer_text,
            })

        except Exception as e:
            st.error("Report analysis failed.")
            st.exception(e)


# ============================================================
# AI ASSISTANT
# ============================================================

def ai_assistant():

    hero(
        "AI Assistant",
        (
            "Ask questions and retrieve answers from your "
            "biomedical knowledge base."
        ),
        "EVIDENCE ASSISTANT",
    )

    question = st.text_area(
        "💬 Ask your question",
        placeholder=(
            "Example: What is lupus nephritis?"
        ),
        height=120,
    )

    if st.button(
        "🔎 Ask AutoImmune AI",
        type="primary",
        use_container_width=True,
    ):

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

            return

        try:

            with st.spinner(
                "Searching evidence..."
            ):

                result = run_rag(
                    question,
                    None,
                )

            st.subheader(
                "💡 Answer"
            )

            if isinstance(result, dict):

                st.write(
                    result.get(
                        "answer",
                        result.get(
                            "response",
                            str(result),
                        ),
                    )
                )

            else:

                st.write(result)

        except Exception as e:

            st.error(
                "AI Assistant encountered an error."
            )

            st.exception(e)


# ============================================================
# MEDICATION KNOWLEDGE
# ============================================================

def medication_knowledge():

    hero(
        "Medication Knowledge",
        (
            "Explore medication-related information "
            "through the evidence system."
        ),
        "MEDICATION KNOWLEDGE",
    )

    st.info(
        "Medication information is for education and "
        "discussion with a healthcare professional."
    )

    medication = st.text_input(
        "Medication name",
        placeholder="Example: Hydroxychloroquine",
    )

    if st.button(
        "🔎 Search",
        type="primary",
        use_container_width=True,
    ):

        if not medication.strip():

            st.warning(
                "Enter a medication name."
            )

            return

        question = (
            f"What does the medical evidence say about "
            f"{medication}?"
        )

        try:

            with st.spinner(
                "Searching..."
            ):

                result = run_rag(
                    question,
                    None,
                )

            st.subheader(
                "📖 Information"
            )

            if isinstance(result, dict):

                st.write(
                    result.get(
                        "answer",
                        result.get(
                            "response",
                            str(result),
                        ),
                    )
                )

            else:

                st.write(result)

        except Exception as e:

            st.error(
                "Search failed."
            )

            st.exception(e)


# ============================================================
# LIVE RESEARCH
# ============================================================

def live_research():

    hero(
        "Live Research",
        (
            "Explore research-oriented questions using "
            "the biomedical evidence base."
        ),
        "RESEARCH EXPLORER",
    )

    query = st.text_area(
        "Research question",
        placeholder=(
            "Example: What does research say about "
            "autoimmune diseases?"
        ),
    )

    if st.button(
        "🔬 Explore",
        type="primary",
        use_container_width=True,
    ):

        if not query.strip():

            st.warning(
                "Enter a research question."
            )

            return

        try:

            with st.spinner(
                "Searching research evidence..."
            ):

                result = run_rag(
                    query,
                    None,
                )

            st.subheader(
                "🧠 Research Summary"
            )

            if isinstance(result, dict):

                st.write(
                    result.get(
                        "answer",
                        result.get(
                            "response",
                            str(result),
                        ),
                    )
                )

            else:

                st.write(result)

        except Exception as e:

            st.error(
                "Research search failed."
            )

            st.exception(e)


# ============================================================
# EVIDENCE EXPLORER
# ============================================================

def evidence_explorer():

    hero(
        "Evidence Explorer",
        (
            "Inspect retrieved evidence and understand "
            "what information the RAG system uses."
        ),
        "EVIDENCE RETRIEVAL",
    )

    query = st.text_input(
        "🔎 Search evidence",
        placeholder=(
            "Example: autoimmune disease treatment"
        ),
    )

    if st.button(
        "Retrieve Evidence",
        type="primary",
        use_container_width=True,
    ):

        if not query.strip():

            st.warning(
                "Enter a search query."
            )

            return

        try:

            result = run_rag(
                query,
                None,
            )

            st.subheader(
                "📚 Retrieved Information"
            )

            if isinstance(result, dict):

                st.write(
                    result.get(
                        "answer",
                        result.get(
                            "response",
                            str(result),
                        ),
                    )
                )

                sources = result.get(
                    "sources",
                    [],
                )

                if sources:

                    st.subheader(
                        "Sources"
                    )

                    for i, source in enumerate(
                        sources,
                        start=1,
                    ):

                        with st.expander(
                            f"Source {i}"
                        ):

                            st.write(source)

            else:

                st.write(result)

        except Exception as e:

            st.error(
                "Evidence retrieval failed."
            )

            st.exception(e)


# ============================================================
# DOCTOR DISCUSSION
# ============================================================

def doctor_discussion():

    hero(
        "Doctor Discussion",
        (
            "Prepare useful questions to discuss with "
            "your healthcare professional."
        ),
        "DISCUSSION PREPARATION",
    )

    topic = st.text_area(
        "What would you like to discuss?",
        placeholder=(
            "Describe the medical topic you want "
            "to discuss with your doctor."
        ),
        height=130,
    )

    if st.button(
        "🩺 Prepare Questions",
        type="primary",
        use_container_width=True,
    ):

        if not topic.strip():

            st.warning(
                "Enter a topic first."
            )

            return

        st.subheader(
            "Questions to discuss with your doctor"
        )

        st.markdown(
            """
- What do these findings mean in my situation?
- Does this require any follow-up?
- Are additional tests needed?
- What symptoms should I monitor?
- Are there medication-related concerns?
- When should I schedule a follow-up?
- What warning signs should I know about?
            """
        )

        st.info(
            "These are discussion prompts, not a diagnosis "
            "or treatment recommendation."
        )


# ============================================================
# HISTORY
# ============================================================

def history():

    hero(
        "Session History",
        (
            "Review the questions and answers generated "
            "during this session."
        ),
        "SESSION HISTORY",
    )

    if not st.session_state.history:

        st.info(
            "No questions asked yet."
        )

        return

    for i, item in enumerate(
        reversed(st.session_state.history),
        start=1,
    ):

        with st.expander(
            f"Question {i}: {item['question']}"
        ):

            st.write(
                item["answer"]
            )

    if st.button(
        "🗑️ Clear History",
        use_container_width=True,
    ):

        st.session_state.history = []

        st.rerun()


# ============================================================
# PAGE ROUTER
# ============================================================

if st.session_state.page == "Dashboard":

    dashboard()

elif st.session_state.page == "Report Analyzer":

    report_analyzer()

elif st.session_state.page == "AI Assistant":

    ai_assistant()

elif st.session_state.page == "Medication Knowledge":

    medication_knowledge()

elif st.session_state.page == "Live Research":

    live_research()

elif st.session_state.page == "Evidence Explorer":

    evidence_explorer()

elif st.session_state.page == "Doctor Discussion":

    doctor_discussion()

elif st.session_state.page == "History":

    history()