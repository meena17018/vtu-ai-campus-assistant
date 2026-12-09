%%writefile app.py
import os
import re
import time
import io
import hashlib
import fitz
import streamlit as st
import chromadb
from PIL import Image
from fpdf import FPDF
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from google import genai
from google.genai import types

st.set_page_config(
    page_title="VTU AI Campus Assistant",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 15% 10%, #131c31 0%, #0b0f19 55%, #080b12 100%);
        color: #f1f5f9;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1626 0%, #0a0e17 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.22);
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 6px;
        transition: all 0.2s ease;
        cursor: pointer;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background: rgba(79, 70, 229, 0.18);
        border-color: rgba(99, 102, 241, 0.55);
        transform: translateX(3px);
    }

    h1 {
        background: linear-gradient(90deg, #ffffff 0%, #93c5fd 50%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
        letter-spacing: -0.02em;
    }

    h2, h3 {
        color: #e2e8f0 !important;
        font-weight: 700 !important;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.72), rgba(15, 23, 42, 0.85));
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-top: 3px solid #6366f1;
        border-radius: 14px;
        padding: 16px 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }

    div[data-testid="stMetricValue"] {
        color: #38bdf8 !important;
        font-weight: 800 !important;
    }

    button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5 0%, #2563eb 100%) !important;
        border: 1px solid rgba(129, 140, 248, 0.4) !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.35) !important;
        transition: all 0.2s ease !important;
    }

    button[kind="primary"]:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(79, 70, 229, 0.55) !important;
    }

    button[kind="secondary"] {
        background: rgba(30, 41, 59, 0.65) !important;
        border: 1px solid rgba(148, 163, 184, 0.25) !important;
        border-radius: 10px !important;
        transition: all 0.2s ease !important;
    }

    button[kind="secondary"]:hover {
        border-color: #6366f1 !important;
        background: rgba(79, 70, 229, 0.15) !important;
    }

    section[data-testid="stFileUploaderDropzone"] {
        background: rgba(15, 23, 42, 0.7) !important;
        border: 1.5px dashed rgba(99, 102, 241, 0.45) !important;
        border-radius: 12px !important;
    }

    div[data-testid="stExpander"] {
        background: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 12px !important;
    }

    div[data-testid="stChatMessage"] {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }

    div[data-testid="stAlert"] {
        border-radius: 10px !important;
    }
</style>
""", unsafe_allow_html=True)
@st.cache_resource
def load_system():
    import zipfile
    if os.path.exists("vector_db.zip") and not os.path.exists("./vector_db/chroma.sqlite3"):
        with zipfile.ZipFile("vector_db.zip", "r") as zf:
            zf.extractall("./vector_db")

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    db = chromadb.PersistentClient(path=os.environ.get("VECTOR_DB_DIR", "./vector_db"))
    collection = db.get_or_create_collection(
        name="vtu_textbook_chunks",
        metadata={"hnsw:space": "cosine"}
    )
    data = collection.get(include=["documents", "metadatas"])
    documents = data["documents"] or []
    metadatas = data["metadatas"] or []
    tokenized = [re.findall(r"\w+", d.lower()) for d in documents] if documents else []
    bm25 = BM25Okapi(tokenized) if tokenized else None
    api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", "")
    client = genai.Client(api_key=api_key)
    return model, collection, documents, metadatas, bm25, client

def index_uploaded_pdf(uploaded_file, subject_name, model, collection):
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    book_name = os.path.splitext(uploaded_file.name)[0]

    chunk_size = 1000
    overlap = 200
    docs, embeddings, metas, ids = [], [], [], []

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                emb = model.encode(chunk_text, normalize_embeddings=True).tolist()
                cid = hashlib.sha256(f"{book_name}_{page_num}_{chunk_text}".encode()).hexdigest()
                docs.append(chunk_text)
                embeddings.append(emb)
                metas.append({
                    "book": book_name,
                    "subject": subject_name.strip() or "VTU Subject",
                    "page": int(page_num)
                })
                ids.append(cid)
            start += chunk_size - overlap

    if ids:
        for i in range(0, len(ids), 64):
            collection.upsert(
                ids=ids[i:i + 64],
                documents=docs[i:i + 64],
                embeddings=embeddings[i:i + 64],
                metadatas=metas[i:i + 64]
            )
    return len(ids), len(doc)

def hybrid_retrieve(query, model, collection, documents, metadatas, bm25, top_k=4):
    if collection.count() == 0:
        return []
    vector = model.encode(query, normalize_embeddings=True)
    semantic = collection.query(
        query_embeddings=[vector.tolist()],
        n_results=min(top_k, collection.count())
    )
    combined = {}
    for i, doc in enumerate(semantic["documents"][0]):
        meta = semantic["metadatas"][0][i]
        key = doc[:120]
        combined[key] = {"text": doc, "metadata": meta}

    if bm25 is not None and documents:
        q_tokens = re.findall(r"\w+", query.lower())
        scores = bm25.get_scores(q_tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        for idx in ranked:
            if scores[idx] > 0:
                doc = documents[idx]
                key = doc[:120]
                if key not in combined:
                    combined[key] = {"text": doc, "metadata": metadatas[idx]}

    return list(combined.values())[:top_k]

def format_context(results):
    context = ""
    sources = []
    for i, item in enumerate(results, 1):
        meta = item["metadata"] or {}
        book = meta.get("book", "VTU Textbook")
        subject = meta.get("subject", "General")
        page = meta.get("page", "Unknown")
        doc = item["text"]
        context += f"\n[Source {i}] Book: {book} | Subject: {subject} | Page: {page}\nContent: {doc}\n"
        sources.append((book, subject, page, doc))
    return context, sources

def build_pointwise_fallback(sources):
    """Creates clean student-friendly bullet points without showing raw PDF filenames."""
    bullets = ["**📌 Key Points to Remember:**\n"]
    seen = set()
    for _, _, _, doc in sources[:3]:
        # Strip PDF headers/footers like "Artificial Intelligence-BCS515B Module 1"
        cleaned_doc = re.sub(r"[A-Za-z0-9\s\-]+BCS\d+[A-Z]?\s*(Module\s*\d+)?", "", doc)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned_doc) if len(s.strip()) > 30]
        for sent in sentences[:3]:
            clean_s = re.sub(r"^[•\-\*\d\.]+\s*", "", sent).strip()
            if clean_s and clean_s[:40] not in seen:
                seen.add(clean_s[:40])
                bullets.append(f"- {clean_s}")
    return "\n".join(bullets)

def call_gemini_with_fallback(client, prompt, retrieved_sources=None, images=None, temperature=0.3, fallback_mode="raw"):
    candidate_models = list(dict.fromkeys([
        os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]))
    contents = [prompt] + (images if images else [])

    for model_name in candidate_models:
        try:
            cfg_kwargs = {
                "temperature": temperature,
                "http_options": types.HttpOptions(timeout=20000),
            }
            if "2.5" in model_name:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            if response and response.text:
                return response.text
        except Exception:
            continue

    if retrieved_sources:
        if fallback_mode == "points":
            return build_pointwise_fallback(retrieved_sources)
        fallback = "### Direct Textbook Citations\n\n"
        for idx, (book, subject, page, doc) in enumerate(retrieved_sources, 1):
            fallback += f"**Source {idx} — {book} ({subject}, Page {page}):**\n> {doc.strip()}\n\n"
        return fallback
    return "Unable to reach Gemini API right now. Please try again in a moment."

def sanitize_pdf_text(text):
    replacements = {
        "\u2022": "-", "\u25cf": "-", "\u25aa": "-",
        "\u2013": "-", "\u2014": "--",
        "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2026": "...", "\u2192": "->",
        "\u2264": "<=", "\u2265": ">=",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return text.encode("latin-1", "ignore").decode("latin-1")

class StudyNotesPDF(FPDF):
    def __init__(self, topic_title):
        super().__init__()
        self.topic_title = sanitize_pdf_text(topic_title)
        self.set_auto_page_break(auto=True, margin=18)

    def header(self):
        self.set_fill_color(24, 54, 97)
        self.rect(0, 0, 210, 22, "F")
        self.set_xy(12, 6)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(255, 255, 255)
        self.cell(0, 6, "VTU CAMPUS KNOWLEDGE ASSISTANT  |  EXAM REVISION NOTES", ln=True)
        self.set_x(12)
        self.set_font("Helvetica", "", 9)
        self.set_text_color(210, 225, 245)
        self.cell(0, 5, f"Topic: {self.topic_title[:75]}", ln=True)
        self.ln(8)

    def footer(self):
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"Generated from VTU Grounded Textbook Knowledge Base  |  Page {self.page_no()}", align="C")

def build_organized_pdf(title, body_text):
    pdf = StudyNotesPDF(title)
    pdf.add_page()
    pdf.set_fill_color(240, 244, 250)
    pdf.set_draw_color(24, 54, 97)
    pdf.set_line_width(0.4)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(24, 54, 97)
    clean_title = sanitize_pdf_text(title).strip().rstrip("?")
    pdf.multi_cell(0, 10, f"Study Guide: {clean_title}", border="L", fill=True)
    pdf.ln(4)

    for raw_line in body_text.splitlines():
        line = sanitize_pdf_text(raw_line).strip()
        if not line:
            pdf.ln(2.5)
            continue
        if line.startswith("### "):
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 11.5)
            pdf.set_text_color(35, 85, 145)
            pdf.multi_cell(0, 6.5, line.replace("### ", "").replace("**", ""))
            pdf.ln(1)
        elif line.startswith("## ") or line.startswith("# "):
            pdf.ln(4)
            heading_text = re.sub(r"^#+\s*", "", line).replace("**", "")
            pdf.set_fill_color(232, 239, 248)
            pdf.set_font("Helvetica", "B", 12.5)
            pdf.set_text_color(20, 48, 88)
            pdf.multi_cell(0, 7.5, f"  {heading_text}", fill=True)
            pdf.ln(1.5)
        elif line.startswith("- ") or line.startswith("* "):
            bullet_body = line[2:].strip()
            pdf.set_font("Helvetica", "", 10.5)
            pdf.set_text_color(35, 35, 35)
            pdf.set_x(16)
            bold_match = re.match(r"^\*\*(.+?)\*\*(.*)$", bullet_body)
            if bold_match:
                lead, rest = bold_match.groups()
                pdf.set_font("Helvetica", "B", 10.5)
                pdf.write(6, f"- {lead}")
                pdf.set_font("Helvetica", "", 10.5)
                pdf.multi_cell(0, 6, rest.replace("**", ""))
            else:
                pdf.multi_cell(0, 6, f"- {bullet_body.replace('**', '')}")
            pdf.ln(0.8)
        elif re.match(r"^\d+\.\s+", line):
            pdf.set_x(15)
            bold_match = re.match(r"^(\d+\.\s+\*\*.+?\*\*)(.*)$", line)
            if bold_match:
                lead, rest = bold_match.groups()
                pdf.set_font("Helvetica", "B", 10.5)
                pdf.set_text_color(24, 54, 97)
                pdf.write(6, lead.replace("**", ""))
                pdf.set_font("Helvetica", "", 10.5)
                pdf.set_text_color(35, 35, 35)
                pdf.multi_cell(0, 6, rest.replace("**", ""))
            else:
                pdf.set_font("Helvetica", "", 10.5)
                pdf.set_text_color(35, 35, 35)
                pdf.multi_cell(0, 6, line.replace("**", ""))
            pdf.ln(0.8)
        elif line.startswith("---"):
            pdf.ln(2)
            y = pdf.get_y()
            pdf.set_draw_color(200, 210, 225)
            pdf.line(12, y, 198, y)
            pdf.ln(3)
        else:
            clean_para = line.replace("**", "").replace("`", "")
            pdf.set_font("Helvetica", "", 10.5)
            pdf.set_text_color(40, 40, 40)
            pdf.multi_cell(0, 6, clean_para)
            pdf.ln(1)

    return bytes(pdf.output())

st.title("🎓 VTU Campus Knowledge Assistant")
st.caption("Hybrid RAG (Semantic + BM25) & Conversational AI Study Assistant for VTU Students")
st.markdown(
    """
    <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:14px;">
        <span style="background:rgba(56,189,248,0.12); border:1px solid rgba(56,189,248,0.35); color:#38bdf8; padding:4px 12px; border-radius:999px; font-size:12px; font-weight:600;">⚡ Hybrid Semantic + BM25 RAG</span>
        <span style="background:rgba(16,185,129,0.12); border:1px solid rgba(16,185,129,0.35); color:#34d399; padding:4px 12px; border-radius:999px; font-size:12px; font-weight:600;">🛡️ VTU Syllabus Hallucination Guardrail</span>
        <span style="background:rgba(168,85,247,0.12); border:1px solid rgba(168,85,247,0.35); color:#c084fc; padding:4px 12px; border-radius:999px; font-size:12px; font-weight:600;">👁️ Gemini Vision Handwriting OCR</span>
    </div>
    """,
    unsafe_allow_html=True
)

with st.spinner("Loading textbook knowledge base..."):
    model, collection, documents, metadatas, bm25, client = load_system()

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a feature",
    [
        "Ask Your Doubt",
        "Generate Exam Answers",
        "Answer Paper Evaluation",
        "Generate PDF Notes",
        "Textbook Management"
    ]
)
st.sidebar.divider()
st.sidebar.success(f"Indexed Textbook Chunks: {collection.count()}")

# --- 1. ASK YOUR DOUBT (PARALLEL: TEXTBOOK ON LEFT + CHATGPT POINT-WISE TUTOR ON RIGHT) ---
if page == "Ask Your Doubt":
    col_hdr, col_clr = st.columns([4, 1])
    with col_hdr:
        st.header("💬 Ask Your Doubt (Parallel Textbook + ChatGPT View)")
        st.caption("Left: Strictly grounded VTU textbook answer | Right: ChatGPT-style student-friendly points derived from the textbook answer.")
    with col_clr:
        st.write("")
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(msg["question"])
        with st.chat_message("assistant"):
            col_tb, col_gpt = st.columns(2)
            with col_tb:
                st.markdown("#### 📘 Strict VTU Textbook Answer")
                st.info("Grounded strictly in uploaded VTU syllabus")
                st.markdown(msg["textbook_answer"])
            with col_gpt:
                st.markdown("#### 🤖 ChatGPT Tutor Breakdown")
                st.success("Student-friendly points from the textbook answer")
                st.markdown(msg["chatgpt_answer"])
            if msg.get("sources"):
                with st.expander("📚 View Retrieved Textbook Citations"):
                    for book, subj, pg, doc in msg["sources"]:
                        st.markdown(f"**{book} ({subj}) — Page {pg}**")
                        st.caption(doc)

    user_query = st.chat_input("Ask any VTU syllabus question to see both answers side-by-side...")
    if user_query:
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("⚡ Generating textbook answer & ChatGPT points..."):
                results = hybrid_retrieve(user_query, model, collection, documents, metadatas, bm25, top_k=4)
                context, sources = format_context(results)

                fast_dual_prompt = f"""
                You are both a strict VTU Textbook Engine and a friendly ChatGPT-style Student Tutor.
                Generate BOTH sections below in ONE response separated strictly by `===SPLIT===`.

                SECTION 1 (Before `===SPLIT===`):
                Write a **Strict VTU Textbook Answer** using ONLY the VTU Textbook Content below. Keep it accurate to the syllabus and end with exact Textbook & Page citations.

                ===SPLIT===

                SECTION 2 (After `===SPLIT===`):
                Read the Section 1 VTU Textbook Answer you just wrote and convert it into a **ChatGPT-style Student-Friendly Point-Wise Explanation**:
                - **🎯 Simple Meaning (1–2 Lines):** Plain-English summary any student can grasp instantly.
                - **📌 Key Points to Remember:** 4 to 6 crisp bullet points with **bold keywords** extracted from the textbook answer.
                - **💡 Real-Life Example:** One relatable practical example illustrating the textbook concept.
                - **✍️ VTU Exam Writing Tip:** What keywords/points to underline in the exam.

                VTU TEXTBOOK CONTENT:
                {context}

                STUDENT QUESTION:
                {user_query}
                """

                raw_dual = call_gemini_with_fallback(client, fast_dual_prompt, sources, temperature=0.25, fallback_mode="raw")

                if "===SPLIT===" in raw_dual:
                    textbook_answer, chatgpt_answer = [part.strip() for part in raw_dual.split("===SPLIT===", 1)]
                else:
                    textbook_answer = raw_dual.strip()
                    chatgpt_answer = build_pointwise_fallback(sources) if sources else raw_dual.strip()

            col_tb, col_gpt = st.columns(2)
            with col_tb:
                st.markdown("#### 📘 Strict VTU Textbook Answer")
                st.info("Grounded strictly in uploaded VTU syllabus")
                st.markdown(textbook_answer)
            with col_gpt:
                st.markdown("#### 🤖 ChatGPT Tutor Breakdown")
                st.success("Student-friendly points from the textbook answer")
                st.markdown(chatgpt_answer)

            if sources:
                with st.expander("📚 View Retrieved Textbook Citations"):
                    for book, subj, pg, doc in sources:
                        st.markdown(f"**{book} ({subj}) — Page {pg}**")
                        st.caption(doc)

        st.session_state.chat_history.append({
            "question": user_query,
            "textbook_answer": textbook_answer,
            "chatgpt_answer": chatgpt_answer,
            "sources": sources
        })

# --- 2. GENERATE EXAM ANSWERS (CHATGPT POINT-WISE MARK-SCALED MODEL ANSWERS) ---
elif page == "Generate Exam Answers":
    st.header("📝 Generate VTU Exam Answers")
    st.caption("Reads your VTU textbook and generates clean, ChatGPT-style point-wise exam answers scaled strictly to the selected marks.")
    col1, col2 = st.columns([3, 1])
    with col1:
        exam_q = st.text_input("Exam Question:", placeholder="e.g., Define Artificial Intelligence and explain its four approaches.")
    with col2:
        marks = st.selectbox("Marks Weightage:", ["2 Marks (Short Answer)", "5 Marks (Medium Answer)", "10 Marks (Detailed Essay)"])

    if st.button("Generate Exam-Ready Answer", type="primary"):
        if exam_q.strip():
            with st.spinner(f"⚡ Reading textbook & drafting {marks} point-wise answer..."):
                results = hybrid_retrieve(exam_q, model, collection, documents, metadatas, bm25, top_k=5)
                context, sources = format_context(results)
                prompt = f"""
                You are a senior VTU professor and ChatGPT-style study coach.
                Carefully read the VTU Textbook Content below and write a **crisp, point-wise, student-friendly VTU exam answer** tailored strictly to **{marks}**:

                - **If 2 Marks:** Start with a clear 1–2 line definition, followed by **3 concise bullet points** with **bold keywords** (under 90 words).
                - **If 5 Marks:** Start with a clear definition, followed by **5 to 6 structured bullet points** with **bold lead-in terms**, a quick example or text flow, and textbook citation.
                - **If 10 Marks:** Provide a structured **Introduction/Definition**, **8 to 10 detailed categorized bullet points** with **bold sub-points**, **Advantages/Applications**, and **Textbook & Page citations**.

                Always use clean `- **Key Point:** Explanation` bullet points so a student can memorize and write it directly in the VTU exam.

                VTU TEXTBOOK CONTENT:
                {context}

                EXAM QUESTION:
                {exam_q}
                """
                exam_ans = call_gemini_with_fallback(client, prompt, sources, temperature=0.25, fallback_mode="points")
            st.markdown(f"### 🤖 Point-Wise Model Answer ({marks})")
            st.markdown(exam_ans)
        else:
            st.warning("Please enter an exam question.")

# --- 3. ANSWER PAPER EVALUATION ---
elif page == "Answer Paper Evaluation":
    st.header("✅ VTU Answer Paper Evaluation (Typed & Handwritten OCR)")
    st.caption("Upload a photo of a handwritten VTU answer sheet or paste typed text to grade against your indexed VTU textbooks.")
    col_q, col_m = st.columns([3, 1])
    with col_q:
        eval_question = st.text_input("Exam Question:", placeholder="e.g., Explain the Waterfall Model with a neat diagram and its limitations.", key="eval_q")
    with col_m:
        max_marks = st.selectbox("Max Marks:", [2, 5, 8, 10, 15, 20], index=3, key="eval_m")

    tab_img, tab_txt = st.tabs(["📷 Upload Handwritten Sheet", "⌨️ Paste Typed Answer"])
    uploaded_images = []
    with tab_img:
        uploaded_files = st.file_uploader("Upload handwritten answer image(s) (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, key="hw_up")
        if uploaded_files:
            img_cols = st.columns(min(len(uploaded_files), 3))
            for idx, file in enumerate(uploaded_files):
                pil_img = Image.open(file).convert("RGB")
                uploaded_images.append(pil_img)
                with img_cols[idx % 3]:
                    st.image(pil_img, caption=f"Page {idx + 1}: {file.name}", use_container_width=True)
    with tab_txt:
        typed_answer = st.text_area("Student's Typed Answer (optional if image uploaded):", height=180, placeholder="Paste student answer text here...", key="typed_ans")

    if st.button("🔍 Evaluate & Grade Answer", type="primary", use_container_width=True):
        if not eval_question.strip():
            st.warning("Please enter the exam question first.")
        elif not uploaded_images and not typed_answer.strip():
            st.warning("Please upload a handwritten answer image or paste a typed answer.")
        else:
            with st.spinner("Retrieving VTU textbook scheme & analyzing answer..."):
                retrieved_chunks = hybrid_retrieve(eval_question, model, collection, documents, metadatas, bm25, top_k=5)
                if not retrieved_chunks:
                    st.error("No matching textbook content found.")
                    st.stop()
                context_block, sources = format_context(retrieved_chunks)
                hw_note = "1. **Handwritten Transcription:** Transcribe the handwritten text and any diagram labels from the image(s).\n" if uploaded_images else ""
                typed_note = f"\n### Student's Typed Answer:\n{typed_answer.strip()}\n" if typed_answer.strip() else ""
                eval_prompt = f"You are a strict VTU exam evaluator. Grade the student's answer ONLY against the VTU Textbook Reference Context.\n\nExam Question ({max_marks} Marks): {eval_question}\n\nOfficial VTU Textbook Context:\n{context_block}\n{typed_note}\n\nProvide:\n{hw_note}2. **Score & Verdict** out of {max_marks} marks\n3. **Criterion-Wise Mark Breakdown Table**\n4. **Strengths**\n5. **Missed / Incorrect Points**\n6. **How to Score Full {max_marks}/{max_marks} Marks**"
                grading_report = call_gemini_with_fallback(client, eval_prompt, sources, images=uploaded_images or None, temperature=0.1)
                st.success("Evaluation Complete!")
                st.markdown(grading_report)

# --- 4. GENERATE PDF NOTES (MULTI-QUESTION + MARKS BATCH -> CHATGPT POINT-WISE PDF) ---
elif page == "Generate PDF Notes":
    st.header("📄 Generate Multi-Question Revision PDF Notes")
    st.caption("Add multiple VTU exam questions with marks, submit all together, and get ChatGPT-style point-wise answers from your textbooks in one PDF.")

    if "pdf_question_list" not in st.session_state:
        st.session_state.pdf_question_list = [
            {"question": "What are Software Engineering Practice principles?", "marks": "5 Marks"}
        ]

    pdf_title = st.text_input("Study Guide / Module Title:", value="VTU Module Revision Q&A Guide", key="pdf_title")

    st.subheader("➕ Add Questions & Marks")
    col_in_q, col_in_m, col_in_btn = st.columns([4, 1.5, 1.2])
    with col_in_q:
        new_q_text = st.text_input("Question:", placeholder="e.g., Explain the Waterfall Model and its limitations.", key="new_pdf_q", label_visibility="collapsed")
    with col_in_m:
        new_q_marks = st.selectbox("Marks:", ["2 Marks", "5 Marks", "8 Marks", "10 Marks"], index=1, key="new_pdf_m", label_visibility="collapsed")
    with col_in_btn:
        if st.button("➕ Add Question", use_container_width=True):
            if new_q_text.strip():
                st.session_state.pdf_question_list.append({"question": new_q_text.strip(), "marks": new_q_marks})
                st.rerun()
            else:
                st.warning("Type a question first.")

    if st.session_state.pdf_question_list:
        st.markdown(f"**Queued Questions ({len(st.session_state.pdf_question_list)}):**")
        for idx, item in enumerate(st.session_state.pdf_question_list):
            q_col1, q_col2, q_col3 = st.columns([5, 1.3, 0.7])
            with q_col1:
                st.markdown(f"**Q{idx + 1}.** {item['question']}")
            with q_col2:
                st.info(f"🎯 {item['marks']}")
            with q_col3:
                if st.button("✖", key=f"del_pdf_q_{idx}"):
                    st.session_state.pdf_question_list.pop(idx)
                    st.rerun()

        col_sub, col_clr = st.columns([4, 1])
        with col_sub:
            gen_all = st.button(f"🚀 Submit All {len(st.session_state.pdf_question_list)} Questions & Generate PDF", type="primary", use_container_width=True)
        with col_clr:
            if st.button("🗑️ Clear All", use_container_width=True):
                st.session_state.pdf_question_list = []
                st.rerun()

        if gen_all:
            compiled_sections = []
            progress = st.progress(0, text="Reading textbooks & generating ChatGPT-style point-wise answers...")
            total_q = len(st.session_state.pdf_question_list)
            for idx, item in enumerate(st.session_state.pdf_question_list, 1):
                q_text, q_marks = item["question"], item["marks"]
                progress.progress((idx - 1) / total_q, text=f"Processing Q{idx}/{total_q} ({q_marks})...")
                results = hybrid_retrieve(q_text, model, collection, documents, metadatas, bm25, top_k=5)
                context, sources = format_context(results)
                prompt = f"""
                You are a senior VTU professor and ChatGPT-style study coach.
                Carefully read the VTU Textbook Content below and write a **crisp, student-friendly, point-wise VTU exam answer** tailored strictly to **{q_marks}**:
                - **2 Marks:** 1–2 line definition + **3 to 4 concise bullet points** with **bold keywords**.
                - **5 Marks:** Clear definition + **5 to 6 structured bullet points** with **bold lead-in keywords** + practical example.
                - **8 Marks / 10 Marks:** Clear introduction + **8 to 10 detailed categorized bullet points** with **bold sub-points** + advantages/applications + quick exam takeaway.

                Format strictly with clean `- **Key Point:** Explanation` bullet points.

                VTU TEXTBOOK CONTENT:
                {context}

                EXAM QUESTION ({q_marks}):
                {q_text}
                """
                ans_md = call_gemini_with_fallback(client, prompt, sources, temperature=0.3, fallback_mode="points")
                compiled_sections.append(f"## Q{idx}. {q_text} [{q_marks}]\n\n{ans_md.strip()}\n\n---")

            progress.progress(1.0, text="Formatting PDF...")
            full_notes_md = "\n\n".join(compiled_sections)
            pdf_bytes = build_organized_pdf(pdf_title.strip() or "VTU Revision Notes", full_notes_md)
            st.success(f"Generated point-wise revision notes for all {total_q} questions!")
            st.download_button("⬇️ Download Complete Multi-Question Study Notes (PDF)", data=pdf_bytes, file_name=f"{re.sub(r'[^a-zA-Z0-9]+', '_', pdf_title.strip() or 'VTU_Notes')}.pdf", mime="application/pdf", type="primary")
            st.markdown("### 📖 Generated Notes Preview")
            st.markdown(full_notes_md)

# --- 5. TEXTBOOK MANAGEMENT ---
elif page == "Textbook Management":
    st.header("📚 Textbook Knowledge Base Management")
    st.write("Add your own VTU textbook PDFs or remove textbooks you no longer need.")

    book_stats, pages = {}, set()
    for m in metadatas:
        if m:
            b_name = m.get("book", "VTU Textbook")
            s_name = m.get("subject", "General")
            if b_name not in book_stats:
                book_stats[b_name] = {"count": 0, "subjects": set()}
            book_stats[b_name]["count"] += 1
            book_stats[b_name]["subjects"].add(s_name)
            if "page" in m:
                pages.add(m["page"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Indexed Chunks", collection.count())
    c2.metric("Textbooks Loaded", len(book_stats))
    c3.metric("Unique Pages Covered", len(pages))

    st.divider()
    st.subheader("➕ Add a New Textbook / Module PDF")
    col_up1, col_up2 = st.columns([2, 1])
    with col_up1:
        new_pdf = st.file_uploader("Select VTU Textbook or Notes PDF", type=["pdf"], key="add_book_pdf")
    with col_up2:
        new_subject = st.text_input("Subject Name / Code:", placeholder="e.g., Operating Systems (BCS403)", key="add_book_subj")

    if st.button("📥 Index Textbook into Knowledge Base", type="primary"):
        if new_pdf is not None:
            with st.spinner(f"Extracting and indexing '{new_pdf.name}'..."):
                num_chunks, num_pages = index_uploaded_pdf(new_pdf, new_subject, model, collection)
                st.cache_resource.clear()
            st.success(f"Added '{new_pdf.name}' ({num_pages} pages -> {num_chunks} chunks)!")
            time.sleep(0.8)
            st.rerun()
        else:
            st.warning("Please select a PDF file first.")

    st.divider()
    st.subheader("🗂️ Manage Indexed Textbooks")
    if not book_stats:
        st.info("No textbooks indexed yet.")
    else:
        for b_name, info in sorted(book_stats.items()):
            col_b1, col_b2, col_b3 = st.columns([3, 2, 1])
            with col_b1:
                st.markdown(f"**📘 {b_name}**")
                st.caption(f"Subject(s): {', '.join(info['subjects'])}")
            with col_b2:
                st.write(f"**{info['count']}** indexed chunks")
            with col_b3:
                if st.button("🗑️ Delete", key=f"del_{b_name}", use_container_width=True):
                    collection.delete(where={"book": b_name})
                    st.cache_resource.clear()
                    st.toast(f"Deleted '{b_name}'.")
                    time.sleep(0.6)
                    st.rerun()
