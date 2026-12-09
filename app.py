import os
import re
import io
import hashlib
import zipfile
import fitz
import streamlit as st
import chromadb
from PIL import Image
from fpdf import FPDF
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
    html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
    .stApp { background: radial-gradient(circle at 15% 10%, #131c31 0%, #0b0f19 55%, #080b12 100%); color: #f1f5f9; }
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f1626 0%, #0a0e17 100%); border-right: 1px solid rgba(99, 102, 241, 0.22); }
    h1 { background: linear-gradient(90deg, #ffffff 0%, #93c5fd 50%, #38bdf8 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800 !important; }
    h2, h3 { color: #e2e8f0 !important; font-weight: 700 !important; }
    button[kind="primary"] { background: linear-gradient(135deg, #4f46e5 0%, #2563eb 100%) !important; border-radius: 10px !important; font-weight: 600 !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_system():
    if os.path.exists("vector_db.zip") and not os.path.exists("./vector_db/chroma.sqlite3"):
        with zipfile.ZipFile("vector_db.zip", "r") as zf:
            zf.extractall("./vector_db")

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
    return collection, documents, metadatas, bm25, client

def index_uploaded_pdf(uploaded_file, subject_name, collection):
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    book_name = os.path.splitext(uploaded_file.name)[0]
    chunk_size, overlap = 1000, 200
    docs, metas, ids = [], [], []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                cid = hashlib.sha256(f"{book_name}_{page_num}_{chunk_text}".encode()).hexdigest()
                docs.append(chunk_text)
                metas.append({
                    "book": book_name,
                    "subject": subject_name.strip() or "VTU Subject",
                    "page": int(page_num)
                })
                ids.append(cid)
            start += chunk_size - overlap
    if ids:
        for i in range(0, len(ids), 64):
            collection.upsert(ids=ids[i:i + 64], documents=docs[i:i + 64], metadatas=metas[i:i + 64])
    return len(ids), len(doc)

def retrieve_chunks(query, documents, metadatas, bm25, top_k=4):
    if not documents:
        return []
    combined = {}
    if bm25 is not None:
        q_tokens = re.findall(r"\w+", query.lower())
        scores = bm25.get_scores(q_tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        for idx in ranked:
            if scores[idx] > 0:
                doc = documents[idx]
                combined[doc[:120]] = {"text": doc, "metadata": metadatas[idx]}
    if not combined:
        for doc, meta in zip(documents[:top_k], metadatas[:top_k]):
            combined[doc[:120]] = {"text": doc, "metadata": meta}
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

def call_gemini(client, prompt, images=None, temperature=0.3):
    models = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
    contents = [prompt] + (images if images else [])
    last_err = ""
    for m in models:
        try:
            cfg = {"temperature": temperature, "http_options": types.HttpOptions(timeout=25000)}
            if "2.5" in m:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            resp = client.models.generate_content(
                model=m,
                contents=contents,
                config=types.GenerateContentConfig(**cfg)
            )
            if resp and resp.text:
                return resp.text
        except Exception as e:
            last_err = str(e)
            continue
    return f"Gemini API error ({last_err}). Check your GEMINI_API_KEY in Streamlit Secrets."

def sanitize_pdf_text(text):
    replacements = {
        "\u2022": "-", "\u25cf": "-", "\u25aa": "-",
        "\u2013": "-", "\u2014": "--", "\u2018": "'",
        "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2026": "...", "\u2192": "->", "\u2264": "<=", "\u2265": ">="
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return text.encode("latin-1", "ignore").decode("latin-1")

def build_pdf(title, body_text):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(0, 10, f"VTU Study Notes: {sanitize_pdf_text(title)}")
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 11)
    for line in body_text.splitlines():
        clean = sanitize_pdf_text(line).replace("**", "").replace("### ", "").replace("## ", "").replace("# ", "")
        if clean.strip():
            pdf.multi_cell(0, 6, clean)
        else:
            pdf.ln(3)
    return bytes(pdf.output())

st.title("🎓 VTU Campus Knowledge Assistant")
st.caption("Grounded VTU Syllabus RAG & Exam Preparation Assistant")

collection, documents, metadatas, bm25, client = load_system()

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

if page == "Ask Your Doubt":
    st.header("💬 Ask Your Doubt")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

    for msg in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(msg["q"])
        with st.chat_message("assistant"):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### 📘 Strict VTU Textbook Answer")
                st.markdown(msg["tb"])
            with c2:
                st.markdown("#### 🤖 ChatGPT Tutor Breakdown")
                st.markdown(msg["gpt"])

    user_query = st.chat_input("Ask any VTU syllabus question...")
    if user_query:
        results = retrieve_chunks(user_query, documents, metadatas, bm25, top_k=4)
        context, _ = format_context(results)
        prompt = f"""
        Generate two sections separated strictly by `===SPLIT===`.
        Section 1: Strict VTU Textbook Answer grounded ONLY in the context below with citations.
        ===SPLIT===
        Section 2: Student-friendly bullet-point explanation with Simple Meaning, Key Points, Real-Life Example, and VTU Exam Writing Tip.
        CONTEXT: {context}
        QUESTION: {user_query}
        """
        raw = call_gemini(client, prompt, temperature=0.25)
        if "===SPLIT===" in raw:
            tb_ans, gpt_ans = raw.split("===SPLIT===", 1)
        else:
            tb_ans, gpt_ans = raw, raw
        st.session_state.chat_history.append({"q": user_query, "tb": tb_ans.strip(), "gpt": gpt_ans.strip()})
        st.rerun()

elif page == "Generate Exam Answers":
    st.header("📝 Generate VTU Exam Answers")
    question = st.text_area("Enter VTU Exam Question:", height=100)
    marks = st.selectbox("Select Allotted Marks:", ["2 Marks", "5 Marks", "8 Marks", "10 Marks"])

    if st.button("Generate Exam Answer", type="primary"):
        if not question.strip():
            st.warning("Please enter a question first.")
        else:
            with st.spinner("Generating VTU exam-ready answer..."):
                results = retrieve_chunks(question, documents, metadatas, bm25, top_k=5)
                context, _ = format_context(results)
                prompt = f"""
                Write a complete, structured VTU university exam answer for **{marks}** using ONLY the textbook context below.
                Use clear headings, bullet points, definitions, and diagrams/tables in text where relevant.
                TEXTBOOK CONTEXT:
                {context}
                QUESTION: {question}
                """
                st.session_state.exam_answer = call_gemini(client, prompt, temperature=0.25)

    if "exam_answer" in st.session_state:
        st.markdown("---")
        st.markdown(st.session_state.exam_answer)

elif page == "Answer Paper Evaluation":
    st.header("✍️ Handwritten Answer Paper Evaluation")
    q_text = st.text_input("Question asked in exam:")
    max_marks = st.number_input("Max Marks:", min_value=1, max_value=20, value=10)
    uploaded_img = st.file_uploader("Upload Handwritten Answer Sheet (PNG/JPG)", type=["png", "jpg", "jpeg"])

    if st.button("Evaluate Answer Sheet", type="primary"):
        if not uploaded_img or not q_text.strip():
            st.warning("Please enter the question and upload an answer image.")
        else:
            with st.spinner("Evaluating handwriting against VTU textbook..."):
                img = Image.open(uploaded_img)
                results = retrieve_chunks(q_text, documents, metadatas, bm25, top_k=4)
                context, _ = format_context(results)
                prompt = f"""
                You are a VTU exam evaluator. Transcribe the student's handwritten answer from the image, compare it against the VTU textbook context below, award marks out of {max_marks}, and list missing key points.
                TEXTBOOK CONTEXT: {context}
                QUESTION: {q_text}
                """
                st.session_state.eval_result = call_gemini(client, prompt, images=[img], temperature=0.2)

    if "eval_result" in st.session_state:
        st.markdown("---")
        st.markdown(st.session_state.eval_result)

elif page == "Generate PDF Notes":
    st.header("📄 Generate Revision PDF Notes")
    topic = st.text_input("Enter Module / Topic Name:")
    if st.button("Generate PDF Notes", type="primary"):
        if not topic.strip():
            st.warning("Please enter a topic name.")
        else:
            with st.spinner("Compiling revision notes..."):
                results = retrieve_chunks(topic, documents, metadatas, bm25, top_k=6)
                context, _ = format_context(results)
                prompt = f"""
                Create structured, concise VTU exam revision notes on '{topic}' using ONLY the textbook context below.
                TEXTBOOK CONTEXT: {context}
                """
                notes = call_gemini(client, prompt, temperature=0.25)
                st.session_state.pdf_notes_text = notes
                st.session_state.pdf_notes_bytes = build_pdf(topic, notes)
                st.session_state.pdf_notes_topic = topic

    if "pdf_notes_text" in st.session_state:
        st.download_button(
            "⬇️ Download Revision PDF",
            data=st.session_state.pdf_notes_bytes,
            file_name=f"{st.session_state.pdf_notes_topic.replace(' ', '_')}_Notes.pdf",
            mime="application/pdf"
        )
        st.markdown(st.session_state.pdf_notes_text)

elif page == "Textbook Management":
    st.header("📚 Textbook Management")
    subj = st.text_input("Subject Name (e.g., BCS501 Software Engineering):")
    pdf_file = st.file_uploader("Upload VTU Textbook / Module PDF", type=["pdf"])
    if st.button("Index PDF into Knowledge Base", type="primary"):
        if pdf_file:
            with st.spinner("Indexing PDF..."):
                c_count, p_count = index_uploaded_pdf(pdf_file, subj, collection)
                st.cache_resource.clear()
                st.success(f"Indexed {c_count} chunks across {p_count} pages!")
                st.rerun()
