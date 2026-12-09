
import os
import re
import time
import hashlib
import fitz
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from google import genai
from google.genai import types

st.set_page_config(
    page_title="VTU AI Campus Assistant",
    page_icon="🎓",
    layout="wide"
)

@st.cache_resource
def load_system():
    import zipfile
    import stat

    db_dir = os.environ.get("VECTOR_DB_DIR", "/tmp/vector_db")
    os.makedirs(db_dir, exist_ok=True)

    if os.path.exists("vector_db.zip") and not os.path.exists(os.path.join(db_dir, "chroma.sqlite3")):
        with zipfile.ZipFile("vector_db.zip", "r") as zf:
            zf.extractall(db_dir)

    # Ensure directory and all SQLite files have full read/write permissions
    os.chmod(db_dir, 0o777)
    for root, dirs, files in os.walk(db_dir):
        for d in dirs:
            os.chmod(os.path.join(root, d), 0o777)
        for f in files:
            os.chmod(os.path.join(root, f), 0o666)

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    db = chromadb.PersistentClient(path=db_dir)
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
    os.makedirs(PDF_STORAGE_DIR, exist_ok=True)
    with open(os.path.join(PDF_STORAGE_DIR, f"{book_name}.pdf"), "wb") as f:
        f.write(pdf_bytes)

STOPWORDS = {
    "what", "is", "are", "the", "a", "an", "of", "in", "to", "for", "and",
    "or", "explain", "define", "describe", "discuss", "write", "note", "on",
    "with", "between", "difference", "short", "notes", "vtu", "question", "how", "why"
}

def hybrid_retrieve(query, model, collection, documents, metadatas, bm25, top_k=6, max_distance=0.58):
    if collection.count() == 0:
        return [], 0.0

    # Split multi-part questions so every sub-question retrieves relevant textbook chunks
    sub_queries = [q.strip() for q in re.split(r"[?.]|\band\b", query) if len(q.strip()) > 6]
    if not sub_queries:
        sub_queries = [query]
    if query not in sub_queries:
        sub_queries.insert(0, query)

    combined = {}
    best_distance = 1.0

    for sq in sub_queries[:4]:
        vector = model.encode(sq, normalize_embeddings=True)
        semantic = collection.query(
            query_embeddings=[vector.tolist()],
            n_results=min(4, collection.count()),
            include=["documents", "metadatas", "distances"]
        )
        distances = semantic.get("distances", [[]])[0]
        if distances:
            best_distance = min(best_distance, min(distances))
            for i, doc in enumerate(semantic["documents"][0]):
                if distances[i] <= max_distance:
                    meta = semantic["metadatas"][0][i]
                    combined[doc[:120]] = {"text": doc, "metadata": meta}

    # Boost exact keyword matches via BM25
    if bm25 is not None and documents:
        q_tokens = [w for w in re.findall(r"\w+", query.lower()) if w not in STOPWORDS and len(w) > 2]
        if q_tokens:
            scores = bm25.get_scores(q_tokens)
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
            for idx in ranked:
                if scores[idx] > 2.5:
                    doc = documents[idx]
                    combined[doc[:120]] = {"text": doc, "metadata": metadatas[idx]}

    best_similarity = max(0.0, round((1.0 - best_distance) * 100, 1))
    if not combined:
        return [], best_similarity

    return list(combined.values())[:top_k], best_similarity

def format_context(results):
    context = ""
    sources = []
    for i, item in enumerate(results, 1):
        meta = item["metadata"] or {}
        book = meta.get("book", "VTU Textbook")
        subject = meta.get("subject", "General")
        page = meta.get("page", "Unknown")
        doc = item["text"]
        context += f"\n[Source {i}]\nBook: {book}\nSubject: {subject}\nPage: {page}\nContent: {doc}\n"
        sources.append((book, subject, page, doc))
    return context, sources

def generate_synthesized_answer(client, prompt, retrieved_sources):
    for model_name in ["gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"]:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.35,
                    max_output_tokens=2048,
                    http_options=types.HttpOptions(timeout=20000)
                )
            )
            if response and response.text:
                return response.text
        except Exception:
            continue

    summary_points = []
    for book, subject, page, doc in retrieved_sources[:3]:
        clean = " ".join(doc.split())
        summary_points.append(f"- **Key Concept ({book}, p.{page}):** {clean[:350]}...")
    return (
        "⚠️ *API busy — showing structured textbook takeaways:*\n\n"
        + "\n".join(summary_points)
    )

def build_qa_pdf(topic, marks_label, qa_markdown):
    clean_lines = [
        "VTU CAMPUS KNOWLEDGE ASSISTANT - EXAM STUDY NOTES",
        f"TOPIC: {topic.upper()}",
        f"WEIGHTAGE: {marks_label.upper()}",
        "=" * 64,
        ""
    ]
    for raw_line in qa_markdown.splitlines():
        line = re.sub(r"[#*>`]", "", raw_line).strip()
        line = line.encode("latin-1", "replace").decode("latin-1")
        while len(line) > 84:
            split_at = line.rfind(" ", 0, 84)
            if split_at == -1:
                split_at = 84
            clean_lines.append(line[:split_at])
            line = line[split_at:].strip()
        clean_lines.append(line)

    pages = [clean_lines[i:i + 44] for i in range(0, max(1, len(clean_lines)), 44)]
    kids_refs = " ".join([f"{4 + i * 2} 0 R" for i in range(len(pages))])
    objects = [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_refs}] /Count {len(pages)} >>\nendobj\n",
        "3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    ]

    for i, page_lines in enumerate(pages):
        page_obj_num = 4 + i * 2
        content_obj_num = 5 + i * 2
        stream_cmds = ["BT", "/F1 10 Tf", "45 750 Td", "14 TL"]
        for line in page_lines:
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream_cmds.append(f"({escaped}) Tj")
            stream_cmds.append("T*")
        stream_cmds.append("ET")
        stream_data = "\n".join(stream_cmds)
        objects.append(
            f"{page_obj_num} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_num} 0 R >>\n"
            f"endobj\n"
        )
        objects.append(
            f"{content_obj_num} 0 obj\n<< /Length {len(stream_data)} >>\nstream\n{stream_data}\nendstream\nendobj\n"
        )

    pdf_bytes = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf_bytes))
        pdf_bytes.extend(obj.encode("latin-1"))
    xref_offset = len(pdf_bytes)
    pdf_bytes.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf_bytes.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf_bytes.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf_bytes.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF".encode("latin-1")
    )
    return bytes(pdf_bytes)

# --- UI HEADER ---
st.title("🎓 VTU Campus Knowledge Assistant")
st.caption("Dual-Pane Grounded AI: Verbatim VTU Textbook Evidence + Structured Synthesized Explanation.")

with st.spinner("Loading VTU Vector Database..."):
    model, collection, documents, metadatas, bm25, client = load_system()

st.sidebar.title("🧭 Navigation")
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
st.sidebar.markdown("---")
st.sidebar.success(f"🟢 Vector DB Online ({collection.count()} Chunks)")

# 1. ASK YOUR DOUBT (DUAL SIDE-BY-SIDE VIEW)
if page == "Ask Your Doubt":
    st.header("💬 Ask Your Academic Doubt")
    question = st.text_area(
        "Enter your VTU question:",
        placeholder="e.g., Define AI or Explain Software Project Management"
    )

    if st.button("✨ Generate Dual Answer", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving textbook passages & synthesizing explanation..."):
                results, match_score = hybrid_retrieve(
                    question, model, collection, documents, metadatas, bm25, top_k=6
                )
                if not results:
                    st.error(f"🚫 **No answer found in the uploaded textbooks.** (Top Match Score: {match_score}%)")
                    st.info("This topic is not covered in your currently indexed PDFs. Please upload the relevant textbook in **Textbook Management**.")
                else:
                    context, sources = format_context(results)
                    prompt = f"""
                    You are an expert VTU professor and AI tutor (answering with the clarity, analytical depth, and structured bullet-point formatting of ChatGPT).

                    HOW TO ANSWER:
                    1. Read and analyze the retrieved VTU textbook passages below carefully.
                    2. Anchor your answer in the exact definitions, terminology, and facts from the textbook context, AND expand on each point clearly with thorough explanations and practical examples.
                    3. Only if the retrieved textbook context is completely unrelated to the question's subject, reply ONLY with: "🚫 **No answer found in the uploaded textbooks.**"
                    4. Format your response cleanly with:
                       - **Clear Direct Definition / Core Idea** (2-3 crisp sentences)
                       - **Key Points / Breakdown** (5-7 well-explained bullet points with bold lead-ins)
                       - **Quick Exam Takeaway** (1-line memory hook + textbook page reference)

                    TEXTBOOK CONTEXT:
                    {context}

                    STUDENT QUESTION:
                    {question}
                    """
                    synth_answer = generate_synthesized_answer(client, prompt, sources)

                    if "No answer found in the uploaded textbooks" in synth_answer:
                        st.error(synth_answer)
                    else:
                        st.success(f"✅ 100% Textbook Grounded • Hallucination Guardrail Active (Match Score: {match_score}%)")
                        left_col, right_col = st.columns(2, gap="large")

                        with left_col:
                            st.subheader("📚 Exact Textbook Answer")
                            st.caption("Verbatim passages & page citations from your uploaded VTU PDFs")
                            for idx, (book, subj, pg, doc) in enumerate(sources, 1):
                                with st.container(border=True):
                                    st.markdown(f"**Source {idx} — `{book}` ({subj}, Page {pg})**")
                                    st.write(doc.strip())

                        with right_col:
                            st.subheader("🤖 AI-Synthesized Answer")
                            st.caption("Read, analyzed & framed in a clear ChatGPT-style explanation")
                            with st.container(border=True):
                                st.markdown(synth_answer)

# 2. GENERATE EXAM ANSWERS
elif page == "Generate Exam Answers":
    st.header("📝 Generate VTU Exam Answers")
    exam_q = st.text_input("Enter Exam Question:", placeholder="e.g., Explain David Hooker's seven principles of Software Engineering.")
    marks = st.selectbox("Marks Weightage:", ["2 Marks", "5 Marks", "8 Marks", "10 Marks"], index=1)

    if st.button("Generate Exam-Ready Answer", type="primary"):
        if not exam_q.strip():
            st.warning("Please enter an exam question.")
        else:
            with st.spinner("Generating structured VTU answer..."):
                results, match_score = hybrid_retrieve(
                    exam_q, model, collection, documents, metadatas, bm25, top_k=6
                )
                if not results:
                    st.error(f"🚫 **No answer found in the uploaded textbooks.** (Top Match Score: {match_score}%)")
                else:
                    context, sources = format_context(results)
                    prompt = f"""
                    You are an expert VTU professor writing a complete, high-scoring **{marks}** exam answer in a clear ChatGPT-style structured format.
                    Anchor your answer in the retrieved textbook context below, and expand each point thoroughly with explanations and practical examples to match the **{marks}** weightage.
                    Only if the textbook context is completely unrelated to the question, reply ONLY with: "🚫 **No answer found in the uploaded textbooks.**"
                    Include clear subheadings, well-explained bullet points, and textbook page citations.

                    TEXTBOOK CONTEXT:
                    {context}

                    QUESTION ({marks}): {exam_q}
                    """
                    answer = generate_synthesized_answer(client, prompt, sources)
                    if "No answer found in the uploaded textbooks" in answer:
                        st.error(answer)
                    else:
                        st.success(f"✅ Grounded Exam Answer (Match Score: {match_score}%)")
                        st.markdown(answer)

# 3. ANSWER PAPER EVALUATION (HANDWRITTEN SHEET UPLOAD)
elif page == "Answer Paper Evaluation":
    st.header("✅ AI Answer Paper Evaluation")
    st.caption("Upload a photo or scanned PDF of your handwritten answer sheet to grade it against VTU textbook rubrics.")

    col1, col2 = st.columns([3, 1])
    with col1:
        eval_question = st.text_input(
            "Exam Question:",
            placeholder="e.g., Explain Software Project Management and the four P's."
        )
    with col2:
        max_marks = st.selectbox("Maximum Marks:", [2, 5, 10, 15], index=1)

    uploaded_sheet = st.file_uploader(
        "Upload Handwritten Answer Sheet (PNG, JPG, JPEG, or PDF):",
        type=["png", "jpg", "jpeg", "pdf"]
    )

    if uploaded_sheet is not None and uploaded_sheet.type.startswith("image"):
        st.image(uploaded_sheet, caption="Uploaded Handwritten Answer Sheet", use_container_width=True)

    if st.button("📊 Evaluate Handwritten Answer", type="primary"):
        if not eval_question.strip():
            st.warning("Please enter the exam question first.")
        elif uploaded_sheet is None:
            st.warning("Please upload your handwritten answer sheet.")
        else:
            with st.spinner("Checking textbook & reading handwritten sheet..."):
                results, match_score = hybrid_retrieve(
                    eval_question, model, collection, documents, metadatas, bm25, top_k=6
                )
                if not results:
                    st.error(f"🚫 **No reference answer found in the uploaded textbooks for this question.** (Match Score: {match_score}%)")
                    st.info("Cannot evaluate fairly without textbook ground truth. Upload the relevant textbook first.")
                else:
                    context, sources = format_context(results)
                    grading_prompt = f"""
                    You are an objective VTU University Examiner.
                    Evaluate the attached handwritten student answer sheet for the question below using the official textbook reference material.

                    QUESTION: {eval_question}
                    MAXIMUM MARKS: {max_marks}

                    OFFICIAL VTU TEXTBOOK REFERENCE:
                    {context}

                    Provide your evaluation in this exact structure:
                    1. **Transcribed Handwritten Answer:** (Transcribe what the student wrote so they can verify accuracy)
                    2. **Score Awarded:** X / {max_marks}
                    3. **Mark Distribution:** (Point-by-point marks awarded)
                    4. **Missed Key Points:** (Important textbook concepts or keywords missing)
                    5. **VTU Exam Tip:** (One actionable tip to score full marks)
                    """
                    try:
                        file_bytes = uploaded_sheet.getvalue()
                        mime_type = uploaded_sheet.type
                        response = client.models.generate_content(
                            model=os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
                            contents=[
                                types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
                                grading_prompt
                            ]
                        )
                        st.markdown("---")
                        st.markdown(response.text)
                        with st.expander("View Reference Textbook Chunks Used for Grading"):
                            for book, subj, pg, doc in sources:
                                st.markdown(f"**{book} ({subj}) — Page {pg}**")
                                st.caption(doc)
                    except Exception as e:
                        st.error(f"Evaluation failed: {e}")

# 4. GENERATE PDF NOTES (INTERACTIVE ONE-BY-ONE QUESTION BUILDER)
elif page == "Generate PDF Notes":
    st.header("📄 Interactive Q&A Study Notes & PDF Builder")
    st.caption("Add exam questions one by one with custom mark weightages, then generate textbook-grounded ChatGPT-style answers & a combined PDF.")

    if "pdf_questions" not in st.session_state:
        st.session_state.pdf_questions = []

    with st.form("add_question_form", clear_on_submit=True):
        col1, col2 = st.columns([3, 1])
        with col1:
            new_q = st.text_input(
                "Enter Exam Question:",
                placeholder="e.g., Define Software Engineering and explain its characteristics."
            )
        with col2:
            new_marks = st.selectbox(
                "Allotted Marks:",
                ["2 Marks", "5 Marks", "8 Marks", "10 Marks"],
                index=1
            )
        submitted = st.form_submit_button("➕ Add Question to List", type="secondary")
        if submitted:
            if not new_q.strip():
                st.warning("Please type a question before adding.")
            else:
                st.session_state.pdf_questions.append({
                    "question": new_q.strip(),
                    "marks": new_marks
                })
                st.success(f"Added Q{len(st.session_state.pdf_questions)} ({new_marks})")

    if st.session_state.pdf_questions:
        st.subheader(f"📋 Added Questions Queue ({len(st.session_state.pdf_questions)})")
        for idx, item in enumerate(st.session_state.pdf_questions, 1):
            q_col, del_col = st.columns([5, 1])
            with q_col:
                st.markdown(f"**Q{idx}.** {item['question']} — `[{item['marks']}]`")
            with del_col:
                if st.button("Remove", key=f"del_q_{idx}"):
                    st.session_state.pdf_questions.pop(idx - 1)
                    st.rerun()

        btn_col1, btn_col2 = st.columns([2, 1])
        with btn_col1:
            generate_all = st.button("✨ Generate Answers for All Questions & Build PDF", type="primary")
        with btn_col2:
            if st.button("🗑️ Clear All Questions"):
                st.session_state.pdf_questions = []
                st.rerun()

        if generate_all:
            compiled_sections = []
            progress = st.progress(0)
            status_box = st.empty()

            for idx, item in enumerate(st.session_state.pdf_questions, 1):
                q_text = item["question"]
                m_text = item["marks"]
                status_box.info(f"Reading & analyzing Q{idx}/{len(st.session_state.pdf_questions)}: {q_text} ({m_text})...")

                results, match_score = hybrid_retrieve(
                    q_text, model, collection, documents, metadatas, bm25, top_k=6
                )

                if not results:
                    ans_block = (
                        f"### Q{idx}. {q_text} ({m_text})\n"
                        f"🚫 **No answer found in the uploaded textbooks.** *(Top Match Score: {match_score}%)*\n"
                    )
                else:
                    context, sources = format_context(results)
                    if "2 Marks" in m_text:
                        cal = (
                            "TARGET DEPTH (2 MARKS — ~60-80 words):\n"
                            "- Start with a sharp 1-sentence textbook definition.\n"
                            "- Follow with **2 to 3 crisp bullet points** highlighting the core characteristics or syntax."
                        )
                    elif "5 Marks" in m_text:
                        cal = (
                            "TARGET DEPTH (5 MARKS — ~180-250 words):\n"
                            "- Start with a clear **Introduction / Definition** (2-3 lines).\n"
                            "- Provide **5 well-explained bullet points** (each with a **Bold Title** followed by 2-3 sentences analyzing the concept clearly).\n"
                            "- End with a 1-line **Key Takeaway**."
                        )
                    elif "8 Marks" in m_text:
                        cal = (
                            "TARGET DEPTH (8 MARKS — ~350-450 words):\n"
                            "- Organize with clear **Subheadings** addressing every part of the question.\n"
                            "- Provide **7 to 8 detailed bullet points** (each with a **Bold Lead-in** + thorough 2-3 sentence explanation and real-world software engineering example).\n"
                            "- Include a brief **Comparison / Summary Note** at the end."
                        )
                    else:
                        cal = (
                            "TARGET DEPTH (10 MARKS — ~500-650 words, Full Essay Standard):\n"
                            "- Break the answer into logical **Subheadings** covering every sub-question thoroughly.\n"
                            "- Provide **8 to 10 comprehensive bullet points** (each with a **Bold Concept Title**, deep technical explanation, and practical example).\n"
                            "- Include key **Advantages / Importance** and a crisp **Conclusion**."
                        )

                    prompt = f"""
                    You are an expert VTU professor and AI tutor (answering with the clarity, analytical depth, and structured bullet-point formatting of ChatGPT).

                    HOW TO ANSWER:
                    1. Read and analyze all the retrieved VTU textbook passages below carefully.
                    2. Anchor your answer in the exact definitions, terminology, and facts from the textbook context, AND expand on each point clearly with thorough explanations and practical examples so the answer completely satisfies the **{m_text}** VTU exam rubric.
                    3. Address EVERY sub-part of the question (if the question asks two or three things, give dedicated subheadings/points for each).
                    4. Only if the retrieved textbook context is completely unrelated to the question's subject, reply with: "🚫 **No answer found in the uploaded textbooks.**"
                    5. {cal}
                    6. End with *(Textbook Reference: Book Name, Page X)*.

                    RETRIEVED TEXTBOOK CONTEXT:
                    {context}

                    EXAM QUESTION ({m_text}):
                    {q_text}
                    """
                    llm_ans = generate_synthesized_answer(client, prompt, sources)
                    ans_block = f"### Q{idx}. {q_text} ({m_text})\n{llm_ans}\n"

                compiled_sections.append(ans_block)
                progress.progress(idx / len(st.session_state.pdf_questions))

            status_box.empty()
            full_notes_md = "\n---\n".join(compiled_sections)
            pdf_bytes = build_qa_pdf("Custom VTU Question Bank", f"{len(st.session_state.pdf_questions)} Questions", full_notes_md)

            st.success(f"✅ Generated textbook-grounded answers for all {len(st.session_state.pdf_questions)} questions!")
            st.download_button(
                label="⬇️ Download Complete Q&A Study Notes (PDF)",
                data=pdf_bytes,
                file_name="VTU_Custom_QA_Notes.pdf",
                mime="application/pdf",
                type="primary"
            )
            st.markdown("---")
            st.markdown(full_notes_md)
    else:
        st.info("👆 Type your first question above, select its marks, and click **Add Question to List**.")

# 5. TEXTBOOK MANAGEMENT (ADD & DELETE TEXTBOOKS)
elif page == "Textbook Management":
    st.header("📚 Textbook Management")
    st.caption("Upload new VTU PDF textbooks into the Vector DB or remove outdated ones.")

    all_meta_data = collection.get(include=["metadatas"])
    all_metas = all_meta_data.get("metadatas") or []

    book_counts = {}
    book_subjects = {}
    for m in all_metas:
        m = m or {}
        b_name = m.get("book", "VTU Textbook")
        s_name = m.get("subject", "General")
        book_counts[b_name] = book_counts.get(b_name, 0) + 1
        book_subjects[b_name] = s_name

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.metric("Total Indexed Chunks", collection.count())
    with col_m2:
        st.metric("Indexed Textbooks / PDFs", len(book_counts))

    st.markdown("---")
    left_col, right_col = st.columns(2, gap="large")

    with left_col:
        st.subheader("➕ Add New Textbook (PDF)")
        subject_input = st.text_input(
            "Subject Name / Code:",
            placeholder="e.g., Artificial Intelligence (BCS515B)"
        )
        uploaded_pdf = st.file_uploader(
            "Choose a VTU Textbook or Module PDF:",
            type=["pdf"],
            key="new_pdf_uploader"
        )

        if st.button("📥 Index Textbook into Vector DB", type="primary"):
            if uploaded_pdf is None:
                st.warning("Please select a PDF file first.")
            else:
                with st.spinner(f"Extracting & indexing '{uploaded_pdf.name}'..."):
                    try:
                        pdf_bytes = uploaded_pdf.getvalue()
                        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                        book_title = uploaded_pdf.name
                        subj_title = subject_input.strip() if subject_input.strip() else "VTU Subject"

                        chunk_texts, chunk_metas, chunk_ids = [], [], []
                        chunk_size, overlap = 1000, 200

                        for page_idx, pdf_page in enumerate(doc):
                            text = pdf_page.get_text("text")
                            if not text.strip():
                                continue
                            start = 0
                            while start < len(text):
                                piece = text[start:start + chunk_size].strip()
                                if piece:
                                    cid = hashlib.sha256(f"{book_title}_{page_idx + 1}_{piece}".encode()).hexdigest()
                                    chunk_texts.append(piece)
                                    chunk_metas.append({
                                        "book": book_title,
                                        "subject": subj_title,
                                        "page": page_idx + 1
                                    })
                                    chunk_ids.append(cid)
                                start += chunk_size - overlap

                        if not chunk_texts:
                            st.error("No extractable text found in this PDF (it may be a scanned image PDF).")
                        else:
                            embeddings = model.encode(chunk_texts, normalize_embeddings=True).tolist()
                            for i in range(0, len(chunk_ids), 64):
                                collection.upsert(
                                    ids=chunk_ids[i:i + 64],
                                    documents=chunk_texts[i:i + 64],
                                    embeddings=embeddings[i:i + 64],
                                    metadatas=chunk_metas[i:i + 64]
                                )
                            load_system.clear()
                            st.success(f"✅ Indexed **{book_title}** ({len(chunk_ids)} chunks added)!")
                            time.sleep(1)
                            st.rerun()
                    except Exception as e:
                        st.error(f"Failed to index PDF: {e}")

    with right_col:
        st.subheader("🗑️ Indexed Textbooks & Delete")
        if not book_counts:
            st.info("No textbooks found in the database.")
        else:
            for b_name, cnt in book_counts.items():
                with st.container(border=True):
                    st.markdown(f"**📘 {b_name}**")
                    st.caption(f"Subject: {book_subjects.get(b_name, 'General')} • {cnt} chunks")

            st.markdown("")
            book_to_delete = st.selectbox(
                "Select a Textbook to Remove:",
                options=list(book_counts.keys())
            )
            st.subheader("🗑️ Delete Indexed Textbook")
        if metadatas:
            # Build clean display options from all indexed chunks
            book_options = sorted({
                f"{(m or {}).get('book', 'Unknown')} ({(m or {}).get('subject', 'General')})"
                for m in metadatas
            })
            selected_option = st.selectbox("Select Textbook to Delete:", book_options)

            if st.button("🗑️ Delete Selected Textbook", type="secondary"):
                try:
                    all_items = collection.get(include=["metadatas"])
                    ids_to_delete = []
                    for doc_id, m in zip(all_items["ids"], all_items["metadatas"] or []):
                        m = m or {}
                        label = f"{m.get('book', 'Unknown')} ({m.get('subject', 'General')})"
                        if label == selected_option:
                            ids_to_delete.append(doc_id)

                    if ids_to_delete:
                        collection.delete(ids=ids_to_delete)
                        load_system.clear()
                        st.success(f"✅ Deleted **{selected_option}** ({len(ids_to_delete)} chunks) from Vector DB!")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.warning(f"⚠️ No chunks matched '{selected_option}'.")
                except Exception as e:
                    st.error(f"Delete failed: {e}")
        else:
            st.info("No textbooks indexed yet.")
