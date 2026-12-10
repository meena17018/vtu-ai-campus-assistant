import os
import re
import time
import hashlib
import hmac
import sqlite3
import fitz
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from google import genai
from google.genai import types

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="VTU AI Campus Assistant",
    page_icon="🎓",
    layout="wide"
)

# ============================================================
# CUSTOM WEBSITE THEME
# ============================================================

st.markdown("""
<style>

.stApp {
    background: #171615;
    color: #f3f1ef;
}

[data-testid="stSidebar"] {
    background: #211f1e;
    border-right: 1px solid #393635;
}

h1, h2, h3 {
    color: #f5f2ef !important;
}

p, label, .stCaption {
    color: #d2ceca;
}

.stTextInput input,
.stTextArea textarea,
[data-baseweb="select"] > div {
    background: #2b2927 !important;
    color: #f5f2ef !important;
    border: 1px solid #514d49 !important;
    border-radius: 9px !important;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(100deg, #d64b65, #c93450) !important;
    color: white !important;
    border: 0 !important;
    border-radius: 9px !important;
    padding: 0.55rem 1.15rem !important;
    font-weight: 600 !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    filter: brightness(1.12);
}

div[data-testid="stFileUploader"] section {
    background: #242220;
    border: 1px dashed #c94b63;
    border-radius: 12px;
}

div[data-testid="stFileUploader"] small {
    color: #d4cfca !important;
}

.vtu-login-card {
    max-width: 560px;
    margin: 5vh auto 0;
    padding: 2.2rem 2.4rem;
    background: #211f1e;
    border: 1px solid #45403d;
    border-radius: 18px;
    box-shadow: 0 15px 50px rgba(0,0,0,.28);
}

.vtu-brand {
    text-align: center;
    font-size: 2rem;
    font-weight: 800;
    margin-bottom: .3rem;
}

.vtu-sub {
    text-align: center;
    color: #aaa39d;
    margin-bottom: 1.7rem;
}

.vtu-upload-card {
    background: #242220;
    border: 1px solid #514943;
    border-radius: 13px;
    padding: 1rem 1.2rem;
    margin: .5rem 0 1rem;
}

div[data-testid="stMetric"] {
    background: #242220;
    padding: 12px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# INDIVIDUAL STUDENT LOGIN SYSTEM
# ============================================================

AUTH_DB = os.environ.get("AUTH_DB_PATH", "vtu_users.db")


def auth_db():

    with sqlite3.connect(AUTH_DB) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS evaluation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT NOT NULL,
                question TEXT,
                score TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


def hash_password(password, salt=None):

    salt = salt or os.urandom(16).hex()

    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        bytes.fromhex(salt),
        310000
    ).hex()

    return digest, salt


def create_user(name, email, password):

    password_hash, salt = hash_password(password)

    try:

        with sqlite3.connect(AUTH_DB) as conn:

            conn.execute(
                """
                INSERT INTO users(name,email,password_hash,salt)
                VALUES(?,?,?,?)
                """,
                (
                    name.strip(),
                    email.strip().lower(),
                    password_hash,
                    salt
                )
            )

        return True, "Account created. You can now log in."

    except sqlite3.IntegrityError:

        return False, "An account with this email already exists."


def verify_user(email, password):

    with sqlite3.connect(AUTH_DB) as conn:

        row = conn.execute(
            """
            SELECT name,email,password_hash,salt
            FROM users
            WHERE email=? COLLATE NOCASE
            """,
            (email.strip(),)
        ).fetchone()

    if not row:
        return None

    expected, _ = hash_password(password, row[3])

    if hmac.compare_digest(expected, row[2]):

        return {
            "name": row[0],
            "email": row[1]
        }

    return None


def save_evaluation(email, question, score):

    with sqlite3.connect(AUTH_DB) as conn:

        conn.execute(
            """
            INSERT INTO evaluation_history(user_email,question,score)
            VALUES(?,?,?)
            """,
            (email, question, score)
        )


def get_history(email):

    with sqlite3.connect(AUTH_DB) as conn:

        return conn.execute(
            """
            SELECT question,score,created_at
            FROM evaluation_history
            WHERE user_email=?
            ORDER BY id DESC
            LIMIT 20
            """,
            (email,)
        ).fetchall()


auth_db()

if "authenticated_user" not in st.session_state:
    st.session_state.authenticated_user = None

if "auth_view" not in st.session_state:
    st.session_state.auth_view = "login"


# ============================================================
# LOGIN AND SIGNUP PAGE
# ============================================================

def render_auth():

    st.markdown(
        '<div class="vtu-login-card">',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="vtu-brand">🎓 VTU Campus Knowledge Assistant</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="vtu-sub">Your personal AI-powered VTU study companion</div>',
        unsafe_allow_html=True
    )

    if st.session_state.auth_view == "signup":

        st.subheader("Create your student account")

        with st.form("signup_form"):

            name = st.text_input(
                "Full name",
                placeholder="Enter your name"
            )

            email = st.text_input(
                "Email address",
                placeholder="student@example.com"
            )

            password = st.text_input(
                "Create password",
                type="password"
            )

            confirm = st.text_input(
                "Confirm password",
                type="password"
            )

            submitted = st.form_submit_button(
                "Create Account",
                use_container_width=True
            )

        if submitted:

            if not name.strip() or not email.strip() or not password:

                st.error("Please complete all fields.")

            elif not re.match(
                r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
                email.strip()
            ):

                st.error("Enter a valid email address.")

            elif len(password) < 8:

                st.error("Use a password with at least 8 characters.")

            elif password != confirm:

                st.error("Passwords do not match.")

            else:

                ok, msg = create_user(name, email, password)

                if ok:
                    st.success(msg)
                    st.session_state.auth_view = "login"
                    st.rerun()

                else:
                    st.error(msg)

        if st.button(
            "Already have an account? Log in",
            use_container_width=True
        ):

            st.session_state.auth_view = "login"
            st.rerun()

    else:

        st.subheader("Welcome back, Student!")

        with st.form("login_form"):

            email = st.text_input(
                "Email address",
                placeholder="Enter your registered email"
            )

            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password"
            )

            submitted = st.form_submit_button(
                "Login",
                use_container_width=True
            )

        if submitted:

            user = verify_user(email, password)

            if user:

                st.session_state.authenticated_user = user
                st.rerun()

            else:

                st.error("Incorrect email or password.")

        if st.button(
            "New student? Create an account",
            use_container_width=True
        ):

            st.session_state.auth_view = "signup"
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    st.caption("Your account is individual. Keep your password private.")


if not st.session_state.authenticated_user:

    render_auth()
    st.stop()


user = st.session_state.authenticated_user


# ============================================================
# RAG SYSTEM
# ============================================================

@st.cache_resource
def load_system():

    import zipfile

    if (
        os.path.exists("vector_db.zip")
        and not os.path.exists("./vector_db/chroma.sqlite3")
    ):

        with zipfile.ZipFile("vector_db.zip", "r") as zf:
            zf.extractall("./vector_db")

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    db = chromadb.PersistentClient(
        path=os.environ.get("VECTOR_DB_DIR", "./vector_db")
    )

    collection = db.get_or_create_collection(
        name="vtu_textbook_chunks",
        metadata={"hnsw:space": "cosine"}
    )

    data = collection.get(
        include=["documents", "metadatas"]
    )

    documents = data["documents"] or []
    metadatas = data["metadatas"] or []

    tokenized = [
        re.findall(r"\w+", d.lower())
        for d in documents
    ] if documents else []

    bm25 = BM25Okapi(tokenized) if tokenized else None

    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:

        try:
            api_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            api_key = ""

    if not api_key:

        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to Streamlit Secrets."
        )

    client = genai.Client(api_key=api_key)

    return model, collection, documents, metadatas, bm25, client


STOPWORDS = {
    "what", "is", "are", "the", "a", "an", "of", "in",
    "to", "for", "and", "or", "explain", "define",
    "describe", "discuss", "write", "note", "on",
    "with", "between", "difference", "short", "notes",
    "vtu", "question", "how", "why"
}


# ============================================================
# HYBRID SEARCH
# ============================================================

def hybrid_retrieve(
    query,
    model,
    collection,
    documents,
    metadatas,
    bm25,
    top_k=6,
    max_distance=0.58
):

    if collection.count() == 0:
        return [], 0.0

    sub_queries = [
        q.strip()
        for q in re.split(r"[?.]|\band\b", query)
        if len(q.strip()) > 6
    ]

    if not sub_queries:
        sub_queries = [query]

    if query not in sub_queries:
        sub_queries.insert(0, query)

    combined = {}
    best_distance = 1.0

    for sq in sub_queries[:4]:

        vector = model.encode(
            sq,
            normalize_embeddings=True
        )

        semantic = collection.query(
            query_embeddings=[vector.tolist()],
            n_results=min(4, collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        distances = semantic.get("distances", [[]])[0]

        if distances:

            best_distance = min(
                best_distance,
                min(distances)
            )

            for i, doc in enumerate(
                semantic["documents"][0]
            ):

                if distances[i] <= max_distance:

                    combined[doc[:120]] = {
                        "text": doc,
                        "metadata": semantic["metadatas"][0][i]
                    }

    if bm25 is not None and documents:

        tokens = [
            w for w in re.findall(r"\w+", query.lower())
            if w not in STOPWORDS and len(w) > 2
        ]

        if tokens:

            scores = bm25.get_scores(tokens)

            for idx in sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True
            )[:3]:

                if scores[idx] > 2.5:

                    doc = documents[idx]

                    combined[doc[:120]] = {
                        "text": doc,
                        "metadata": metadatas[idx]
                    }

    score = max(
        0.0,
        round((1.0 - best_distance) * 100, 1)
    )

    return list(combined.values())[:top_k], score


# ============================================================
# FORMAT TEXTBOOK CONTEXT
# ============================================================

def format_context(results):

    context = ""
    sources = []

    for i, item in enumerate(results, 1):

        meta = item["metadata"] or {}

        book = meta.get("book", "VTU Textbook")
        subject = meta.get("subject", "General")
        page = meta.get("page", "Unknown")

        doc = item["text"]

        context += f"""
[Source {i}]
Book: {book}
Subject: {subject}
Page: {page}
Content: {doc}
"""

        sources.append(
            (book, subject, page, doc)
        )

    return context, sources


# ============================================================
# GEMINI ANSWER GENERATION
# ============================================================

def generate_synthesized_answer(
    client,
    prompt,
    retrieved_sources
):

    for model_name in [
        os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
        "gemini-3-flash-preview"
    ]:

        try:

            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.35,
                    max_output_tokens=2048,
                    http_options=types.HttpOptions(
                        timeout=30000
                    )
                )
            )

            if response and response.text:
                return response.text

        except Exception:
            continue

    points = []

    for book, subject, page, doc in retrieved_sources[:3]:

        points.append(
            f"- **{book}, p.{page}:** "
            f"{' '.join(doc.split())[:350]}..."
        )

    return (
        "⚠️ AI service is busy. "
        "Here are the retrieved textbook passages:\n\n"
        + "\n".join(points)
    )


# ============================================================
# PDF GENERATION
# ============================================================

def build_qa_pdf(topic, marks_label, qa_markdown):

    lines = [
        "VTU CAMPUS KNOWLEDGE ASSISTANT - EXAM STUDY NOTES",
        f"TOPIC: {topic.upper()}",
        f"WEIGHTAGE: {marks_label.upper()}",
        "=" * 64,
        ""
    ]

    for raw in qa_markdown.splitlines():

        line = re.sub(
            r"[#*>`]",
            "",
            raw
        ).strip().encode(
            "latin-1",
            "replace"
        ).decode("latin-1")

        while len(line) > 84:

            cut = line.rfind(" ", 0, 84)

            if cut < 1:
                cut = 84

            lines.append(line[:cut])
            line = line[cut:].strip()

        lines.append(line)

    pages = [
        lines[i:i + 44]
        for i in range(0, max(1, len(lines)), 44)
    ]

    kids = " ".join(
        f"{4 + i * 2} 0 R"
        for i in range(len(pages))
    )

    objects = [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>\nendobj\n",
        "3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    ]

    for i, page_lines in enumerate(pages):

        page_no = 4 + i * 2
        content_no = 5 + i * 2

        cmds = [
            "BT",
            "/F1 10 Tf",
            "45 750 Td",
            "14 TL"
        ]

        for line in page_lines:

            escaped = (
                line.replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
            )

            cmds.extend([
                f"({escaped}) Tj",
                "T*"
            ])

        cmds.append("ET")

        stream = "\n".join(cmds)

        objects.append(
            f"{page_no} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {content_no} 0 R >>\n"
            f"endobj\n"
        )

        objects.append(
            f"{content_no} 0 obj\n"
            f"<< /Length {len(stream)} >>\n"
            f"stream\n{stream}\nendstream\n"
            f"endobj\n"
        )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]

    for obj in objects:

        offsets.append(len(pdf))
        pdf.extend(obj.encode("latin-1"))

    xref = len(pdf)

    pdf.extend(
        f"xref\n0 {len(objects) + 1}\n".encode("latin-1")
    )

    pdf.extend(b"0000000000 65535 f \n")

    for off in offsets[1:]:

        pdf.extend(
            f"{off:010d} 00000 n \n".encode("latin-1")
        )

    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF".encode("latin-1")
    )

    return bytes(pdf)


# ============================================================
# DISPLAY TEXTBOOK SOURCES
# ============================================================

def show_sources(sources):

    with st.expander("View reference textbook passages"):

        for book, subj, page, doc in sources:

            st.markdown(
                f"**{book} ({subj}) — Page {page}**"
            )

            st.caption(doc)


# ============================================================
# FILE UPLOAD HELPER FOR GEMINI
# ============================================================

def upload_to_gemini(uploaded):

    return types.Part.from_bytes(
        data=uploaded.getvalue(),
        mime_type=uploaded.type
    )


# ============================================================
# LOAD APPLICATION
# ============================================================

try:

    with st.spinner(
        "Loading VTU textbook knowledge base..."
    ):

        (
            model,
            collection,
            documents,
            metadatas,
            bm25,
            client
        ) = load_system()

except Exception as exc:

    st.error(f"Could not load the AI system: {exc}")

    st.info(
        "Check your GEMINI_API_KEY, installed packages "
        "and vector database."
    )

    st.stop()


# ============================================================
# MAIN WEBSITE HEADER
# ============================================================

st.title("🎓 VTU Campus Knowledge Assistant")

st.caption(
    "Dual-Pane Grounded AI: Verbatim VTU Textbook Evidence "
    "+ Structured Synthesized Explanation."
)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🧭 Navigation")

st.sidebar.markdown(
    f"**Signed in as:** {user['name']}"
)

st.sidebar.caption(user["email"])


if st.sidebar.button(
    "Log out",
    use_container_width=True
):

    st.session_state.authenticated_user = None
    st.session_state.auth_view = "login"

    st.rerun()


st.sidebar.markdown("---")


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

st.sidebar.success(
    f"🟢 Vector DB Online ({collection.count()} Chunks)"
)


# ============================================================
# FEATURE 1: ASK YOUR DOUBT
# ============================================================

if page == "Ask Your Doubt":

    st.header("💬 Ask Your Academic Doubt")

    question = st.text_area(
        "Enter your VTU question:",
        placeholder="e.g., Define AI or Explain Software Project Management"
    )

    if st.button(
        "✨ Generate Dual Answer",
        type="primary"
    ):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner(
                "Retrieving textbook passages and generating explanation..."
            ):

                results, match_score = hybrid_retrieve(
                    question,
                    model,
                    collection,
                    documents,
                    metadatas,
                    bm25
                )

                if not results:

                    st.error(
                        "🚫 No answer found in the uploaded textbooks. "
                        f"(Top match: {match_score}%)"
                    )

                    st.info(
                        "Upload the relevant textbook in Textbook Management."
                    )

                else:

                    context, sources = format_context(results)

                    prompt = f"""
You are a VTU professor.

Answer using the textbook context only.

Give:
1. A direct definition.
2. 5-7 clearly explained key points.
3. A quick exam takeaway.

Do not invent textbook facts.

If context is unrelated, say no answer was found.

TEXTBOOK CONTEXT:
{context}

STUDENT QUESTION:
{question}
"""

                    answer = generate_synthesized_answer(
                        client,
                        prompt,
                        sources
                    )

                    st.success(
                        "✅ Textbook-grounded answer "
                        f"(retrieval match: {match_score}%)"
                    )

                    left, right = st.columns(
                        2,
                        gap="large"
                    )

                    with left:

                        st.subheader(
                            "📚 Exact Textbook Evidence"
                        )

                        for idx, (book, subj, pg, doc) in enumerate(
                            sources,
                            1
                        ):

                            with st.container(border=True):

                                st.markdown(
                                    f"**Source {idx} — "
                                    f"{book} ({subj}, Page {pg})**"
                                )

                                st.write(doc.strip())

                    with right:

                        st.subheader(
                            "🤖 AI-Synthesized Answer"
                        )

                        with st.container(border=True):

                            st.markdown(answer)


# ============================================================
# FEATURE 2: GENERATE EXAM ANSWERS
# ============================================================

elif page == "Generate Exam Answers":

    st.header("📝 Generate VTU Exam Answers")

    exam_q = st.text_input(
        "Enter Exam Question:",
        placeholder="e.g., Explain David Hooker's seven principles of Software Engineering."
    )

    marks = st.selectbox(
        "Marks Weightage:",
        [
            "2 Marks",
            "5 Marks",
            "8 Marks",
            "10 Marks"
        ],
        index=1
    )

    if st.button(
        "✨ Generate Exam-Ready Answer",
        type="primary"
    ):

        if not exam_q.strip():

            st.warning("Please enter an exam question.")

        else:

            with st.spinner(
                "Generating structured VTU answer..."
            ):

                results, score = hybrid_retrieve(
                    exam_q,
                    model,
                    collection,
                    documents,
                    metadatas,
                    bm25
                )

                if not results:

                    st.error(
                        "No matching reference found in the textbooks "
                        f"({score}%)."
                    )

                else:

                    context, sources = format_context(results)

                    prompt = f"""
You are an expert VTU professor.

Write a complete {marks} exam answer.

Use the textbook context below.

Include:
- Subheadings
- Explained points
- Textbook page citations

If context is unrelated, clearly state that no answer was found.

TEXTBOOK CONTEXT:
{context}

QUESTION ({marks}):
{exam_q}
"""

                    st.success(
                        f"✅ Grounded exam answer (match: {score}%)"
                    )

                    st.markdown(
                        generate_synthesized_answer(
                            client,
                            prompt,
                            sources
                        )
                    )

                    show_sources(sources)


# ============================================================
# FEATURE 3: ANSWER PAPER EVALUATION
# ============================================================

elif page == "Answer Paper Evaluation":

    st.header("✅ AI Answer Paper Evaluation")

    st.caption(
        "Upload your question paper and handwritten answer sheet. "
        "The AI will identify the questions and assess your answers "
        "using the indexed VTU textbooks."
    )

    # QUESTION PAPER UPLOAD BLOCK

    st.markdown("""
    <div class="vtu-upload-card">

        <h3>📄 Step 1 — Upload Your Question Paper</h3>

        <p>
        Ask us to upload the question paper.
        Upload the question paper as a PDF or image
        so the AI can identify the questions.
        </p>

    </div>
    """, unsafe_allow_html=True)


    uploaded_question_paper = st.file_uploader(
        "Ask us to upload the question paper",
        type=["pdf", "png", "jpg", "jpeg"],
        key="question_paper_uploader",
        help="Accepted formats: PDF, PNG, JPG and JPEG."
    )


    if uploaded_question_paper:

        st.success(
            f"Question paper selected: "
            f"{uploaded_question_paper.name}"
        )

        if uploaded_question_paper.type.startswith("image"):

            st.image(
                uploaded_question_paper,
                caption="Uploaded question paper",
                use_container_width=True
            )


    # ANSWER SHEET UPLOAD BLOCK

    st.markdown("""
    <div class="vtu-upload-card">

        <h3>📝 Step 2 — Upload Your Handwritten Answer Sheet</h3>

        <p>
        Upload clear photos or a scanned PDF of your answers.
        </p>

    </div>
    """, unsafe_allow_html=True)


    uploaded_sheet = st.file_uploader(
        "Upload Handwritten Answer Sheet (PDF, PNG, JPG or JPEG)",
        type=["pdf", "png", "jpg", "jpeg"],
        key="answer_sheet_uploader"
    )


    if uploaded_sheet and uploaded_sheet.type.startswith("image"):

        st.image(
            uploaded_sheet,
            caption="Uploaded handwritten answer sheet",
            use_container_width=True
        )


    max_marks = st.selectbox(
        "Maximum Marks (per question, if applicable):",
        [2, 5, 8, 10, 15],
        index=1
    )


    extra_instructions = st.text_area(
        "Optional instructions",
        placeholder="e.g., Evaluate only Questions 1(a), 1(b) and 2(a)."
    )


    # EVALUATION BUTTON

    if st.button(
        "📊 Evaluate My Answer Paper",
        type="primary"
    ):

        if uploaded_question_paper is None:

            st.warning(
                "Please upload your question paper first."
            )

        elif uploaded_sheet is None:

            st.warning(
                "Please upload your handwritten answer sheet."
            )

        else:

            try:

                with st.spinner(
                    "Reading both documents, retrieving textbook "
                    "references and evaluating..."
                ):

                    # READ QUESTION PAPER

                    extraction_prompt = """
Read this uploaded question paper carefully.

Transcribe every visible question and sub-question.

Preserve question numbering and marks where visible.

If a part is unreadable, mark it [unclear].

Return only the structured transcription.
"""

                    q_response = client.models.generate_content(

                        model=os.environ.get(
                            "GEMINI_MODEL",
                            "gemini-3.8-flash"
                        ),

                        contents=[
                            upload_to_gemini(
                                uploaded_question_paper
                            ),
                            extraction_prompt
                        ]
                    )


                    extracted_questions = q_response.text or ""


                    if not extracted_questions.strip():

                        raise RuntimeError(
                            "Could not read the uploaded question paper. "
                            "Try a clearer scan."
                        )


                    st.subheader(
                        "📄 Questions identified from your paper"
                    )

                    st.markdown(extracted_questions)


                    # RETRIEVE TEXTBOOK REFERENCES

                    search_text = extracted_questions[:5000]

                    results, match_score = hybrid_retrieve(

                        search_text,
                        model,
                        collection,
                        documents,
                        metadatas,
                        bm25,
                        top_k=8
                    )


                    if not results:

                        st.warning(
                            "No sufficiently relevant textbook passages "
                            "were retrieved. Evaluation may be less reliable."
                        )

                        context, sources = "", []

                    else:

                        context, sources = format_context(results)


                    # EVALUATION PROMPT

                    grading_prompt = f"""
You are an objective VTU university examiner.

Evaluate the student's uploaded handwritten answer sheet
against the uploaded question paper.

First match each answer to the correct question number.

Do not assume a question was attempted if it is not visible.

QUESTION PAPER TRANSCRIPTION:

{extracted_questions}


MAXIMUM MARKS:

Use paper marks if clearly printed.
Otherwise use this guidance: {max_marks}


ADDITIONAL STUDENT INSTRUCTIONS:

{extra_instructions or "None"}


VTU TEXTBOOK REFERENCE MATERIAL:

{context if context else "No matching textbook passages were retrieved. Do not claim textbook verification."}


STUDENT ANSWER SHEET:

Attached file.


Return this structure:

1. Question-wise evaluation with question number and question.

2. What the student wrote (brief transcription;
   mark unclear handwriting as [unclear]).

3. Correct concepts and points present.

4. Missing or incorrect concepts.

5. Marks awarded and reason for each deduction.
   Use the printed question marks where legible.

6. Total marks obtained and total possible marks
   for the evaluated questions.

7. Overall feedback and practical VTU exam improvement tips.

Be fair.

Do not award marks for content that is not visible.

If handwriting or a page is unreadable, say so.

This is an AI practice estimate, not an official VTU result.
"""


                    # GENERATE EVALUATION

                    eval_response = client.models.generate_content(

                        model=os.environ.get(
                            "GEMINI_MODEL",
                            "gemini-3.8-flash"
                        ),

                        contents=[

                            upload_to_gemini(
                                uploaded_question_paper
                            ),

                            upload_to_gemini(
                                uploaded_sheet
                            ),

                            grading_prompt

                        ],

                        config=types.GenerateContentConfig(

                            temperature=0.2,
                            max_output_tokens=4096

                        )
                    )


                    evaluation = (
                        eval_response.text
                        or "The AI returned an empty evaluation."
                    )


                    st.markdown("---")

                    st.subheader(
                        "📊 Evaluation Report"
                    )

                    st.markdown(evaluation)


                    # SAVE INDIVIDUAL USER HISTORY

                    save_evaluation(
                        user["email"],
                        uploaded_question_paper.name,
                        "See evaluation report"
                    )


                    if sources:

                        show_sources(sources)


            except Exception as exc:

                st.error(
                    f"Evaluation failed: {exc}"
                )

                st.info(
                    "Check that both files are readable PDFs/images "
                    "and that your Gemini API key has access to "
                    "a vision-capable model."
                )


    # INDIVIDUAL EVALUATION HISTORY

    st.markdown("---")

    st.subheader(
        "🗂️ Your recent evaluation activity"
    )

    history = get_history(user["email"])


    if history:

        for question, score, created in history:

            st.caption(
                f"{created} · {question} · {score}"
            )

    else:

        st.caption(
            "Your evaluation history will appear here "
            "after your first evaluation."
        )


# ============================================================
# FEATURE 4: GENERATE PDF NOTES
# ============================================================

elif page == "Generate PDF Notes":

    st.header(
        "📄 Interactive Q&A Study Notes & PDF Builder"
    )

    st.caption(
        "Add questions one by one, choose marks, generate "
        "textbook-grounded answers and download a combined PDF."
    )


    if "pdf_questions" not in st.session_state:

        st.session_state.pdf_questions = []


    with st.form(
        "add_question_form",
        clear_on_submit=True
    ):

        col1, col2 = st.columns([3, 1])

        with col1:

            new_q = st.text_input(
                "Enter Exam Question:",
                placeholder="e.g., Define Software Engineering and explain its characteristics."
            )

        with col2:

            new_marks = st.selectbox(
                "Allotted Marks:",
                [
                    "2 Marks",
                    "5 Marks",
                    "8 Marks",
                    "10 Marks"
                ],
                index=1
            )


        submitted = st.form_submit_button(
            "➕ Add Question to List"
        )


        if submitted:

            if new_q.strip():

                st.session_state.pdf_questions.append(
                    {
                        "question": new_q.strip(),
                        "marks": new_marks
                    }
                )

                st.success(
                    f"Added question "
                    f"{len(st.session_state.pdf_questions)}."
                )

            else:

                st.warning(
                    "Please type a question."
                )


    if st.session_state.pdf_questions:

        st.subheader(
            f"📋 Added Questions "
            f"({len(st.session_state.pdf_questions)})"
        )


        for idx, item in enumerate(
            st.session_state.pdf_questions,
            1
        ):

            c1, c2 = st.columns([5, 1])

            c1.markdown(
                f"**Q{idx}.** {item['question']} "
                f"— `{item['marks']}`"
            )

            if c2.button(
                "Remove",
                key=f"remove_{idx}"
            ):

                st.session_state.pdf_questions.pop(idx - 1)
                st.rerun()


        c1, c2 = st.columns([2, 1])


        generate_all = c1.button(
            "✨ Generate Answers & Build PDF",
            type="primary"
        )


        if c2.button("🗑️ Clear All"):

            st.session_state.pdf_questions = []
            st.rerun()


        if generate_all:

            sections = []

            progress = st.progress(0)

            status = st.empty()


            for idx, item in enumerate(
                st.session_state.pdf_questions,
                1
            ):

                q = item["question"]
                m = item["marks"]


                status.info(
                    f"Generating {idx}/"
                    f"{len(st.session_state.pdf_questions)}: {q}"
                )


                results, score = hybrid_retrieve(

                    q,
                    model,
                    collection,
                    documents,
                    metadatas,
                    bm25
                )


                if not results:

                    answer = (
                        "🚫 No answer found in uploaded textbooks. "
                        f"(Match: {score}%)"
                    )

                else:

                    context, sources = format_context(results)


                    depth = {

                        "2 Marks":
                        "Give a concise definition and 2-3 points "
                        "(about 60-80 words).",

                        "5 Marks":
                        "Give an introduction and 5 explained points "
                        "(about 180-250 words).",

                        "8 Marks":
                        "Give detailed subheadings and 7-8 explained "
                        "points (about 350-450 words).",

                        "10 Marks":
                        "Give a comprehensive answer with 8-10 points "
                        "and conclusion (about 500-650 words)."

                    }[m]


                    prompt = f"""
Write a VTU exam answer for {m}.

{depth}

Use the retrieved textbook context.

Address every part of the question.

Cite book and page.

If the context is unrelated, say no answer was found.

TEXTBOOK CONTEXT:

{context}

QUESTION:

{q}
"""


                    answer = generate_synthesized_answer(
                        client,
                        prompt,
                        sources
                    )


                sections.append(
                    f"### Q{idx}. {q} ({m})\n{answer}"
                )


                progress.progress(
                    idx / len(st.session_state.pdf_questions)
                )


            status.empty()


            full_notes = "\n\n---\n\n".join(sections)


            pdf = build_qa_pdf(
                "Custom VTU Question Bank",
                f"{len(sections)} Questions",
                full_notes
            )


            st.success(
                "✅ Your study notes are ready."
            )


            st.download_button(

                "⬇️ Download Complete Q&A Study Notes (PDF)",

                data=pdf,

                file_name="VTU_Custom_QA_Notes.pdf",

                mime="application/pdf",

                type="primary"

            )


            st.markdown(full_notes)


    else:

        st.info(
            "Add your first question above to begin."
        )


# ============================================================
# FEATURE 5: TEXTBOOK MANAGEMENT
# ============================================================

elif page == "Textbook Management":

    admin_emails = [

        x.strip().lower()

        for x in os.environ.get(
            "ADMIN_EMAILS",
            ""
        ).split(",")

        if x.strip()

    ]


    if admin_emails and user["email"].lower() not in admin_emails:

        st.error(
            "Textbook Management is restricted to administrator accounts."
        )

        st.info(
            "Ask the project administrator to add your email "
            "to ADMIN_EMAILS."
        )

        st.stop()


    st.header(
        "📚 Textbook Management"
    )

    st.caption(
        "Upload VTU PDF textbooks into the vector database "
        "or remove outdated textbooks."
    )


    all_meta_data = collection.get(
        include=["metadatas"]
    )

    all_metas = all_meta_data.get("metadatas") or []


    book_counts = {}
    book_subjects = {}


    for meta in all_metas:

        meta = meta or {}

        book = meta.get(
            "book",
            "VTU Textbook"
        )

        subject = meta.get(
            "subject",
            "General"
        )

        book_counts[book] = (
            book_counts.get(book, 0) + 1
        )

        book_subjects[book] = subject


    c1, c2 = st.columns(2)

    c1.metric(
        "Total Indexed Chunks",
        collection.count()
    )

    c2.metric(
        "Indexed Textbooks / PDFs",
        len(book_counts)
    )


    st.markdown("---")


    left, right = st.columns(
        2,
        gap="large"
    )


    # ADD TEXTBOOK

    with left:

        st.subheader(
            "➕ Add New Textbook (PDF)"
        )


        subject_input = st.text_input(
            "Subject Name / Code:",
            placeholder="e.g., Artificial Intelligence (BCS515B)"
        )


        uploaded_pdf = st.file_uploader(
            "Choose a VTU Textbook or Module PDF:",
            type=["pdf"],
            key="new_pdf_uploader"
        )


        if st.button(
            "📥 Index Textbook into Vector DB",
            type="primary"
        ):

            if uploaded_pdf is None:

                st.warning(
                    "Please select a PDF first."
                )

            else:

                try:

                    with st.spinner(
                        f"Extracting and indexing {uploaded_pdf.name}..."
                    ):

                        pdf_doc = fitz.open(
                            stream=uploaded_pdf.getvalue(),
                            filetype="pdf"
                        )


                        book_title = uploaded_pdf.name

                        subject_title = (
                            subject_input.strip()
                            or "VTU Subject"
                        )


                        texts = []
                        metas = []
                        ids = []


                        chunk_size = 1000
                        overlap = 200


                        for page_idx, pdf_page in enumerate(pdf_doc):

                            page_text = pdf_page.get_text("text")

                            if not page_text.strip():
                                continue


                            start = 0

                            while start < len(page_text):

                                piece = page_text[
                                    start:start + chunk_size
                                ].strip()


                                if piece:

                                    cid = hashlib.sha256(
                                        f"{book_title}_{page_idx + 1}_{piece}".encode()
                                    ).hexdigest()


                                    texts.append(piece)


                                    metas.append({

                                        "book": book_title,

                                        "subject": subject_title,

                                        "page": page_idx + 1

                                    })


                                    ids.append(cid)


                                start += chunk_size - overlap


                        if not texts:

                            st.error(
                                "No extractable text found. "
                                "This may be a scanned PDF."
                            )

                        else:

                            vectors = model.encode(
                                texts,
                                normalize_embeddings=True
                            ).tolist()


                            for start in range(
                                0,
                                len(ids),
                                64
                            ):

                                collection.upsert(

                                    ids=ids[start:start + 64],

                                    documents=texts[start:start + 64],

                                    embeddings=vectors[start:start + 64],

                                    metadatas=metas[start:start + 64]

                                )


                            load_system.clear()


                            st.success(
                                f"Indexed {book_title}: "
                                f"{len(ids)} chunks added."
                            )


                            time.sleep(1)

                            st.rerun()


                except Exception as exc:

                    st.error(
                        f"Failed to index PDF: {exc}"
                    )


    # DELETE TEXTBOOK

    with right:

        st.subheader(
            "🗑️ Indexed Textbooks & Delete"
        )


        if not book_counts:

            st.info(
                "No textbooks found in the database."
            )

        else:

            for book, count in book_counts.items():

                with st.container(border=True):

                    st.markdown(
                        f"**📘 {book}**"
                    )

                    st.caption(
                        f"{book_subjects.get(book, 'General')} "
                        f"· {count} chunks"
                    )


            selected = st.selectbox(
                "Select a textbook to remove:",
                list(book_counts)
            )


            if st.button(
                "🗑️ Delete Selected Textbook"
            ):

                try:

                    before = collection.count()

                    collection.delete(
                        where={"book": selected}
                    )

                    deleted = (
                        before - collection.count()
                    )


                    load_system.clear()


                    st.success(
                        f"Deleted {selected}: "
                        f"{deleted} chunks."
                    )


                    time.sleep(1)

                    st.rerun()


                except Exception as exc:

                    st.error(
                        f"Delete failed: {exc}"
                    )
