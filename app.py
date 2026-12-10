import os
import re
import time
import hashlib
import hmac
import sqlite3
import zipfile
import fitz
import streamlit as st
import chromadb

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from google import genai
from google.genai import types


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="VTU Campus Knowledge Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PREMIUM WEBSITE DESIGN
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #0D1220;
    color: #F4F6FC;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    background: #151D30;
    border-right: 1px solid #293750;
}

h1, h2, h3, h4 {
    color: #F4F6FC !important;
}

p, label, .stCaption {
    color: #C5CDDE;
}

/* INPUTS */

.stTextInput input,
.stTextArea textarea,
[data-baseweb="select"] > div {
    background: #202B42 !important;
    color: white !important;
    border: 1px solid #394967 !important;
    border-radius: 10px !important;
}

.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: #8878F0 !important;
}

/* BUTTONS */

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(110deg,#7566E9,#477FEA) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 44px;
    font-weight: 700 !important;
    transition: 0.2s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    filter: brightness(1.15);
    box-shadow: 0 5px 20px rgba(100,110,240,.2);
}

/* FILE UPLOAD */

[data-testid="stFileUploader"] section {
    background: #1B263B !important;
    border: 1px dashed #7183B5 !important;
    border-radius: 13px !important;
}

[data-testid="stFileUploader"] small {
    color: #C5CDDE !important;
}

/* METRICS */

[data-testid="stMetric"] {
    background: #1B263B;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #34435F;
}

/* PREMIUM LOGIN PAGE */

.login-panel {
    min-height: 610px;
    padding: 42px 35px;
    border-radius: 24px;
    border: 1px solid #394B70;
    background:
        radial-gradient(circle at 15% 10%, #354D83 0%, transparent 42%),
        linear-gradient(145deg,#1B3155,#17243F,#171D38);
    box-shadow: 0 20px 60px rgba(0,0,0,.25);
}

.login-logo {
    font-size: 55px;
    margin-bottom: 25px;
}

.login-title {
    font-size: 36px;
    font-weight: 800;
    line-height: 1.35;
    color: white;
}

.login-gradient {
    background: linear-gradient(90deg,#B4A5FF,#75C7FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.login-description {
    color: #C0CBE0;
    font-size: 14px;
    line-height: 1.9;
    margin-top: 20px;
}

.login-feature {
    display: flex;
    align-items: center;
    gap: 13px;
    background: rgba(255,255,255,.055);
    border: 1px solid rgba(255,255,255,.09);
    border-radius: 12px;
    padding: 14px;
    margin-top: 13px;
    color: #E8EDFA;
    font-size: 13px;
}

.feature-icon {
    font-size: 22px;
}

.login-footer {
    margin-top: 38px;
    font-size: 10px;
    letter-spacing: 1.5px;
    color: #91A2C1;
}

/* LOGIN FORM */

.login-form-card {
    background: #171F32;
    border: 1px solid #35445F;
    border-radius: 22px;
    padding: 27px;
    box-shadow: 0 15px 45px rgba(0,0,0,.22);
}

.login-heading {
    font-size: 30px;
    font-weight: 800;
    color: white;
}

.login-subtitle {
    font-size: 13px;
    color: #AAB8D0;
    line-height: 1.8;
    margin-bottom: 22px;
}

/* UPLOAD CARDS */

.vtu-upload-card {
    background: #1B263B;
    border: 1px solid #394967;
    border-radius: 14px;
    padding: 18px;
    margin: 12px 0;
}

[data-testid="stExpander"] {
    background: #19243A;
    border: 1px solid #35445F;
    border-radius: 12px;
}

hr {
    border-color: #35415A;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. USER AUTHENTICATION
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

            conn.execute("""
            INSERT INTO users(name,email,password_hash,salt)
            VALUES(?,?,?,?)
            """, (
                name.strip(),
                email.strip().lower(),
                password_hash,
                salt
            ))

        return True, "Account created successfully. You can now log in."

    except sqlite3.IntegrityError:

        return False, "An account with this email already exists."


def verify_user(email, password):

    with sqlite3.connect(AUTH_DB) as conn:

        row = conn.execute("""
        SELECT name,email,password_hash,salt
        FROM users
        WHERE email=? COLLATE NOCASE
        """, (email.strip(),)).fetchone()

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

        conn.execute("""
        INSERT INTO evaluation_history(user_email,question,score)
        VALUES(?,?,?)
        """, (email, question, score))


def get_history(email):

    with sqlite3.connect(AUTH_DB) as conn:

        return conn.execute("""
        SELECT question,score,created_at
        FROM evaluation_history
        WHERE user_email=?
        ORDER BY id DESC
        LIMIT 20
        """, (email,)).fetchall()


auth_db()

if "authenticated_user" not in st.session_state:
    st.session_state.authenticated_user = None

if "auth_view" not in st.session_state:
    st.session_state.auth_view = "login"


# ============================================================
# 4. PREMIUM LOGIN AND SIGNUP
# ============================================================

def render_auth():

    left, right = st.columns([1.08, 0.92], gap="large")

    with left:

        st.markdown("""
        <div class="login-panel">

            <div class="login-logo">🎓</div>

            <div class="login-title">
                VTU Campus<br>
                <span class="login-gradient">
                    Knowledge Assistant
                </span>
            </div>

            <div class="login-description">
                Your intelligent academic companion.

                Learn smarter, prepare better and excel
                in your VTU examinations with
                textbook-grounded AI assistance.
            </div>

            <br><br>

            <div class="login-feature">
                <span class="feature-icon">📚</span>
                Ask doubts using VTU textbooks
            </div>

            <div class="login-feature">
                <span class="feature-icon">✨</span>
                Generate exam-ready answers
            </div>

            <div class="login-feature">
                <span class="feature-icon">📝</span>
                Evaluate handwritten answer papers
            </div>

            <div class="login-feature">
                <span class="feature-icon">📄</span>
                Generate personalized PDF notes
            </div>

            <div class="login-footer">
                YOUR ACCOUNT · YOUR LEARNING · YOUR PROGRESS
            </div>

        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown("<br><br>", unsafe_allow_html=True)

        st.markdown(
            '<div class="login-form-card">',
            unsafe_allow_html=True
        )

        if st.session_state.auth_view == "signup":

            st.markdown(
                '<div class="login-heading">Create Account ✨</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="login-subtitle">'
                'Create your personal student account and start learning smarter.'
                '</div>',
                unsafe_allow_html=True
            )

            with st.form("signup_form"):

                name = st.text_input(
                    "Full Name",
                    placeholder="Enter your full name"
                )

                email = st.text_input(
                    "Email Address",
                    placeholder="student@example.com"
                )

                password = st.text_input(
                    "Create Password",
                    type="password",
                    placeholder="Minimum 8 characters"
                )

                confirm = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Re-enter your password"
                )

                submitted = st.form_submit_button(
                    "Create My Account →",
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

                    st.error("Password must contain at least 8 characters.")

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

            st.markdown("---")

            if st.button(
                "← Already have an account? Sign In",
                use_container_width=True
            ):

                st.session_state.auth_view = "login"
                st.rerun()

        else:

            st.markdown(
                '<div class="login-heading">Welcome Back 👋</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="login-subtitle">'
                'Sign in to continue your academic journey.'
                '</div>',
                unsafe_allow_html=True
            )

            with st.form("login_form"):

                email = st.text_input(
                    "Email Address",
                    placeholder="Enter your registered email"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password"
                )

                submitted = st.form_submit_button(
                    "Sign In →",
                    use_container_width=True
                )

            if submitted:

                if not email.strip() or not password:

                    st.warning("Enter your email and password.")

                else:

                    user = verify_user(email, password)

                    if user:

                        st.session_state.authenticated_user = user

                        st.rerun()

                    else:

                        st.error("Incorrect email or password.")

            st.markdown("---")

            st.markdown(
                "<center style='color:#AAB8D0;font-size:13px;'>"
                "New to VTU Campus Knowledge Assistant?"
                "</center>",
                unsafe_allow_html=True
            )

            if st.button(
                "Create a Student Account",
                use_container_width=True
            ):

                st.session_state.auth_view = "signup"
                st.rerun()

        st.markdown(
            "</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<center style='color:#8192B0;font-size:11px;margin-top:18px;'>"
            "SECURE STUDENT ACCESS · PERSONAL LEARNING SPACE"
            "</center>",
            unsafe_allow_html=True
        )


if not st.session_state.authenticated_user:

    render_auth()
    st.stop()


user = st.session_state.authenticated_user


# ============================================================
# 5. RAG SYSTEM
# ============================================================

@st.cache_resource
def load_system():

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


# ============================================================
# 6. HYBRID RETRIEVAL
# ============================================================

STOPWORDS = {
    "what", "is", "are", "the", "a", "an", "of", "in",
    "to", "for", "and", "or", "explain", "define",
    "describe", "discuss", "write", "note", "on",
    "with", "between", "difference", "short", "notes",
    "vtu", "question", "how", "why"
}


def hybrid_retrieve(
    query,
    model,
    collection,
    documents,
    metadatas,
    bm25,
    top_k=6,
    max_distance=0.72
):

    total = collection.count()

    if total == 0 or not query.strip():
        return [], 0.0

    sub_queries = [
        q.strip()
        for q in re.split(r"[?.]|\band\b", query)
        if len(q.strip()) > 6
    ]

    if not sub_queries:
        sub_queries = [query.strip()]

    if query.strip() not in sub_queries:
        sub_queries.insert(0, query.strip())

    combined = {}
    best_distance = 1.0

    for sub_query in sub_queries[:4]:

        vector = model.encode(
            sub_query,
            normalize_embeddings=True
        )

        result = collection.query(
            query_embeddings=[vector.tolist()],
            n_results=min(max(top_k, 6), total),
            include=["documents", "metadatas", "distances"]
        )

        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        for idx, doc in enumerate(docs):

            distance = (
                distances[idx]
                if idx < len(distances)
                else 1.0
            )

            best_distance = min(best_distance, distance)

            if distance <= max_distance or idx < 3:

                meta = metas[idx] if idx < len(metas) else {}

                combined[doc[:160]] = {
                    "text": doc,
                    "metadata": meta or {}
                }

    if bm25 is not None and documents:

        tokens = [
            w for w in re.findall(r"\w+", query.lower())
            if w not in STOPWORDS and len(w) > 2
        ]

        if tokens:

            scores = bm25.get_scores(tokens)

            ranked = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True
            )[:top_k]

            for idx in ranked:

                if scores[idx] > 0:

                    doc = documents[idx]

                    meta = (
                        metadatas[idx]
                        if idx < len(metadatas)
                        else {}
                    )

                    combined[doc[:160]] = {
                        "text": doc,
                        "metadata": meta or {}
                    }

    similarity = max(
        0.0,
        round((1.0 - best_distance) * 100, 1)
    )

    return list(combined.values())[:top_k], similarity


# ============================================================
# 7. FORMAT TEXTBOOK CONTEXT
# ============================================================

def format_context(results):

    context = ""
    sources = []

    for i, item in enumerate(results, 1):

        meta = item.get("metadata") or {}

        book = (
            meta.get("book")
            or meta.get("book_title")
            or meta.get("source_file")
            or meta.get("filename")
            or "VTU Textbook"
        )

        subject = (
            meta.get("subject")
            or meta.get("subject_name")
            or "General"
        )

        page = (
            meta.get("page")
            or meta.get("page_number")
            or "Unknown"
        )

        doc = item.get("text", "")

        context += f"""
[Source {i}]
Book: {book}
Subject: {subject}
Page: {page}
Content: {doc}
"""

        sources.append((book, subject, page, doc))

    return context, sources


# ============================================================
# 8. GEMINI ANSWER GENERATION
# ============================================================

def generate_synthesized_answer(client, prompt, retrieved_sources):

    model_name = os.environ.get(
        "GEMINI_MODEL",
        "gemini-2.5-flash"
    )

    try:

        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.25,
                max_output_tokens=3000,
                http_options=types.HttpOptions(
                    timeout=120000
                )
            )
        )

        if response and response.text:
            return response.text.strip()

        raise RuntimeError("Gemini returned an empty response.")

    except Exception as exc:

        details = "\n\n".join(
            f"**{book} — {subject}, page {page}**\n{doc[:900]}"
            for book, subject, page, doc in retrieved_sources[:4]
        )

        return (
            f"⚠️ **AI answer generation failed:** {exc}\n\n"
            "Retrieved textbook evidence:\n\n"
            f"{details}"
        )


# ============================================================
# 9. PDF GENERATION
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
        f"{4+i*2} 0 R"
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
            f"/Contents {content_no} 0 R >>\nendobj\n"
        )

        objects.append(
            f"{content_no} 0 obj\n"
            f"<< /Length {len(stream)} >>\n"
            f"stream\n{stream}\nendstream\nendobj\n"
        )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]

    for obj in objects:

        offsets.append(len(pdf))
        pdf.extend(obj.encode("latin-1"))

    xref = len(pdf)

    pdf.extend(
        f"xref\n0 {len(objects)+1}\n".encode("latin-1")
    )

    pdf.extend(b"0000000000 65535 f \n")

    for off in offsets[1:]:

        pdf.extend(
            f"{off:010d} 00000 n \n".encode("latin-1")
        )

    pdf.extend(
        f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF".encode("latin-1")
    )

    return bytes(pdf)


# ============================================================
# 10. HELPER FUNCTIONS
# ============================================================

def show_sources(sources):

    with st.expander("📚 View Reference Textbook Passages"):

        for book, subject, page, doc in sources:

            st.markdown(
                f"**{book} ({subject}) — Page {page}**"
            )

            st.caption(doc)


def upload_to_gemini(uploaded):

    if uploaded is None or not uploaded.getvalue():

        raise ValueError(
            "The uploaded file is empty or missing."
        )

    mime_type = uploaded.type or "application/octet-stream"

    if mime_type not in {
        "application/pdf",
        "image/png",
        "image/jpeg"
    }:

        raise ValueError(
            f"Unsupported file type: {mime_type}"
        )

    return types.Part.from_bytes(
        data=uploaded.getvalue(),
        mime_type=mime_type
    )


# ============================================================
# 11. LOAD RAG SYSTEM
# ============================================================

try:

    with st.spinner("Loading VTU textbook knowledge base..."):

        model, collection, documents, metadatas, bm25, client = load_system()

except Exception as exc:

    st.error(f"Could not load the AI system: {exc}")

    st.info(
        "Check your GEMINI_API_KEY, installed packages and vector database."
    )

    st.stop()


# ============================================================
# 12. MAIN WEBSITE AND NAVIGATION
# ============================================================

st.title("🎓 VTU Campus Knowledge Assistant")

st.caption(
    "Dual-Pane Grounded AI: Verbatim VTU Textbook Evidence "
    "+ Structured Synthesized Explanation."
)

st.sidebar.title("🧭 Navigation")

st.sidebar.markdown(
    f"**Signed in as:** {user['name']}"
)

st.sidebar.caption(user["email"])

if st.sidebar.button("Log out", use_container_width=True):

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
# 13. ASK YOUR DOUBT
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
                        f"🚫 No answer found in the uploaded textbooks. "
                        f"(Top match: {match_score}%)"
                    )

                    st.info(
                        "Upload the relevant textbook in Textbook Management."
                    )

                else:

                    context, sources = format_context(results)

                    prompt = f"""
You are a VTU professor. Answer using the textbook context only.

Give a direct definition, 5-7 clearly explained key points,
and a quick exam takeaway.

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
                        f"✅ Textbook-grounded answer "
                        f"(retrieval match: {match_score}%)"
                    )

                    left, right = st.columns(2, gap="large")

                    with left:

                        st.subheader("📚 Exact Textbook Evidence")

                        for idx, (
                            book,
                            subject,
                            page,
                            doc
                        ) in enumerate(sources, 1):

                            with st.container(border=True):

                                st.markdown(
                                    f"**Source {idx} — {book} "
                                    f"({subject}, Page {page})**"
                                )

                                st.write(doc.strip())

                    with right:

                        st.subheader("🤖 AI-Synthesized Answer")

                        with st.container(border=True):

                            st.markdown(answer)


# ============================================================
# 14. GENERATE EXAM ANSWERS
# ============================================================

elif page == "Generate Exam Answers":

    st.header("📝 Generate VTU Exam Answers")

    exam_q = st.text_input(
        "Enter Exam Question:",
        placeholder="e.g., Explain David Hooker's seven principles of Software Engineering."
    )

    marks = st.selectbox(
        "Marks Weightage:",
        ["2 Marks", "5 Marks", "8 Marks", "10 Marks"],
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
                        f"No matching reference found in the textbooks ({score}%)."
                    )

                else:

                    context, sources = format_context(results)

                    prompt = f"""
You are an expert VTU professor.
Write a complete {marks} exam answer.

Use the textbook context below.
Include subheadings, explained points and textbook page citations.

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
# 15. ANSWER PAPER EVALUATION
# ============================================================

elif page == "Answer Paper Evaluation":

    st.header("📊 AI Answer Paper Evaluation")

    st.caption(
        "Upload your question paper and handwritten answer sheet "
        "to receive a question-wise evaluation."
    )

    st.markdown("""
    <div class="vtu-upload-card">
        <h3>📄 Step 1 — Upload Question Paper</h3>
        <p>
        Ask us to upload the question paper.
        Upload the complete paper as a PDF or clear image.
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_question_paper = st.file_uploader(
        "Upload Question Paper",
        type=["pdf", "png", "jpg", "jpeg"],
        key="question_paper_uploader"
    )

    if uploaded_question_paper:

        st.success(
            f"Question paper ready: {uploaded_question_paper.name}"
        )

        if uploaded_question_paper.type.startswith("image/"):

            st.image(
                uploaded_question_paper,
                caption="Question Paper Preview",
                use_container_width=True
            )

    st.markdown("""
    <div class="vtu-upload-card">
        <h3>📝 Step 2 — Upload Your Answer Sheet</h3>
        <p>
        Upload your handwritten answers as a PDF or clear images.
        Ensure question numbers and handwriting are readable.
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_sheet = st.file_uploader(
        "Upload Handwritten Answer Sheet",
        type=["pdf", "png", "jpg", "jpeg"],
        key="answer_sheet_uploader"
    )

    if uploaded_sheet:

        st.success(
            f"Answer sheet ready: {uploaded_sheet.name}"
        )

        if uploaded_sheet.type.startswith("image/"):

            st.image(
                uploaded_sheet,
                caption="Answer Sheet Preview",
                use_container_width=True
            )

    max_marks = st.selectbox(
        "Default marks per question:",
        [2, 5, 8, 10, 15],
        index=1
    )

    extra_instructions = st.text_area(
        "Additional Instructions (Optional)",
        placeholder="Example: Evaluate only Questions 1(a), 1(b) and 2(a)."
    )

    if st.button(
        "📊 Evaluate My Answer Paper",
        type="primary",
        use_container_width=True
    ):

        if uploaded_question_paper is None:

            st.warning("Please upload the question paper first.")

        elif uploaded_sheet is None:

            st.warning("Please upload your answer sheet.")

        elif uploaded_question_paper.size > 20 * 1024 * 1024:

            st.error("Question paper exceeds the 20 MB limit.")

        elif uploaded_sheet.size > 20 * 1024 * 1024:

            st.error("Answer sheet exceeds the 20 MB limit.")

        else:

            try:

                question_part = upload_to_gemini(
                    uploaded_question_paper
                )

                answer_part = upload_to_gemini(
                    uploaded_sheet
                )

                model_name = os.environ.get(
                    "GEMINI_MODEL",
                    "gemini-2.5-flash"
                )

                with st.spinner(
                    "Reading question paper and evaluating answers..."
                ):

                    extraction_prompt = """
Read the attached question paper.

Transcribe every visible question and sub-question in order.

Preserve:
- Question numbering
- Instructions
- Printed marks

Mark unreadable text as [unclear].
Do not solve the questions.
"""

                    q_response = client.models.generate_content(
                        model=model_name,
                        contents=[
                            question_part,
                            extraction_prompt
                        ],
                        config=types.GenerateContentConfig(
                            temperature=0.1,
                            max_output_tokens=5000
                        )
                    )

                    extracted_questions = (
                        q_response.text or ""
                    ).strip()

                    if not extracted_questions:

                        raise RuntimeError(
                            "Question paper could not be read. "
                            "Please upload a clearer scan."
                        )

                    results, match_score = hybrid_retrieve(
                        extracted_questions[:5000],
                        model,
                        collection,
                        documents,
                        metadatas,
                        bm25,
                        top_k=8
                    )

                    context, sources = (
                        format_context(results)
                        if results
                        else ("", [])
                    )

                    grading_prompt = f"""
You are an objective VTU university examination practice evaluator.

Evaluate the attached handwritten answer sheet against
the attached question paper.

QUESTION PAPER TRANSCRIPTION:
{extracted_questions}

DEFAULT MARKS PER QUESTION:
{max_marks}

ADDITIONAL INSTRUCTIONS:
{extra_instructions.strip() or "None"}

RELEVANT VTU TEXTBOOK EXTRACTS:
{context if context else "No relevant textbook passages were retrieved. Do not claim textbook verification."}

Inspect all visible pages of the attached answer sheet.

Return a detailed report containing:

1. Question-wise evaluation.
2. Student answer summary.
3. Correct concepts and points.
4. Missing or incorrect concepts.
5. Marks awarded and maximum marks.
6. Reasons for deductions.
7. Total marks obtained and possible marks.
8. Overall feedback.
9. Practical VTU exam improvement suggestions.

Use printed marks wherever visible.
Use default marks only when printed marks are unavailable.

Do not award marks for invisible or unanswered content.

Clearly distinguish textbook-supported observations
from general evaluation.

This is an AI practice estimate, not an official VTU result.
"""

                    eval_response = client.models.generate_content(
                        model=model_name,
                        contents=[
                            question_part,
                            answer_part,
                            grading_prompt
                        ],
                        config=types.GenerateContentConfig(
                            temperature=0.2,
                            max_output_tokens=6000,
                            http_options=types.HttpOptions(
                                timeout=120000
                            )
                        )
                    )

                    evaluation = (
                        eval_response.text or ""
                    ).strip()

                    if not evaluation:

                        raise RuntimeError(
                            "Gemini returned an empty evaluation."
                        )

                st.success("Evaluation completed successfully!")

                st.subheader("📊 Your Evaluation Report")

                st.markdown(evaluation)

                st.download_button(
                    "⬇️ Download Evaluation Report",
                    data=evaluation,
                    file_name="VTU_Answer_Paper_Evaluation.txt",
                    mime="text/plain"
                )

                save_evaluation(
                    user["email"],
                    uploaded_question_paper.name,
                    "Evaluation completed"
                )

                if sources:
                    show_sources(sources)

                else:
                    st.caption(
                        "No matching textbook chunks were retrieved. "
                        "Textbook verification was limited."
                    )

            except Exception as exc:

                st.error(
                    f"Evaluation failed: {exc}"
                )

                st.info(
                    "Check your Gemini API key, model access "
                    "and uploaded documents."
                )

    st.markdown("---")

    st.subheader("🗂️ Your Recent Evaluation Activity")

    history = get_history(user["email"])

    if history:

        for question_name, score, created in history:

            st.caption(
                f"{created} · {question_name} · {score}"
            )

    else:

        st.caption(
            "Your evaluation history will appear here."
        )


# ============================================================
# 16. GENERATE PDF NOTES
# ============================================================

elif page == "Generate PDF Notes":

    st.header("📄 Interactive Q&A Study Notes & PDF Builder")

    st.caption(
        "Add questions, choose marks, generate textbook-grounded "
        "answers and download a combined PDF."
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
                placeholder="e.g., Define Software Engineering."
            )

        with col2:

            new_marks = st.selectbox(
                "Allotted Marks:",
                ["2 Marks", "5 Marks", "8 Marks", "10 Marks"],
                index=1
            )

        submitted = st.form_submit_button(
            "➕ Add Question to List"
        )

        if submitted:

            if new_q.strip():

                st.session_state.pdf_questions.append({
                    "question": new_q.strip(),
                    "marks": new_marks
                })

                st.success(
                    f"Added question {len(st.session_state.pdf_questions)}."
                )

            else:

                st.warning("Please type a question.")

    if st.session_state.pdf_questions:

        st.subheader(
            f"📋 Added Questions ({len(st.session_state.pdf_questions)})"
        )

        for idx, item in enumerate(
            st.session_state.pdf_questions,
            1
        ):

            c1, c2 = st.columns([5, 1])

            c1.markdown(
                f"**Q{idx}.** {item['question']} — `{item['marks']}`"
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

                question = item["question"]
                marks = item["marks"]

                status.info(
                    f"Generating {idx}/{len(st.session_state.pdf_questions)}"
                )

                results, score = hybrid_retrieve(
                    question,
                    model,
                    collection,
                    documents,
                    metadatas,
                    bm25
                )

                if not results:

                    answer = (
                        f"No answer found in uploaded textbooks. "
                        f"(Match: {score}%)"
                    )

                else:

                    context, sources = format_context(results)

                    depth = {
                        "2 Marks": "Give a concise definition and 2-3 points (about 60-80 words).",
                        "5 Marks": "Give an introduction and 5 explained points (about 180-250 words).",
                        "8 Marks": "Give detailed subheadings and 7-8 explained points (about 350-450 words).",
                        "10 Marks": "Give a comprehensive answer with 8-10 points and conclusion (about 500-650 words)."
                    }[marks]

                    prompt = f"""
Write a VTU examination answer for {marks}.

{depth}

Use the retrieved textbook context.
Address every part of the question.
Cite book and page references.

If context is unrelated, say no answer was found.

TEXTBOOK CONTEXT:
{context}

QUESTION:
{question}
"""

                    answer = generate_synthesized_answer(
                        client,
                        prompt,
                        sources
                    )

                sections.append(
                    f"### Q{idx}. {question} ({marks})\n{answer}"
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

            st.success("Your study notes are ready!")

            st.download_button(
                "⬇️ Download Complete Q&A Study Notes (PDF)",
                data=pdf,
                file_name="VTU_Custom_QA_Notes.pdf",
                mime="application/pdf",
                type="primary"
            )

            st.markdown(full_notes)

    else:

        st.info("Add your first question above to begin.")


# ============================================================
# 17. TEXTBOOK MANAGEMENT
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

    if (
        admin_emails
        and user["email"].lower() not in admin_emails
    ):

        st.error(
            "Textbook Management is restricted to administrator accounts."
        )

        st.info(
            "Ask the project administrator to add your email to ADMIN_EMAILS."
        )

        st.stop()

    st.header("📚 Textbook Management")

    st.caption(
        "Upload VTU PDF textbooks into the vector database "
        "or remove an indexed textbook."
    )

    all_data = collection.get(
        include=["metadatas"]
    )

    all_ids = all_data.get("ids") or []
    all_metas = all_data.get("metadatas") or []

    book_counts = {}
    book_subjects = {}

    for meta in all_metas:

        meta = meta or {}

        book_name = (
            meta.get("book")
            or meta.get("book_title")
            or meta.get("source_file")
            or meta.get("filename")
            or "VTU Textbook"
        )

        subject_name = (
            meta.get("subject")
            or meta.get("subject_name")
            or "General"
        )

        book_counts[book_name] = (
            book_counts.get(book_name, 0) + 1
        )

        book_subjects[book_name] = subject_name

    metric_left, metric_right = st.columns(2)

    metric_left.metric(
        "Total Indexed Chunks",
        collection.count()
    )

    metric_right.metric(
        "Indexed Textbooks / PDFs",
        len(book_counts)
    )

    st.markdown("---")

    left, right = st.columns(2, gap="large")

    # --------------------------------------------------------
    # UPLOAD TEXTBOOK
    # --------------------------------------------------------

    with left:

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

        if st.button(
            "📥 Index Textbook into Vector DB",
            type="primary"
        ):

            if uploaded_pdf is None:

                st.warning("Please select a PDF first.")

            elif uploaded_pdf.size > 50 * 1024 * 1024:

                st.error("PDF exceeds the 50 MB upload limit.")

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

                        for page_idx, pdf_page in enumerate(
                            pdf_doc
                        ):

                            page_text = pdf_page.get_text("text")

                            if not page_text.strip():
                                continue

                            start_pos = 0

                            while start_pos < len(page_text):

                                piece = page_text[
                                    start_pos:start_pos + chunk_size
                                ].strip()

                                if piece:

                                    chunk_id = hashlib.sha256(
                                        f"{book_title}_{page_idx + 1}_{piece}".encode("utf-8")
                                    ).hexdigest()

                                    texts.append(piece)

                                    metas.append({
                                        "book": book_title,
                                        "book_title": book_title,
                                        "source_file": book_title,
                                        "subject": subject_title,
                                        "page": page_idx + 1
                                    })

                                    ids.append(chunk_id)

                                start_pos += chunk_size - overlap

                        pdf_doc.close()

                        if not texts:

                            st.error(
                                "No extractable text found. "
                                "Scanned PDFs require OCR."
                            )

                        else:

                            vectors = model.encode(
                                texts,
                                normalize_embeddings=True
                            ).tolist()

                            for batch_start in range(
                                0,
                                len(ids),
                                64
                            ):

                                batch_end = batch_start + 64

                                collection.upsert(
                                    ids=ids[batch_start:batch_end],
                                    documents=texts[batch_start:batch_end],
                                    embeddings=vectors[batch_start:batch_end],
                                    metadatas=metas[batch_start:batch_end]
                                )

                            load_system.clear()

                            st.success(
                                f"Successfully indexed {book_title}: "
                                f"{len(ids)} chunks added."
                            )

                            st.rerun()

                except Exception as exc:

                    st.error(
                        f"Failed to index PDF: {exc}"
                    )

    # --------------------------------------------------------
    # VIEW AND DELETE TEXTBOOKS
    # --------------------------------------------------------

    with right:

        st.subheader("🗑️ Indexed Textbooks & Delete")

        if not book_counts:

            st.info(
                "No textbooks found in the database."
            )

        else:

            for book_name, chunk_count in sorted(
                book_counts.items()
            ):

                with st.container(border=True):

                    st.markdown(
                        f"**📘 {book_name}**"
                    )

                    st.caption(
                        f"{book_subjects.get(book_name, 'General')} "
                        f"· {chunk_count} chunks"
                    )

            selected_book = st.selectbox(
                "Select a textbook to remove:",
                sorted(book_counts.keys()),
                key="delete_textbook_select"
            )

            confirm_delete = st.checkbox(
                f"I confirm that I want to permanently delete {selected_book}",
                key="confirm_delete_textbook"
            )

            if st.button(
                "🗑️ Delete Selected Textbook",
                type="secondary",
                disabled=not confirm_delete
            ):

                try:

                    fresh_data = collection.get(
                        include=["metadatas"]
                    )

                    fresh_ids = fresh_data.get("ids") or []
                    fresh_metas = fresh_data.get("metadatas") or []

                    ids_to_delete = []

                    for chunk_id, meta in zip(
                        fresh_ids,
                        fresh_metas
                    ):

                        meta = meta or {}

                        stored_book = (
                            meta.get("book")
                            or meta.get("book_title")
                            or meta.get("source_file")
                            or meta.get("filename")
                            or "VTU Textbook"
                        )

                        if stored_book == selected_book:

                            ids_to_delete.append(chunk_id)

                    if not ids_to_delete:

                        st.warning(
                            "No matching chunks were found. "
                            "Refresh and check the textbook list."
                        )

                    else:

                        for batch_start in range(
                            0,
                            len(ids_to_delete),
                            500
                        ):

                            collection.delete(
                                ids=ids_to_delete[
                                    batch_start:batch_start + 500
                                ]
                            )

                        load_system.clear()

                        st.success(
                            f"Deleted {selected_book}: "
                            f"{len(ids_to_delete)} chunks removed."
                        )

                        st.rerun()

                except Exception as exc:

                    st.error(
                        f"Delete failed: {exc}"
                    )
