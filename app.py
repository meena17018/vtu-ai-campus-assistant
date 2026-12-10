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
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="VTU AI Campus Assistant",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# 2. WEBSITE THEME
# ============================================================

st.markdown("""
<style>

.stApp {
    background: #111827;
    color: #F3F4F6;
}

[data-testid="stSidebar"] {
    background: #172033;
    border-right: 1px solid #2D3A52;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

p, label, .stCaption {
    color: #C6D0E1;
}

.stTextInput input,
.stTextArea textarea,
[data-baseweb="select"] > div {
    background: #202C40 !important;
    color: #F8FAFC !important;
    border: 1px solid #40516D !important;
    border-radius: 10px !important;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(
        100deg,
        #7567E8,
        #477FE8
    ) !important;

    color: white !important;
    border: 0 !important;
    border-radius: 10px !important;
    min-height: 44px;
    font-weight: 650 !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    filter: brightness(1.12);
}

div[data-testid="stFileUploader"] section {
    background: #202C40 !important;
    border: 1px dashed #7185AC !important;
    border-radius: 13px !important;
}

div[data-testid="stFileUploader"] small {
    color: #D2DCEC !important;
}

div[data-testid="stMetric"] {
    background: #202C40;
    padding: 13px;
    border-radius: 11px;
    border: 1px solid #34445F;
}


/* LOGIN BRANDING */

.login-hero {
    background: linear-gradient(
        145deg,
        #25365B 0%,
        #1B2D49 55%,
        #17243B 100%
    );

    border: 1px solid #405579;
    border-radius: 22px;
    padding: 38px 34px;
    min-height: 535px;

    box-shadow: 0 18px 45px rgba(0,0,0,.20);
}

.login-kicker {
    color: #B9C8E5;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
}

.login-title {
    color: #FFFFFF;
    font-size: clamp(29px,3vw,42px);
    line-height: 1.16;
    font-weight: 850;
    margin: 18px 0 14px;
}

.login-gradient {
    background: linear-gradient(
        90deg,
        #B9A9FF,
        #83D2FF
    );

    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.login-desc {
    color: #C4D0E4;
    line-height: 1.8;
    font-size: 15px;
    margin-bottom: 26px;
}

.login-feature {
    display: flex;
    align-items: center;
    gap: 13px;
    margin: 17px 0;
    color: #EDF2FC;
    font-size: 14px;
}

.login-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;

    width: 39px;
    height: 39px;

    border-radius: 11px;
    background: #35466B;

    font-size: 19px;
    flex-shrink: 0;
}

.login-note {
    border-top: 1px solid #405579;
    padding-top: 20px;
    margin-top: 30px;

    color: #AFC0DD;
    font-size: 11px;
    letter-spacing: 1.3px;
}


/* UPLOAD CARDS */

.upload-card {
    background: #1D2A40;
    border: 1px solid #405574;
    border-radius: 15px;

    padding: 17px 19px;
    margin: 10px 0 13px;
}

.upload-card h3 {
    margin: 0 0 6px;
    font-size: 19px;
}

.upload-card p {
    margin: 0;
    color: #B9C7DD;
    font-size: 13px;
    line-height: 1.6;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. STUDENT AUTHENTICATION
# ============================================================

AUTH_DB = os.environ.get(
    "AUTH_DB_PATH",
    "vtu_users.db"
)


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
            INSERT INTO users(
                name,
                email,
                password_hash,
                salt
            )
            VALUES (?, ?, ?, ?)
            """, (
                name.strip(),
                email.strip().lower(),
                password_hash,
                salt
            ))

        return True, "Account created successfully!"

    except sqlite3.IntegrityError:

        return False, "This email is already registered."


def verify_user(email, password):

    with sqlite3.connect(AUTH_DB) as conn:

        row = conn.execute("""
        SELECT name, email, password_hash, salt
        FROM users
        WHERE email = ? COLLATE NOCASE
        """, (email.strip(),)).fetchone()

    if not row:
        return None

    expected, _ = hash_password(
        password,
        row[3]
    )

    if hmac.compare_digest(expected, row[2]):

        return {
            "name": row[0],
            "email": row[1]
        }

    return None


def save_evaluation(email, question, score):

    with sqlite3.connect(AUTH_DB) as conn:

        conn.execute("""
        INSERT INTO evaluation_history(
            user_email,
            question,
            score
        )
        VALUES (?, ?, ?)
        """, (
            email,
            question,
            score
        ))


def get_history(email):

    with sqlite3.connect(AUTH_DB) as conn:

        return conn.execute("""
        SELECT question, score, created_at
        FROM evaluation_history
        WHERE user_email = ?
        ORDER BY id DESC
        LIMIT 20
        """, (email,)).fetchall()


auth_db()


if "authenticated_user" not in st.session_state:
    st.session_state.authenticated_user = None

if "auth_view" not in st.session_state:
    st.session_state.auth_view = "login"


# ============================================================
# 4. LOGIN AND SIGNUP PAGE
# ============================================================

def render_auth():

    left, right = st.columns(
        [1.05, 0.95],
        gap="large"
    )

    # LEFT PANEL

       # LEFT PANEL - FIXED HTML RENDERING

    with left:

        st.html("""
        <div style="
            background: linear-gradient(145deg, #25365B, #17243B);
            border: 1px solid #405579;
            border-radius: 22px;
            padding: 40px 34px;
            min-height: 535px;
            font-family: sans-serif;
            color: white;
        ">

            <div style="
                color: #B9C8E5;
                font-size: 12px;
                letter-spacing: 2px;
                font-weight: bold;
            ">
                YOUR PERSONAL ACADEMIC WORKSPACE
            </div>

            <div style="font-size: 58px; margin-top: 28px;">
                🎓
            </div>

            <div style="
                font-size: 38px;
                line-height: 1.2;
                font-weight: 800;
                margin-top: 15px;
            ">
                VTU Campus

                <br>

                <span style="
                    background: linear-gradient(90deg,#B9A9FF,#83D2FF);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                ">
                    Knowledge Assistant
                </span>
            </div>

            <div style="
                color: #C4D0E4;
                font-size: 15px;
                line-height: 1.9;
                margin-top: 22px;
                margin-bottom: 28px;
            ">
                Your intelligent academic companion.

                <br>

                Learn smarter, prepare better and excel
                in your VTU examinations with
                textbook-grounded AI assistance.
            </div>

            <div style="
                display: flex;
                align-items: center;
                gap: 14px;
                margin: 20px 0;
                font-size: 14px;
                color: #EDF2FC;
            ">
                <span style="font-size: 23px;">📚</span>
                Ask doubts from VTU textbooks
            </div>

            <div style="
                display: flex;
                align-items: center;
                gap: 14px;
                margin: 20px 0;
                font-size: 14px;
                color: #EDF2FC;
            ">
                <span style="font-size: 23px;">✨</span>
                Generate exam-ready answers
            </div>

            <div style="
                display: flex;
                align-items: center;
                gap: 14px;
                margin: 20px 0;
                font-size: 14px;
                color: #EDF2FC;
            ">
                <span style="font-size: 23px;">📝</span>
                AI-powered answer paper evaluation
            </div>

            <div style="
                display: flex;
                align-items: center;
                gap: 14px;
                margin: 20px 0;
                font-size: 14px;
                color: #EDF2FC;
            ">
                <span style="font-size: 23px;">📄</span>
                Download personalised study notes
            </div>

            <div style="
                border-top: 1px solid #405579;
                padding-top: 22px;
                margin-top: 35px;
                color: #AFC0DD;
                font-size: 11px;
                letter-spacing: 1.5px;
            ">
                LEARN SMARTER · PREPARE BETTER · ACHIEVE MORE
            </div>

        </div>
        """)


    # RIGHT PANEL

    with right:

        if st.session_state.auth_view == "signup":

            st.markdown("""
            <h2>Create your account ✨</h2>
            <p>Set up your personal student workspace.</p>
            """, unsafe_allow_html=True)

            with st.form("signup_form"):

                name = st.text_input(
                    "Full name",
                    placeholder="Enter your full name"
                )

                email = st.text_input(
                    "Email address",
                    placeholder="student@example.com"
                )

                password = st.text_input(
                    "Create password",
                    type="password",
                    placeholder="At least 8 characters"
                )

                confirm = st.text_input(
                    "Confirm password",
                    type="password",
                    placeholder="Re-enter your password"
                )

                submitted = st.form_submit_button(
                    "Create student account →",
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

                    st.error(
                        "Use a password with at least 8 characters."
                    )

                elif password != confirm:

                    st.error("Passwords do not match.")

                else:

                    ok, msg = create_user(
                        name,
                        email,
                        password
                    )

                    if ok:

                        st.success(msg)

                        st.session_state.auth_view = "login"

                        st.rerun()

                    else:

                        st.error(msg)

            if st.button(
                "← Back to sign in",
                use_container_width=True
            ):

                st.session_state.auth_view = "login"

                st.rerun()

        else:

            st.markdown("""
            <h2>Welcome back 👋</h2>
            <p>Sign in to continue your academic journey.</p>
            """, unsafe_allow_html=True)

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
                    "Sign in →",
                    use_container_width=True
                )

            if submitted:

                if not email.strip() or not password:

                    st.error(
                        "Enter your email address and password."
                    )

                else:

                    logged_in_user = verify_user(
                        email,
                        password
                    )

                    if logged_in_user:

                        st.session_state.authenticated_user = logged_in_user

                        st.rerun()

                    else:

                        st.error(
                            "Incorrect email or password. Please try again."
                        )

            st.markdown("""
            <div style="text-align:center;color:#AEBBD0;font-size:13px;">
                New to VTU Campus Knowledge Assistant?
            </div>
            """, unsafe_allow_html=True)

            if st.button(
                "Create a student account",
                use_container_width=True
            ):

                st.session_state.auth_view = "signup"

                st.rerun()

        st.markdown("""
        <div style="
            text-align:center;
            color:#8493AC;
            font-size:11px;
            margin-top:22px;
        ">
            YOUR ACCOUNT · YOUR LEARNING · YOUR PROGRESS
        </div>
        """, unsafe_allow_html=True)


if not st.session_state.authenticated_user:

    render_auth()

    st.stop()


user = st.session_state.authenticated_user


# ============================================================
# 5. LOAD RAG SYSTEM
# ============================================================

@st.cache_resource
def load_system():

    import zipfile

    if (
        os.path.exists("vector_db.zip")
        and not os.path.exists("./vector_db/chroma.sqlite3")
    ):

        with zipfile.ZipFile(
            "vector_db.zip",
            "r"
        ) as zf:

            zf.extractall("./vector_db")

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    db = chromadb.PersistentClient(
        path=os.environ.get(
            "VECTOR_DB_DIR",
            "./vector_db"
        )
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

    bm25 = (
        BM25Okapi(tokenized)
        if tokenized else None
    )

    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:

        try:

            api_key = st.secrets.get(
                "GEMINI_API_KEY",
                ""
            )

        except Exception:

            api_key = ""

    if not api_key:

        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to Streamlit Secrets."
        )

    client = genai.Client(
        api_key=api_key
    )

    return (
        model,
        collection,
        documents,
        metadatas,
        bm25,
        client
    )


GEMINI_MODEL = os.environ.get(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)


# ============================================================
# 6. HYBRID RETRIEVAL
# ============================================================

STOPWORDS = {
    "what", "is", "are", "the", "a", "an",
    "of", "in", "to", "for", "and", "or",
    "explain", "define", "describe", "discuss",
    "write", "note", "on", "with", "between",
    "difference", "short", "notes", "vtu",
    "question", "how", "why"
}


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
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        distances = semantic.get(
            "distances",
            [[]]
        )[0]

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
            w
            for w in re.findall(
                r"\w+",
                query.lower()
            )
            if w not in STOPWORDS and len(w) > 2
        ]

        if tokens:

            scores = bm25.get_scores(tokens)

            indexes = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True
            )[:3]

            for idx in indexes:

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
# 7. FORMAT TEXTBOOK CONTEXT
# ============================================================

def format_context(results):

    context = ""

    sources = []

    for i, item in enumerate(results, 1):

        meta = item["metadata"] or {}

        book = meta.get(
            "book",
            "VTU Textbook"
        )

        subject = meta.get(
            "subject",
            "General"
        )

        page = meta.get(
            "page",
            "Unknown"
        )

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
# 8. GEMINI ANSWER GENERATION
# ============================================================

def generate_synthesized_answer(
    client,
    prompt,
    retrieved_sources
):

    try:

        response = client.models.generate_content(

            model=GEMINI_MODEL,

            contents=prompt,

            config=types.GenerateContentConfig(
                temperature=0.35,
                max_output_tokens=2048
            )

        )

        if response and response.text:

            return response.text

    except Exception as exc:

        st.warning(
            f"AI generation temporarily failed: {exc}"
        )

    points = []

    for book, subject, page, doc in retrieved_sources[:3]:

        points.append(
            f"- **{book}, p.{page}:** "
            f"{' '.join(doc.split())[:350]}..."
        )

    return (
        "⚠️ AI service is currently unavailable. "
        "Here are the retrieved textbook passages:\n\n"
        + "\n".join(points)
    )


# ============================================================
# 9. PDF GENERATION
# ============================================================

def build_qa_pdf(
    topic,
    marks_label,
    qa_markdown
):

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
        lines[i:i+44]
        for i in range(
            0,
            max(1, len(lines)),
            44
        )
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

        pdf.extend(
            obj.encode("latin-1")
        )

    xref = len(pdf)

    pdf.extend(
        f"xref\n0 {len(objects)+1}\n".encode("latin-1")
    )

    pdf.extend(
        b"0000000000 65535 f \n"
    )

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
# 10. SOURCE DISPLAY
# ============================================================

def show_sources(sources):

    with st.expander(
        "📚 View Reference Textbook Passages"
    ):

        for book, subj, page, doc in sources:

            st.markdown(
                f"**{book} ({subj}) — Page {page}**"
            )

            st.caption(doc)


# ============================================================
# 11. FILE UPLOAD UTILITIES
# ============================================================

MAX_UPLOAD_MB = 20


def validate_upload(uploaded):

    if uploaded is None:

        return False

    if uploaded.size == 0:

        st.error("The uploaded file is empty.")

        return False

    if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:

        st.error(
            f"File exceeds the {MAX_UPLOAD_MB} MB limit."
        )

        return False

    allowed = {
        "application/pdf",
        "image/png",
        "image/jpeg"
    }

    if uploaded.type not in allowed:

        st.error("Unsupported file format.")

        return False

    return True


def upload_to_gemini(uploaded):

    if uploaded is None:

        raise ValueError(
            "No file was provided."
        )

    file_bytes = uploaded.getvalue()

    if not file_bytes:

        raise ValueError(
            f"The uploaded file {uploaded.name} is empty."
        )

    mime_type = uploaded.type or (
        "application/pdf"
        if uploaded.name.lower().endswith(".pdf")
        else "image/jpeg"
    )

    if mime_type not in {
        "application/pdf",
        "image/png",
        "image/jpeg"
    }:

        raise ValueError(
            f"Unsupported file type: {mime_type}"
        )

    return types.Part.from_bytes(
        data=file_bytes,
        mime_type=mime_type
    )


# ============================================================
# 12. LOAD APPLICATION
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

    st.error(
        f"Could not load the AI system: {exc}"
    )

    st.info(
        "Check your GEMINI_API_KEY, installed packages "
        "and vector database."
    )

    st.stop()


# ============================================================
# 13. MAIN HEADER
# ============================================================

st.title(
    "🎓 VTU Campus Knowledge Assistant"
)

st.caption(
    "Dual-Pane Grounded AI: Verbatim VTU Textbook Evidence "
    "+ Structured Synthesized Explanation."
)


# ============================================================
# 14. SIDEBAR
# ============================================================

st.sidebar.title(
    "🧭 Navigation"
)

st.sidebar.markdown(
    f"**Signed in as:** {user['name']}"
)

st.sidebar.caption(
    user["email"]
)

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
# 15. ASK YOUR DOUBT
# ============================================================

if page == "Ask Your Doubt":

    st.header(
        "💬 Ask Your Academic Doubt"
    )

    question = st.text_area(
        "Enter your VTU question:",
        placeholder="e.g., Define AI or Explain Software Project Management"
    )

    if st.button(
        "✨ Generate Dual Answer",
        type="primary"
    ):

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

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
                        f"No answer found in uploaded textbooks. "
                        f"(Top match: {match_score}%)"
                    )

                    st.info(
                        "Upload the relevant textbook in Textbook Management."
                    )

                else:

                    context, sources = format_context(
                        results
                    )

                    prompt = f"""
You are a VTU professor.

Answer using the textbook context only.

Give:
- A direct definition
- 5-7 clearly explained key points
- A quick exam takeaway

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

                    left, right = st.columns(
                        2,
                        gap="large"
                    )

                    with left:

                        st.subheader(
                            "📚 Exact Textbook Evidence"
                        )

                        for idx, (
                            book,
                            subj,
                            pg,
                            doc
                        ) in enumerate(sources, 1):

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
# 16. GENERATE EXAM ANSWERS
# ============================================================

elif page == "Generate Exam Answers":

    st.header(
        "📝 Generate VTU Exam Answers"
    )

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

            st.warning(
                "Please enter an exam question."
            )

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
                        f"No matching reference found "
                        f"in the textbooks ({score}%)."
                    )

                else:

                    context, sources = format_context(
                        results
                    )

                    prompt = f"""
You are an expert VTU professor.

Write a complete {marks} exam answer.

Use the textbook context below.

Include:
- Suitable subheadings
- Explained points
- Textbook page citations

If context is unrelated, clearly state
that no answer was found.

TEXTBOOK CONTEXT:
{context}

QUESTION ({marks}):
{exam_q}
"""

                    st.success(
                        f"✅ Grounded exam answer (match: {score}%)"
                    )

                    answer = generate_synthesized_answer(
                        client,
                        prompt,
                        sources
                    )

                    st.markdown(answer)

                    show_sources(sources)


# ============================================================
# 17. ANSWER PAPER EVALUATION
# ============================================================

elif page == "Answer Paper Evaluation":

    st.header(
        "📝 AI Answer Paper Evaluation"
    )

    st.caption(
        "Upload your original question paper and handwritten "
        "answer sheet. The AI will compare your answers with "
        "relevant VTU textbook passages."
    )


    # --------------------------------------------------------
    # QUESTION PAPER UPLOAD
    # --------------------------------------------------------

    st.markdown("""
    <div class="upload-card">

        <h3>
            📄 Step 1 · Upload the Question Paper
        </h3>

        <p>
            Ask us to upload the question paper.
            Add the official question paper as a PDF
            or a clear image. The AI uses it to identify
            question numbers and printed marks.
        </p>

    </div>
    """, unsafe_allow_html=True)


    uploaded_question_paper = st.file_uploader(

        "Question paper — PDF, PNG or JPG",

        type=[
            "pdf",
            "png",
            "jpg",
            "jpeg"
        ],

        key="question_paper_uploader",

        help="Upload the complete original question paper."

    )


    if uploaded_question_paper is not None:

        st.success(
            f"Question paper ready: "
            f"{uploaded_question_paper.name} · "
            f"{uploaded_question_paper.size / 1024:.1f} KB"
        )

        if uploaded_question_paper.type.startswith("image/"):

            st.image(
                uploaded_question_paper.getvalue(),
                caption="Question Paper Preview",
                use_container_width=True
            )

        else:

            st.info(
                "Question-paper PDF selected. "
                "It will be read during evaluation."
            )


    # --------------------------------------------------------
    # ANSWER SHEET UPLOAD
    # --------------------------------------------------------

    st.markdown("""
    <div class="upload-card">

        <h3>
            📝 Step 2 · Upload Your Answer Sheet
        </h3>

        <p>
            Upload your handwritten answer sheet as a PDF
            or clear image. Make sure every page is visible,
            in the correct order and not blurred.
        </p>

    </div>
    """, unsafe_allow_html=True)


    uploaded_sheet = st.file_uploader(

        "Your Answer Sheet — PDF, PNG or JPG",

        type=[
            "pdf",
            "png",
            "jpg",
            "jpeg"
        ],

        key="answer_sheet_uploader",

        help="Upload your scanned answer sheet."

    )


    if uploaded_sheet is not None:

        st.success(
            f"Answer sheet ready: "
            f"{uploaded_sheet.name} · "
            f"{uploaded_sheet.size / 1024:.1f} KB"
        )

        if uploaded_sheet.type.startswith("image/"):

            st.image(
                uploaded_sheet.getvalue(),
                caption="Answer Sheet Preview",
                use_container_width=True
            )

        else:

            st.info(
                "Answer-sheet PDF selected. "
                "All PDF pages will be sent for evaluation."
            )


    # --------------------------------------------------------
    # EVALUATION SETTINGS
    # --------------------------------------------------------

    st.markdown("---")

    max_marks = st.selectbox(
        "Default Marks Per Question "
        "(used only when marks are not printed)",

        [
            2,
            5,
            8,
            10,
            15
        ],

        index=1
    )


    extra_instructions = st.text_area(

        "Additional Instructions (Optional)",

        placeholder="Example: Evaluate only Questions 1(a), 1(b) and 2(a)."

    )


    st.caption(
        "Supported formats: PDF, PNG, JPG and JPEG. "
        "Keep each file below 20 MB. "
        "For multi-page answer sheets, upload a single PDF."
    )


    # --------------------------------------------------------
    # EVALUATION BUTTON
    # --------------------------------------------------------

    evaluate_clicked = st.button(

        "🚀 Evaluate My Answer Paper",

        type="primary",

        use_container_width=True

    )


    if evaluate_clicked:

        if uploaded_question_paper is None:

            st.warning(
                "Please upload the question paper in Step 1."
            )

        elif uploaded_sheet is None:

            st.warning(
                "Please upload your answer sheet in Step 2."
            )

        elif not validate_upload(uploaded_question_paper):

            st.stop()

        elif not validate_upload(uploaded_sheet):

            st.stop()

        else:

            try:

                question_part = upload_to_gemini(
                    uploaded_question_paper
                )

                answer_part = upload_to_gemini(
                    uploaded_sheet
                )


                # STEP 1: READ QUESTION PAPER

                with st.spinner(
                    "Step 1 of 3 · Reading the question paper..."
                ):

                    extraction_prompt = """
Read the attached VTU question paper.

Transcribe every visible main question and
sub-question in order.

Preserve:
- Exact question numbers
- Question wording
- Section instructions
- Printed marks

Do not solve the questions.

If any text is unclear, write [unclear]
rather than guessing.

Return a clean structured transcription.
"""

                    q_response = client.models.generate_content(

                        model=GEMINI_MODEL,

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
                            "The AI could not read the question paper. "
                            "Please upload a clearer PDF or image."
                        )


                st.success(
                    "Question paper read successfully."
                )


                with st.expander(
                    "View Questions Identified From Your Paper",
                    expanded=True
                ):

                    st.markdown(
                        extracted_questions
                    )


                # STEP 2: TEXTBOOK RETRIEVAL

                with st.spinner(
                    "Step 2 of 3 · Finding relevant VTU textbook references..."
                ):

                    results, match_score = hybrid_retrieve(

                        extracted_questions[:5000],

                        model,

                        collection,

                        documents,

                        metadatas,

                        bm25,

                        top_k=8

                    )


                    if results:

                        context, sources = format_context(
                            results
                        )

                    else:

                        context = ""

                        sources = []


                if not results:

                    st.warning(
                        "No close textbook passages were retrieved. "
                        "The report can still assess visible answers "
                        "against the question paper, but textbook "
                        "verification will be limited."
                    )


                # STEP 3: ANSWER EVALUATION

                grading_prompt = f"""
You are an objective university examination practice evaluator.

Evaluate the attached student's handwritten answer sheet
against the transcribed question paper.

QUESTION PAPER TRANSCRIPTION:

{extracted_questions}


DEFAULT MARKS PER QUESTION WHEN THE PAPER
DOES NOT SHOW MARKS:

{max_marks}


ADDITIONAL INSTRUCTIONS:

{extra_instructions.strip() or "None"}


RELEVANT VTU TEXTBOOK EXTRACTS:

{context if context else "No relevant textbook extracts were retrieved. Do not claim that textbook verification was performed."}


The second attached file is the student's answer sheet.

Inspect the actual attachment.

Do not assume text that is not visible.


REPORT FORMAT:

1. Briefly state whether the uploaded pages are readable.

2. Provide question-wise evaluation.

For each question show:

- Question number
- Maximum marks
- Brief transcription of the student's answer
- Correct points present
- Missing or incorrect points
- Marks awarded
- Reason for deductions

3. If a question is unanswered or unreadable,
say so and do not award assumed marks.

4. Use printed marks from the question paper
whenever visible.

Use the default marks only if marks are absent
or unreadable.

5. Give total marks obtained and total possible
marks for the questions actually evaluated.

6. Show the percentage only when the denominator
is clear.

7. Give overall feedback and practical ways
to improve VTU exam answers.

8. Identify which comments are supported by
the supplied textbook extracts.

Do not invent textbook page citations.

Be fair and consistent.

Do not award marks for invisible content.

If handwriting is uncertain, explicitly say so.

This is an AI practice estimate,
not an official VTU result.
"""


                with st.spinner(
                    "Step 3 of 3 · Evaluating your answers..."
                ):

                    eval_response = client.models.generate_content(

                        model=GEMINI_MODEL,

                        contents=[
                            question_part,
                            answer_part,
                            grading_prompt
                        ],

                        config=types.GenerateContentConfig(

                            temperature=0.2,

                            max_output_tokens=7000

                        )

                    )


                    evaluation = (
                        eval_response.text or ""
                    ).strip()


                    if not evaluation:

                        raise RuntimeError(
                            "The AI returned an empty evaluation. "
                            "Please try again."
                        )


                # DISPLAY REPORT

                st.success(
                    "✅ Your Answer Paper Evaluation Is Ready!"
                )

                st.markdown("---")

                st.subheader(
                    "📊 Your Evaluation Report"
                )

                st.markdown(
                    evaluation
                )


                save_evaluation(
                    user["email"],
                    uploaded_question_paper.name,
                    "Evaluation completed"
                )


                if sources:

                    show_sources(sources)


                # DOWNLOAD REPORT

                st.download_button(

                    "⬇️ Download Evaluation Report",

                    data=evaluation,

                    file_name="VTU_Answer_Paper_Evaluation.txt",

                    mime="text/plain",

                    use_container_width=True

                )


            except Exception as exc:

                st.error(
                    f"Evaluation failed: {exc}"
                )

                st.info(
                    "Check your Gemini API key, configured model name, "
                    "internet connection and file readability. "
                    "If the PDF is very large, compress it or "
                    "split it into smaller PDFs."
                )


    # --------------------------------------------------------
    # EVALUATION HISTORY
    # --------------------------------------------------------

    st.markdown("---")

    st.subheader(
        "🗂️ Your Recent Evaluation Activity"
    )

    history = get_history(
        user["email"]
    )

    if history:

        for question_name, score, created in history:

            st.caption(
                f"{created} · {question_name} · {score}"
            )

    else:

        st.caption(
            "Your evaluation history will appear here "
            "after your first evaluation."
        )


# ============================================================
# 18. GENERATE PDF NOTES
# ============================================================

elif page == "Generate PDF Notes":

    st.header(
        "📄 Interactive Q&A Study Notes & PDF Builder"
    )

    st.caption(
        "Add questions one by one, choose marks, "
        "generate textbook-grounded answers and "
        "download a combined PDF."
    )

    if "pdf_questions" not in st.session_state:

        st.session_state.pdf_questions = []


    with st.form(
        "add_question_form",
        clear_on_submit=True
    ):

        col1, col2 = st.columns(
            [3, 1]
        )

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

                st.session_state.pdf_questions.append({
                    "question": new_q.strip(),
                    "marks": new_marks
                })

                st.success(
                    f"Added question {len(st.session_state.pdf_questions)}."
                )

            else:

                st.warning(
                    "Please type a question."
                )


    if st.session_state.pdf_questions:

        st.subheader(
            f"📋 Added Questions ({len(st.session_state.pdf_questions)})"
        )

        for idx, item in enumerate(
            st.session_state.pdf_questions,
            1
        ):

            c1, c2 = st.columns(
                [5, 1]
            )

            c1.markdown(
                f"**Q{idx}.** {item['question']} — `{item['marks']}`"
            )

            if c2.button(
                "Remove",
                key=f"remove_{idx}"
            ):

                st.session_state.pdf_questions.pop(idx-1)

                st.rerun()


        c1, c2 = st.columns(
            [2, 1]
        )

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
                    f"Generating {idx}/{len(st.session_state.pdf_questions)}: {q}"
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
                        "No answer found in uploaded textbooks."
                    )

                else:

                    context, sources = format_context(
                        results
                    )

                    depth = {

                        "2 Marks":
                        "Give a concise definition and 2-3 points (about 60-80 words).",

                        "5 Marks":
                        "Give an introduction and 5 explained points (about 180-250 words).",

                        "8 Marks":
                        "Give detailed subheadings and 7-8 explained points (about 350-450 words).",

                        "10 Marks":
                        "Give a comprehensive answer with 8-10 points and conclusion (about 500-650 words)."

                    }[m]


                    prompt = f"""
Write a VTU exam answer for {m}.

{depth}

Use the retrieved textbook context.

Address every part of the question.

Cite book and page.

If context is unrelated, say no answer was found.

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

            full_notes = "\n\n---\n\n".join(
                sections
            )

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
# 19. TEXTBOOK MANAGEMENT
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

    all_metas = all_meta_data.get(
        "metadatas"
    ) or []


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


                        for page_idx, pdf_page in enumerate(
                            pdf_doc
                        ):

                            page_text = pdf_page.get_text(
                                "text"
                            )

                            if not page_text.strip():

                                continue


                            start = 0

                            while start < len(page_text):

                                piece = page_text[
                                    start:start+chunk_size
                                ].strip()

                                if piece:

                                    cid = hashlib.sha256(
                                        f"{book_title}_{page_idx+1}_{piece}".encode()
                                    ).hexdigest()

                                    texts.append(piece)

                                    metas.append({

                                        "book": book_title,

                                        "subject": subject_title,

                                        "page": page_idx+1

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

                                    ids=ids[start:start+64],

                                    documents=texts[start:start+64],

                                    embeddings=vectors[start:start+64],

                                    metadatas=metas[start:start+64]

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
                        f"Deleted {selected}: {deleted} chunks."
                    )

                    time.sleep(1)

                    st.rerun()


                except Exception as exc:

                    st.error(
                        f"Delete failed: {exc}"
                    )
