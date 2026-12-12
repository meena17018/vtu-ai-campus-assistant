import os
import re
import time
import hashlib
import sqlite3
import zipfile
import hmac
import fitz
import streamlit as st
import chromadb
import json
import shutil

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from google import genai
from google.genai import types


# =========================================================
# 1. STREAMLIT CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="VTU Campus Knowledge Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. LOGIN DATABASE
# =========================================================

AUTH_DB = "vtu_users.db"


def init_auth_db():

    conn = sqlite3.connect(AUTH_DB)

    try:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS activity_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                email TEXT NOT NULL,
                activity_type TEXT NOT NULL,
                page TEXT,
                details TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()

    finally:
        conn.close()


def hash_password(password):

    salt = b"vtu_campus_assistant_salt"

    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        310000
    )

    return hashed.hex()


def register_user(username, email, password):

    conn = sqlite3.connect(AUTH_DB)

    try:

        conn.execute(
            """
            INSERT INTO users (username, email, password)
            VALUES (?, ?, ?)
            """,
            (
                username.strip(),
                email.strip().lower(),
                hash_password(password)
            )
        )

        conn.commit()

        return True, "Account created successfully!"

    except sqlite3.IntegrityError:

        return False, "Username or email already exists."

    except Exception as e:

        return False, str(e)

    finally:
        conn.close()


def authenticate_user(username, password):

    conn = sqlite3.connect(AUTH_DB)

    try:

        login_value = username.strip()

        result = conn.execute(
            """
            SELECT password
            FROM users
            WHERE username = ? OR LOWER(email) = LOWER(?)
            """,
            (login_value, login_value)
        ).fetchone()

        if result is None:
            return False

        stored_password = result[0]
        entered_password = hash_password(password)

        return hmac.compare_digest(
            stored_password,
            entered_password
        )

    except sqlite3.Error as e:

        st.error(f"Database error: {e}")

        return False

    finally:
        conn.close()


# =========================================================
# 3. USER ACCOUNT AND HISTORY FUNCTIONS
# =========================================================

# =========================================================
# HISTORY MANAGEMENT FUNCTIONS
# =========================================================

def get_user_email(login_value):

    conn = sqlite3.connect(AUTH_DB)

    try:
        result = conn.execute(
            """
            SELECT email
            FROM users
            WHERE username = ? OR LOWER(email) = LOWER(?)
            """,
            (login_value.strip(), login_value.strip())
        ).fetchone()

        return result[0].strip().lower() if result else ""

    finally:
        conn.close()


def log_activity(activity_type, details="", page=""):

    username = st.session_state.get("username", "")
    email = st.session_state.get("user_email", "")

    if not username or not email:
        return

    conn = sqlite3.connect(AUTH_DB)

    try:
        conn.execute(
            """
            INSERT INTO activity_history
            (username, email, activity_type, page, details)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                username,
                email.lower(),
                activity_type,
                page,
                str(details)
            )
        )

        conn.commit()

    finally:
        conn.close()

    # =========================================================
# HISTORY FUNCTIONS
# =========================================================

    # =========================================================
# GET COMPLETE USER ACTIVITY HISTORY
# =========================================================

def get_activity_history(username=None):

    if username is None:
        username = st.session_state.get("username")

    if not username:
        return []

    conn = sqlite3.connect(AUTH_DB)
    conn.row_factory = sqlite3.Row

    try:

        cursor = conn.cursor()

        # Get actual database columns
        cursor.execute("PRAGMA table_info(activity_history)")

        columns = [
            row["name"]
            for row in cursor.fetchall()
        ]

        if not columns:
            st.warning("Activity history table does not exist.")
            return []

        # Identify account column
        user_column = next(
            (
                col for col in ["username", "user_email", "email"]
                if col in columns
            ),
            None
        )

        if user_column is None:
            st.error(
                f"Account column not found. Available columns: {columns}"
            )
            return []

        # Identify history columns
        id_column = next(
            (col for col in ["id", "activity_id"] if col in columns),
            None
        )

        activity_column = next(
            (col for col in ["activity", "action", "activity_type"] if col in columns),
            None
        )

        details_column = next(
            (col for col in ["details", "description", "content"] if col in columns),
            None
        )

        page_column = next(
            (col for col in ["page", "page_name"] if col in columns),
            None
        )

        timestamp_column = next(
            (col for col in ["timestamp", "created_at", "date"] if col in columns),
            None
        )

        if not id_column or not activity_column:
            st.error(
                f"Required columns missing. Available columns: {columns}"
            )
            return []

        # Prepare selected columns
        selected_columns = [
            id_column,
            activity_column,
            details_column,
            page_column,
            timestamp_column
        ]

        aliases = [
            "id",
            "activity",
            "details",
            "page",
            "timestamp"
        ]

        query_columns = []

        for column, alias in zip(selected_columns, aliases):

            if column:
                query_columns.append(
                    f'"{column}" AS "{alias}"'
                )

            else:
                query_columns.append(
                    f'NULL AS "{alias}"'
                )

        # Build SQL query
        query = f"""
            SELECT {", ".join(query_columns)}
            FROM activity_history
            WHERE LOWER("{user_column}") = LOWER(?)
            ORDER BY "{id_column}" DESC
        """

        cursor.execute(query, (username,))

        rows = cursor.fetchall()

        return [
            dict(row)
            for row in rows
        ]

    except sqlite3.Error as e:

        st.error(f"History database error: {e}")
        return []

    finally:

        conn.close()

# =========================================================
# GET A SINGLE HISTORY RECORD
# =========================================================

def get_activity_by_id(activity_id):

    try:

        # Retrieve the logged-in user's history
        history = get_activity_history()

        if not history:
            return None

        # Find the requested record
        for record in history:

            if str(record.get("id")) == str(activity_id):
                return record

        return None

    except Exception as e:

        st.error(f"Unable to retrieve history: {e}")
        return None

# =========================================================
# 4. LOGIN PAGE DESIGN
# =========================================================

def login_page():

    st.markdown("""
    <style>

    .stApp {
        background: linear-gradient(
            135deg,
            #080d20,
            #111a38,
            #241443
        );
    }

    .login-heading {
        font-size: 38px;
        font-weight: 800;
        color: #ffffff;
        text-align: center;
        margin-top: 65px;
        line-height: 1.5;
    }

    .login-heading span {
        background: linear-gradient(
            90deg,
            #a78bfa,
            #38bdf8
        );
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .login-subtitle {
        text-align: center;
        color: #cbd5e1;
        font-size: 16px;
        line-height: 1.8;
        margin: 25px 0;
    }

    .feature-box {
        background: rgba(255,255,255,0.07);
        border: 1px solid rgba(255,255,255,0.12);
        padding: 16px;
        border-radius: 12px;
        margin: 13px 0;
        color: white;
        font-size: 15px;
    }

    .login-footer {
        text-align: center;
        color: #94a3b8;
        font-size: 11px;
        margin-top: 40px;
        letter-spacing: 2px;
    }

    </style>
    """, unsafe_allow_html=True)

    left, right = st.columns(
        [1.2, 1],
        gap="large"
    )

    with left:

        st.markdown("""
        <div class="login-heading">
            🎓 VTU Campus<br>
            <span>Knowledge Assistant</span>
        </div>

        <div class="login-subtitle">
            Your intelligent academic companion.
            <br><br>
            Learn smarter, prepare better and excel
            in your VTU examinations with
            textbook-grounded AI assistance.
        </div>

        <div class="feature-box">
            📚 &nbsp; Ask doubts using VTU textbooks
        </div>

        <div class="feature-box">
            ✨ &nbsp; Generate exam-ready answers
        </div>

        <div class="feature-box">
            📝 &nbsp; Evaluate handwritten answer papers
        </div>

        <div class="feature-box">
            📄 &nbsp; Generate personalized PDF notes
        </div>

        <div class="login-footer">
            YOUR ACCOUNT · YOUR LEARNING · YOUR PROGRESS
        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown("<br><br>", unsafe_allow_html=True)

        st.markdown("## 🔐 Welcome Back")

        st.caption(
            "Sign in to continue your learning journey."
        )

        login_tab, signup_tab = st.tabs(
            ["Login", "Create Account"]
        )

        # -------------------------------------------------
        # LOGIN FORM
        # -------------------------------------------------

        with login_tab:

            with st.form("vtu_login_form"):

                username = st.text_input(
                    "Username or Email",
                    placeholder="Enter your username or email"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password"
                )

                submitted = st.form_submit_button(
                    "Sign In →",
                    use_container_width=True,
                    type="primary"
                )

                if submitted:

                    if not username.strip() or not password:

                        st.warning(
                            "Please enter your username and password."
                        )

                    elif authenticate_user(username, password):

                        user_email = get_user_email(username)

                        if not user_email:

                            st.error(
                                "Unable to identify your account email."
                            )

                        else:

                            st.session_state.authenticated = True

                            st.session_state.username = (
                                username.strip()
                            )

                            st.session_state.user_email = user_email

                            st.success("Login successful!")

                            st.rerun()

                    else:

                        st.error(
                            "Invalid username or password."
                        )

        # -------------------------------------------------
        # SIGNUP FORM
        # -------------------------------------------------

        with signup_tab:

            with st.form("vtu_signup_form"):

                new_username = st.text_input(
                    "Choose Username",
                    placeholder="Create a username"
                )

                new_email = st.text_input(
                    "Email Address",
                    placeholder="Enter your email"
                )

                new_password = st.text_input(
                    "Create Password",
                    type="password",
                    placeholder="Minimum 8 characters"
                )

                confirm_password = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Re-enter your password"
                )

                submitted = st.form_submit_button(
                    "Create My Account →",
                    use_container_width=True,
                    type="primary"
                )

                if submitted:

                    if (
                        not new_username.strip()
                        or not new_email.strip()
                        or not new_password
                        or not confirm_password
                    ):

                        st.warning(
                            "Please fill in all the fields."
                        )

                    elif len(new_password) < 8:

                        st.warning(
                            "Password must contain at least 8 characters."
                        )

                    elif new_password != confirm_password:

                        st.error(
                            "Passwords do not match."
                        )

                    elif not re.fullmatch(
                        r"[^@\s]+@[^@\s]+\.[^@\s]+",
                        new_email.strip()
                    ):

                        st.error(
                            "Please enter a valid email address."
                        )

                    else:

                        success, message = register_user(
                            new_username.strip(),
                            new_email.strip(),
                            new_password
                        )

                        if success:

                            st.success(
                                message + " You can now log in."
                            )

                        else:

                            st.error(message)

        st.markdown("---")

        st.caption(
            "🔒 Secure access · Personalized learning · Academic excellence"
        )


# =========================================================
# 5. AUTHENTICATION INITIALIZATION
# =========================================================

init_auth_db()

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "user_email" not in st.session_state:
    st.session_state.user_email = ""

if "previous_page" not in st.session_state:
    st.session_state.previous_page = ""

if (
    st.session_state.get("authenticated", False)
    and not st.session_state.get("user_email")
):

    st.session_state.user_email = get_user_email(
        st.session_state.username
    )

if not st.session_state.authenticated:

    login_page()

    st.stop()


# =========================================================
# 6. CURRENT USER INFORMATION
# =========================================================

CURRENT_USERNAME = st.session_state.username

CURRENT_USER_EMAIL = (
    st.session_state.user_email.strip().lower()
)

if not CURRENT_USER_EMAIL:

    st.error(
        "Your account email could not be identified. "
        "Please log in again."
    )

    st.session_state.authenticated = False
    st.session_state.username = ""
    st.session_state.user_email = ""

    st.stop()


# =========================================================
# 7. GEMINI API KEY
# =========================================================

def get_gemini_api_key():

    key = os.environ.get("GEMINI_API_KEY", "")

    if not key:

        try:
            key = st.secrets.get("GEMINI_API_KEY", "")

        except Exception:
            key = ""

    return key


API_KEY = get_gemini_api_key()

GEMINI_MODEL = "gemini-3.5-flash-lite"

if not API_KEY:

    st.error(
        "Gemini API key is missing. Add GEMINI_API_KEY "
        "to your Streamlit secrets or environment variables."
    )

    st.stop()


# =========================================================
# 8. USER-SPECIFIC VECTOR DATABASE
# =========================================================

VECTOR_DB_DIR = "/tmp/vtu_campus_vector_db"


def get_user_collection_name(user_email):

    normalized_email = user_email.strip().lower()

    if not normalized_email:

        raise ValueError(
            "Logged-in account email is missing."
        )

    user_hash = hashlib.sha256(
        normalized_email.encode("utf-8")
    ).hexdigest()[:20]

    return f"vtu_user_{user_hash}"


def prepare_vector_database():

    os.makedirs(
        VECTOR_DB_DIR,
        exist_ok=True
    )

    database_file = os.path.join(
        VECTOR_DB_DIR,
        "chroma.sqlite3"
    )

    if os.path.exists(database_file):
        return VECTOR_DB_DIR

    # Restore from ZIP if available.

    if os.path.exists("vector_db.zip"):

        extract_dir = "/tmp/vtu_vector_db_extract"

        os.makedirs(
            extract_dir,
            exist_ok=True
        )

        with zipfile.ZipFile(
            "vector_db.zip",
            "r"
        ) as zf:

            zf.extractall(extract_dir)

        source_dir = None

        for root, dirs, files in os.walk(extract_dir):

            if "chroma.sqlite3" in files:

                source_dir = root
                break

        if source_dir:

            shutil.copytree(
                source_dir,
                VECTOR_DB_DIR,
                dirs_exist_ok=True
            )

            return VECTOR_DB_DIR

    # Restore from repository folder if available.

    source_dir = "./vector_db"

    if os.path.exists(
        os.path.join(
            source_dir,
            "chroma.sqlite3"
        )
    ):

        shutil.copytree(
            source_dir,
            VECTOR_DB_DIR,
            dirs_exist_ok=True
        )

    return VECTOR_DB_DIR


# =========================================================
# 9. CACHED EMBEDDING MODEL
# =========================================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


# =========================================================
# 10. USER-SPECIFIC RAG SYSTEM
# =========================================================

@st.cache_resource
def load_system(api_key, user_email):

    db_path = prepare_vector_database()

    model = load_embedding_model()

    db = chromadb.PersistentClient(
        path=db_path
    )

    collection_name = get_user_collection_name(
        user_email
    )

    # Every registered account receives a separate collection.

    collection = db.get_or_create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine"
        }
    )

    data = collection.get(
        include=[
            "documents",
            "metadatas"
        ]
    )

    documents = data["documents"] or []

    metadatas = data["metadatas"] or []

    tokenized = [
        re.findall(r"\w+", d.lower())
        for d in documents
    ] if documents else []

    bm25 = (
        BM25Okapi(tokenized)
        if tokenized
        else None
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


# =========================================================
# 11. LOAD CURRENT USER'S RAG SYSTEM
# =========================================================

with st.spinner(
    "Loading your VTU Knowledge Assistant..."
):

    try:

        (
            model,
            collection,
            documents,
            metadatas,
            bm25,
            client
        ) = load_system(
            API_KEY,
            CURRENT_USER_EMAIL
        )

    except Exception as e:

        st.error(
            f"Unable to load RAG system: {e}"
        )

        st.stop()


# =========================================================
# 12. TEXTBOOK RETRIEVAL
# =========================================================

STOPWORDS = {
    "what", "is", "are", "the", "a", "an", "of", "in", "to",
    "for", "and", "or", "explain", "define", "describe", "discuss",
    "write", "note", "on", "with", "between", "difference",
    "short", "notes", "vtu", "question", "how", "why"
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
        for q in re.split(
            r"[?.]|\band\b",
            query
        )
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
            query_embeddings=[
                vector.tolist()
            ],
            n_results=min(
                4,
                collection.count()
            ),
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

                    meta = semantic["metadatas"][0][i]

                    combined[doc[:120]] = {
                        "text": doc,
                        "metadata": meta
                    }

    # BM25 keyword retrieval.

    if bm25 is not None and documents:

        q_tokens = [
            w
            for w in re.findall(
                r"\w+",
                query.lower()
            )
            if (
                w not in STOPWORDS
                and len(w) > 2
            )
        ]

        if q_tokens:

            scores = bm25.get_scores(q_tokens)

            ranked = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True
            )[:3]

            for idx in ranked:

                if scores[idx] > 2.5:

                    doc = documents[idx]

                    combined[doc[:120]] = {
                        "text": doc,
                        "metadata": metadatas[idx]
                    }

    best_similarity = max(
        0.0,
        round(
            (1.0 - best_distance) * 100,
            1
        )
    )

    if not combined:
        return [], best_similarity

    return (
        list(combined.values())[:top_k],
        best_similarity
    )


def format_context(results):

    context = ""

    sources = []

    for i, item in enumerate(
        results,
        1
    ):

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
            (
                book,
                subject,
                page,
                doc
            )
        )

    return context, sources


# =========================================================
# 13. GEMINI ANSWER GENERATION
# =========================================================

def generate_gemini_with_retry(
    client,
    contents,
    max_output_tokens=3000
):

    last_error = None

    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    max_output_tokens=max_output_tokens
                )
            )

            if response and response.text:
                return response

            raise Exception(
                "Gemini returned an empty response."
            )

        except Exception as e:

            last_error = e

            error_text = str(e)

            retryable = any(
                code in error_text
                for code in [
                    "503",
                    "429",
                    "500",
                    "502",
                    "504",
                    "408"
                ]
            )

            if not retryable:
                raise

            if attempt < 2:
                time.sleep(1.5)

    raise Exception(
        f"Gemini failed after 3 attempts: {last_error}"
    )


def generate_synthesized_answer(
    client,
    prompt,
    retrieved_sources
):

    try:

        response = generate_gemini_with_retry(
            client,
            prompt,
            max_output_tokens=2500
        )

        return response.text

    except Exception as e:

        st.error(
            f"AI Answer Generation Error: {e}"
        )

        return (
            "The AI service is temporarily unavailable. "
            "Your textbook passages were retrieved successfully."
        )


# =========================================================
# 14. PDF GENERATOR
# =========================================================

def build_qa_pdf(
    topic,
    marks_label,
    qa_markdown
):

    clean_lines = [
        "VTU CAMPUS KNOWLEDGE ASSISTANT - EXAM STUDY NOTES",
        f"TOPIC: {topic.upper()}",
        f"WEIGHTAGE: {marks_label.upper()}",
        "=" * 64,
        ""
    ]

    for raw_line in qa_markdown.splitlines():

        line = re.sub(
            r"[#*>`]",
            "",
            raw_line
        ).strip()

        line = line.encode(
            "latin-1",
            "replace"
        ).decode("latin-1")

        while len(line) > 84:

            split_at = line.rfind(
                " ",
                0,
                84
            )

            if split_at == -1:
                split_at = 84

            clean_lines.append(
                line[:split_at]
            )

            line = line[split_at:].strip()

        clean_lines.append(line)

    pages = [
        clean_lines[i:i + 44]
        for i in range(
            0,
            max(1, len(clean_lines)),
            44
        )
    ]

    kids_refs = " ".join(
        [
            f"{4 + i * 2} 0 R"
            for i in range(len(pages))
        ]
    )

    objects = [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",

        f"2 0 obj\n<< /Type /Pages /Kids [{kids_refs}] "
        f"/Count {len(pages)} >>\nendobj\n",

        "3 0 obj\n<< /Type /Font /Subtype /Type1 "
        "/BaseFont /Helvetica >>\nendobj\n"
    ]

    for i, page_lines in enumerate(pages):

        page_obj_num = 4 + i * 2

        content_obj_num = 5 + i * 2

        stream_cmds = [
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

            stream_cmds.append(
                f"({escaped}) Tj"
            )

            stream_cmds.append("T*")

        stream_cmds.append("ET")

        stream_data = "\n".join(stream_cmds)

        objects.append(
            f"{page_obj_num} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {content_obj_num} 0 R >>\n"
            f"endobj\n"
        )

        objects.append(
            f"{content_obj_num} 0 obj\n"
            f"<< /Length {len(stream_data)} >>\n"
            f"stream\n{stream_data}\nendstream\nendobj\n"
        )

    pdf_bytes = bytearray(
        b"%PDF-1.4\n"
    )

    offsets = [0]

    for obj in objects:

        offsets.append(
            len(pdf_bytes)
        )

        pdf_bytes.extend(
            obj.encode("latin-1")
        )

    xref_offset = len(pdf_bytes)

    pdf_bytes.extend(
        f"xref\n0 {len(objects) + 1}\n".encode("latin-1")
    )

    pdf_bytes.extend(
        b"0000000000 65535 f \n"
    )

    for off in offsets[1:]:

        pdf_bytes.extend(
            f"{off:010d} 00000 n \n".encode("latin-1")
        )

    pdf_bytes.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF".encode("latin-1")
    )

    return bytes(pdf_bytes)


# =========================================================
# 15. EXTRACT QUESTIONS FROM PDF
# =========================================================

def extract_questions_from_pdf(
    client,
    uploaded_pdf
):

    pdf_bytes = uploaded_pdf.getvalue()

    prompt = """
You are an expert VTU examination question paper reader.

Read the uploaded question paper carefully.

Extract ALL actual questions, including:
- Main questions
- Subquestions (a), (b), (c)
- Questions containing internal choices

Instructions:
1. Preserve the original question wording.
2. Do not skip any question.
3. Do not include instructions, page numbers or headings.
4. Do not invent questions.
5. Return ONLY valid JSON.

Required format:

[
    {
        "question": "Complete question text",
        "marks": 5
    },
    {
        "question": "Another question",
        "marks": 10
    }
]

If marks are not clearly mentioned, use 5.
"""

    contents = [
        types.Part.from_bytes(
            data=pdf_bytes,
            mime_type="application/pdf"
        ),
        prompt
    ]

    response = generate_gemini_with_retry(
        client,
        contents,
        max_output_tokens=5000
    )

    raw_text = response.text.strip()

    raw_text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw_text
    )

    questions = json.loads(raw_text)

    if not isinstance(questions, list):
        raise ValueError(
            "Invalid question extraction format."
        )

    return questions


# =========================================================
# 16. MAIN WEBSITE DESIGN
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #f8fafc;
}

section[data-testid="stSidebar"] {
    background-color: #111c32;
}

section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

div[data-testid="stMetric"] {
    background: #14213b;
    border: 1px solid #263858;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stTextArea"] textarea,
div[data-testid="stTextInput"] input {
    background-color: #14213b;
    color: white;
}

div[data-testid="stFileUploader"] {
    background: #14213b;
    border: 1px dashed #64748b;
    border-radius: 12px;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 17. MAIN HEADER
# =========================================================

header_col1, header_col2 = st.columns([5, 1])

with header_col1:

    st.title(
        "🎓 VTU Campus Knowledge Assistant"
    )

    st.caption(
        "Your personalized AI academic companion powered by "
        "VTU textbook-grounded Retrieval-Augmented Generation."
    )

with header_col2:

    st.markdown(
        f"**👤 {st.session_state.username}**"
    )

    if st.button("Logout", use_container_width=True):

    

        st.session_state.authenticated = False

        st.session_state.username = ""

        st.session_state.user_email = ""

        st.session_state.previous_page = ""

        st.rerun()


# =========================================================
# 18. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🧭 Navigation")

page = st.sidebar.radio(
    "Choose a feature",
    [
        "Ask Your Doubt",
        "Generate Exam Answers",
        "Answer Paper Evaluation",
        "Generate PDF Notes",
        "Textbook Management",
        "History"
    ]
)


if st.session_state.get("previous_page") != page:

    log_activity(
        "Navigation",
        f"Visited {page}",
        page
    )

    st.session_state.previous_page = page


st.sidebar.markdown("---")

st.sidebar.success(
    f"🟢 Your Vector DB Online ({collection.count()} Chunks)"
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "VTU Campus Knowledge Assistant\n\n"
    "Learn smarter. Prepare better."
)


# =========================================================
# 19. ASK YOUR DOUBT
# =========================================================
# =========================================================
# ASK YOUR DOUBT
# =========================================================

if page == "Ask Your Doubt":

    st.header(
        "💬 Ask Your Academic Doubt"
    )

    question = st.text_area(
        "Enter your VTU question:",
        placeholder=(
            "e.g., Define Artificial Intelligence or "
            "Explain Software Project Management."
        ),
        key="academic_question"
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

                # -----------------------------------------
                # STEP 1: RETRIEVE TEXTBOOK PASSAGES
                # -----------------------------------------

                results, match_score = hybrid_retrieve(
                    question,
                    model,
                    collection,
                    documents,
                    metadatas,
                    bm25,
                    top_k=6
                )

                if not results:

                    st.error(
                        f"No answer found in the uploaded textbooks. "
                        f"Top Match Score: {match_score}%"
                    )

                    st.info(
                        "Upload the relevant textbook in Textbook Management."
                    )

                else:

                    # -----------------------------------------
                    # STEP 2: FORMAT TEXTBOOK CONTEXT
                    # -----------------------------------------

                    context, sources = format_context(results)

                    # -----------------------------------------
                    # STEP 3: PREPARE GEMINI PROMPT
                    # -----------------------------------------

                    prompt = f"""
You are an intelligent AI academic tutor helping VTU engineering students
understand their subjects and prepare for university examinations.

YOUR TASK:
Read and understand the supplied VTU textbook passages carefully.
Then explain the answer in your own words using clear, simple,
student-friendly language.

IMPORTANT:
Do NOT simply copy and paste textbook paragraphs.
Do NOT just summarize the retrieved passages.
Understand the concepts and teach them to the student.

STRICT TEXTBOOK GROUNDING:
1. Use the supplied textbook passages as your primary and only factual source.
2. Preserve important technical terms, definitions and terminology.
3. Explain difficult concepts using simpler language.
4. Do not introduce unsupported facts or concepts.
5. Do not invent examples, definitions or textbook references.
6. If the supplied passages do not contain enough information,
   clearly mention which part cannot be answered from the available material.
7. Include the relevant book title and page references.

ANSWER STYLE:
Write like a knowledgeable professor explaining a topic to a student.

Use this structure wherever appropriate:

# Answer

## 1. Introduction
Introduce the concept in simple language.

## 2. Definition
Give the textbook-based definition and explain it in simpler words.

## 3. Detailed Explanation
Explain the concept step by step.
Use numbered points and meaningful subheadings.
Explain WHY and HOW wherever the textbook supports it.

## 4. Important Points
Highlight the important technical concepts that students should remember.

## 5. Example
Give an example only if it is supported by the textbook context.
Otherwise, explain the concept without inventing an example.

## 6. Quick Revision
Provide a short summary of the most important points.

## 7. Textbook References
Mention the book title and relevant page numbers.

WRITING REQUIREMENTS:
- Use natural, fluent English.
- Make the explanation easy for a 5th-semester CSE student to understand.
- Avoid unnecessarily complicated sentences.
- Avoid repeating the same information.
- Do not make the answer excessively short.
- Give enough detail to understand the concept properly.
- Use bullet points for lists.
- Use paragraphs for conceptual explanations.
- Use tables for comparisons when appropriate.

TEXTBOOK MATERIAL:
{context}

STUDENT'S QUESTION:
{question}

Now carefully understand the textbook material and generate
a complete, accurate and student-friendly explanation.
"""

                    # -----------------------------------------
                    # STEP 4: GENERATE AI ANSWER
                    # -----------------------------------------

                    synth_answer = generate_synthesized_answer(
                        client,
                        prompt,
                        sources
                    )

                    # -----------------------------------------
                    # STEP 5: VALIDATE GENERATED ANSWER
                    # -----------------------------------------

                    if not synth_answer or not str(synth_answer).strip():

                        st.error(
                            "The AI could not generate an answer. "
                            "Please try again."
                        )

                    else:

                        synth_answer = str(synth_answer)

                        # -----------------------------------------
                        # STEP 6: SAVE COMPLETE HISTORY
                        # -----------------------------------------

                        log_activity(
                            "Question Answered",
                            f"""
QUESTION:
{question}

GENERATED AI ANSWER:
{synth_answer}

TEXTBOOK MATCH SCORE:
{match_score}%

TEXTBOOK SOURCES:
{chr(10).join(
    [
        f"{book} | {subj} | Page {pg}"
        for book, subj, pg, doc in sources
    ]
)}
""",
                            "Ask Your Doubt"
                        )

                        # -----------------------------------------
                        # STEP 7: DISPLAY SUCCESS MESSAGE
                        # -----------------------------------------

                        st.success(
                            f"📚 Textbook retrieval completed. "
                            f"Match Score: {match_score}%"
                        )

                        # -----------------------------------------
                        # STEP 8: DISPLAY DUAL ANSWERS
                        # -----------------------------------------

                        left_col, right_col = st.columns(
                            2,
                            gap="large"
                        )

                        with left_col:

                            st.subheader(
                                "📚 Exact Textbook Answer"
                            )

                            st.caption(
                                "Retrieved passages from uploaded VTU textbooks."
                            )

                            for idx, (
                                book,
                                subj,
                                pg,
                                doc
                            ) in enumerate(
                                sources,
                                1
                            ):

                                with st.container(border=True):

                                    st.markdown(
                                        f"**Source {idx} — {book}**"
                                    )

                                    st.caption(
                                        f"{subj} | Page {pg}"
                                    )

                                    st.write(
                                        doc.strip()
                                    )

                        with right_col:

                            st.subheader(
                                "🤖 AI-Synthesized Answer"
                            )

                            st.caption(
                                "Structured explanation based on retrieved material."
                            )

                            with st.container(border=True):

                                st.markdown(
                                    synth_answer
                                )

                        # -----------------------------------------
                        # STEP 9: DISPLAY MATCH SCORE
                        # -----------------------------------------

                        st.divider()

                        st.metric(
                            "📊 Textbook Match Score",
                            f"{match_score}%"
                        )


# =========================================================
# 20. GENERATE EXAM ANSWERS
# =========================================================

elif page == "Generate Exam Answers":

    st.header("📝 Generate VTU Exam Answers")

    exam_q = st.text_input(
        "Enter Exam Question:",
        placeholder="e.g., Explain the seven principles of Software Engineering."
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
        "Generate Exam-Ready Answer",
        type="primary"
    ):

        if not exam_q.strip():

            st.warning("Please enter an exam question.")

        else:

            with st.spinner("Retrieving textbook content and generating your VTU answer..."):

                # STEP 1: Retrieve relevant textbook content
                results, match_score = hybrid_retrieve(
                    exam_q,
                    model,
                    collection,
                    documents,
                    metadatas,
                    bm25,
                    top_k=6
                )

                if not results:

                    st.error(
                        "No relevant answer found in the uploaded textbooks. "
                        "Please try another question or upload the relevant textbook."
                    )

                else:

                    # STEP 2: Prepare textbook context
                    context, sources = format_context(results)

                    # STEP 3: Prepare the exam answer prompt
                    prompt = f"""
You are an expert VTU professor.

Prepare a high-quality {marks} examination answer.

IMPORTANT INSTRUCTIONS:

- Use ONLY the provided VTU textbook context.
- Follow textbook terminology.
- Include a suitable definition.
- Use clear headings and subheadings.
- Explain important points in a structured manner.
- Match the answer length to {marks}.
- Include relevant examples only when supported by the context.
- Mention textbook references and page numbers.
- Do not invent unsupported information.
- Make the answer suitable for writing in a VTU university examination.

TEXTBOOK CONTEXT:
{context}

QUESTION ({marks}):
{exam_q}

Generate the complete examination-ready answer.
"""

                    # STEP 4: Generate the answer
                    answer = generate_synthesized_answer(
                        client,
                        prompt,
                        sources
                    )

                    # STEP 5: Validate the generated answer
                    if not answer or not str(answer).strip():

                        st.error(
                            "Unable to generate the exam answer. "
                            "Please try again."
                        )

                    else:

                        answer = str(answer)

                        # STEP 6: Save the complete question and answer in History
                        log_activity(
                            "Exam Answer Generated",
                            f"""
QUESTION:
{exam_q}

MARKS:
{marks}

GENERATED ANSWER:
{answer}

TEXTBOOK MATCH SCORE:
{match_score}%
""",
                            "Generate Exam Answers"
                        )

                        # STEP 7: Display the result
                        st.success(
                            f"✅ Exam Answer Generated Successfully | "
                            f"Textbook Match Score: {match_score}%"
                        )

                        st.markdown("---")

                        st.subheader("📖 Your Exam-Ready Answer")

                        st.markdown(answer)

                        st.markdown("---")

                        st.subheader("📚 Textbook References")

                        for book, subject, page, doc in sources:

                            st.write(
                                f"**Book:** {book}  \n"
                                f"**Subject:** {subject}  \n"
                                f"**Page:** {page}"
                            )

                            st.markdown("---")
# =========================================================
# 21. ANSWER PAPER EVALUATION
# =========================================================

elif page == "Answer Paper Evaluation":

    st.header(
        "✅ AI Answer Paper Evaluation"
    )

    st.caption(
        "Upload your question paper and handwritten answer sheet. "
        "The AI will read the documents and evaluate your answers "
        "using the indexed VTU textbooks."
    )

    st.markdown("---")

    st.subheader(
        "📄 Step 1: Upload Question Paper"
    )

    question_paper = st.file_uploader(
        "Upload Question Paper (PDF, PNG, JPG, JPEG):",
        type=[
            "pdf",
            "png",
            "jpg",
            "jpeg"
        ],
        key="question_paper_upload"
    )

    if question_paper is not None:

        st.success(
            f"Question paper uploaded: {question_paper.name}"
        )

        if question_paper.type.startswith("image"):

            st.image(
                question_paper,
                caption="Uploaded Question Paper",
                use_container_width=True
            )

    st.markdown("---")

    st.subheader(
        "📝 Step 2: Upload Your Handwritten Answer Sheet"
    )

    answer_sheet = st.file_uploader(
        "Upload Handwritten Answer Sheet (PDF, PNG, JPG, JPEG):",
        type=[
            "pdf",
            "png",
            "jpg",
            "jpeg"
        ],
        key="answer_sheet_upload"
    )

    if answer_sheet is not None:

        st.success(
            f"Answer sheet uploaded: {answer_sheet.name}"
        )

        if answer_sheet.type.startswith("image"):

            st.image(
                answer_sheet,
                caption="Uploaded Handwritten Answer Sheet",
                use_container_width=True
            )

    st.markdown("---")

    st.subheader(
        "📊 Step 3: Evaluation Settings"
    )

    col1, col2 = st.columns(2)

    with col1:

        eval_question = st.text_input(
            "Specific Question (Optional):",
            placeholder=(
                "e.g., Question 3(a) — Explain Software Project Management."
            )
        )

    with col2:

        max_marks = st.selectbox(
            "Maximum Marks:",
            [
                2,
                5,
                8,
                10,
                15,
                20
            ],
            index=1
        )

    st.info(
        "If you leave the specific question blank, the AI will attempt "
        "to identify the question from the uploaded question paper."
    )

    if st.button(
        "📊 Evaluate My Answer Paper",
        type="primary",
        use_container_width=True
    ):

        if question_paper is None:

            st.warning(
                "Please upload the question paper."
            )

        elif answer_sheet is None:

            st.warning(
                "Please upload your handwritten answer sheet."
            )

        else:

            log_activity(
                "Answer Paper Evaluation",
                (
                    f"Question Paper: {question_paper.name}; "
                    f"Answer Sheet: {answer_sheet.name}"
                ),
                "Answer Paper Evaluation"
            )

            with st.spinner(
                "Reading question paper, analyzing handwriting "
                "and checking VTU textbook references..."
            ):

                try:

                    search_question = eval_question.strip()

                    if not search_question:

                        search_question = (
                            "VTU examination question paper topics "
                            "and important questions"
                        )

                    results, match_score = hybrid_retrieve(
                        search_question,
                        model,
                        collection,
                        documents,
                        metadatas,
                        bm25,
                        top_k=8
                    )

                    if not results:

                        st.error(
                            "No relevant textbook reference was found "
                            "for the evaluation."
                        )

                        st.info(
                            "For accurate evaluation, enter the specific "
                            "question in the optional question field, "
                            "or upload the relevant VTU textbook."
                        )

                    else:

                        context, sources = format_context(
                            results
                        )

                        question_bytes = question_paper.getvalue()

                        answer_bytes = answer_sheet.getvalue()

                        question_mime = question_paper.type

                        answer_mime = answer_sheet.type

                        grading_prompt = f"""
You are a strict but fair VTU university examination evaluator.

Your task is to evaluate the student's COMPLETE handwritten answer
sheet against the uploaded question paper.

QUESTION PAPER:
Read and analyse the attached question paper directly.
Identify all questions, sub-questions, and their maximum marks from the uploaded document.

DEFAULT MARKS PER QUESTION:
{max_marks}

ADDITIONAL INSTRUCTIONS:
Evaluate the student's answers carefully using the available textbook reference material.

VTU TEXTBOOK REFERENCE:
{context}

The other uploaded file is the student's handwritten answer sheet.
Carefully inspect EVERY page.

IMPORTANT EVALUATION RULES:

1. QUESTION IDENTIFICATION

- Identify every question and sub-question in the question paper.
- Preserve the original question numbering.
- Identify the maximum marks for every question.
- Use printed marks wherever available.
- If marks are not printed, use the default marks specified above.
- Identify compulsory questions and optional OR questions.
- Do not count both alternatives in an OR choice as compulsory questions.

2. INDIVIDUAL ANSWER EVALUATION

Evaluate every answer separately.

For each question provide:

- Question number.
- Question text.
- Maximum marks.
- Marks obtained.
- Grade for that answer.
- Transcription of the student's handwritten answer.
- Correct points present.
- Incorrect points.
- Missing important points.
- Explanation for marks deducted.
- Suggestions to improve the answer.

3. LENIENT AND KEYWORD-BASED MARKING SYSTEM

You are a FAIR, LENIENT and STUDENT-FRIENDLY VTU examiner.

Your primary responsibility is to identify whether the student understands
the concepts and has included the important technical points.

IMPORTANT RULES:

A. KEYWORD-BASED EVALUATION

- Identify the essential keywords and technical terms expected for each answer.
- Check whether those keywords are correctly used in the student's answer.
- If the essential keywords and concepts are correctly present,
  award FULL MARKS wherever the question requirements are satisfied.
- Do not demand exact textbook sentences.
- Accept technically correct explanations written in the student's own words.

B. LENIENT MARKING

- Give full marks when all essential points are correctly covered.
- Do not deduct marks for different sentence structures.
- Do not deduct marks for minor spelling or grammar mistakes
  if the technical meaning is clear.
- Do not unnecessarily penalize short but conceptually complete answers.
- Do not expect unnecessary additional explanations.

C. PARTIAL MARKING

- Award proportionate marks when some important points are missing.
- Give credit for every correctly explained concept.
- Deduct marks only for missing, incorrect or irrelevant technical content.
- Do not penalize the same mistake multiple times.

D. TECHNICAL CORRECTNESS

- Keywords must be used in the correct technical context.
- Do not award full marks for merely listing keywords without demonstrating
  their meaning when an explanation is required.
- Accept alternative terminology when it has the same technically correct meaning.
- Use the uploaded VTU textbook reference to verify technical accuracy.

E. FULL-MARKS POLICY

If the student's answer contains all the essential concepts,
important keywords and required points correctly, award FULL MARKS,
even if the wording differs from the textbook.

Do not be unnecessarily strict.
Prioritize conceptual understanding over memorization.

F. FAIRNESS

- Do not award marks simply because an answer is lengthy.
- Do not deduct marks simply because an answer is short.
- Judge the actual correctness and completeness of the answer.
- Be consistent with the marking standard across all questions.

Use the following grade scale for each answer:

A+ : 90% to 100%
A  : 80% to below 90%
B+ : 70% to below 80%
B  : 60% to below 70%
C  : 50% to below 60%
D  : 40% to below 50%
F  : Below 40%

4. MISSING ANSWERS

After evaluating all attempted answers:

- Compare the question paper with the answer sheet.
- Identify every question that has not been attempted.
- List all unanswered questions in a separate section titled
  "Missing / Unattempted Questions".
- Award ZERO marks for every unanswered question.
- Include the maximum marks of each missing question.
- Do not ignore unanswered questions while calculating the final total.

5. FINAL MARKS CALCULATION

Calculate the marks for ALL compulsory questions.

Total Maximum Marks =
Sum of the maximum marks of all compulsory questions.

Total Marks Obtained =
Sum of the marks awarded for attempted questions
plus ZERO for unanswered questions.

Calculate:

- Total Marks Obtained.
- Total Maximum Marks.
- Overall Percentage.
- Overall Grade.

Check the arithmetic carefully.
Do not calculate the total using attempted questions alone.
Do not include both alternatives of an OR question in the maximum total.

6. FINAL REPORT FORMAT

Present the report in this exact order:

SECTION 1: QUESTION-WISE EVALUATION

Evaluate every question separately with marks, grade,
correct points, missing points and explanation.

SECTION 2: MISSING / UNATTEMPTED QUESTIONS

List every unanswered question with its question number,
maximum marks and zero marks awarded.

If no questions are missing, clearly mention:
"All compulsory questions have been attempted."

SECTION 3: FINAL MARKS SUMMARY

Display:

- Total questions evaluated.
- Total questions attempted.
- Total questions unanswered.
- Total maximum marks.
- Total marks obtained.
- Overall percentage.
- Overall grade.

SECTION 4: OVERALL PERFORMANCE

Explain the student's overall performance.

SECTION 5: IMPROVEMENT SUGGESTIONS

Give question-specific suggestions to improve marks.

SECTION 6: VTU EXAMINATION TIPS

Provide practical suggestions for writing better VTU answers.

Be objective, consistent and transparent.
Never invent answers, marks or question numbers.
If handwriting is unreadable, clearly mention it.

This is an AI-generated practice evaluation and not an official VTU result.

TOTAL MARKS CALCULATION:

1. Evaluate every question and sub-question separately.
2. Award marks based on the correctness and completeness of the student answer.
3. Display the marks obtained and maximum marks for each question.
4. Add the marks obtained for all questions and sub-questions.
5. Calculate the total maximum marks.
6. Display the final result in this format:

QUESTION-WISE MARKS:
Q1: __ / __
Q2: __ / __
Q3: __ / __
Q4: __ / __

TOTAL MARKS OBTAINED: __
TOTAL MAXIMUM MARKS: __

FINAL SCORE: __ / __

PERCENTAGE: __ %

Ensure that the total marks are calculated by adding the individual marks awarded.
Do not estimate or invent marks.
"""

                        contents = [
                            types.Part.from_bytes(
                                data=question_bytes,
                                mime_type=question_mime
                            ),

                            types.Part.from_bytes(
                                data=answer_bytes,
                                mime_type=answer_mime
                            ),

                            grading_prompt
                        ]

                        response = generate_gemini_with_retry(
                            client,
                            contents,
                            max_output_tokens=5000
                        )

                        if response and response.text:
                            log_activity(
                                "Answer Paper Evaluated",
                                f"""
                            QUESTION PAPER:
                            {question_paper.name}
                            
                            ANSWER SHEET:
                            {answer_sheet.name}
                            
                            SPECIFIC QUESTION:
                            {eval_question if eval_question.strip() else "Automatically identified"}
                            
                            MAXIMUM MARKS SETTING:
                            {max_marks}
                            
                            EVALUATION REPORT:
                            {response.text}
                            """,
                                "Answer Paper Evaluation"
                            )

                            st.markdown("---")

                            st.success(
                                "✅ Evaluation completed successfully!"
                            )

                            st.markdown(
                                response.text
                            )

                            st.markdown("---")

                            st.subheader(
                                "📚 Textbook References Used"
                            )

                            with st.expander(
                                "View Retrieved VTU Textbook Passages"
                            ):

                                for (
                                    book,
                                    subj,
                                    pg,
                                    doc
                                ) in sources:

                                    st.markdown(
                                        f"**{book} — Page {pg}**"
                                    )

                                    st.caption(
                                        f"Subject: {subj}"
                                    )

                                    st.write(doc)

                        else:

                            st.error(
                                "The AI did not return an evaluation. "
                                "Please try again."
                            )

                except Exception as e:

                    st.error(
                        f"Evaluation failed: {str(e)}"
                    )


# =========================================================
# 22. GENERATE PDF NOTES
# =========================================================

elif page == "Generate PDF Notes":

    st.header(
        "📄 VTU Question Paper to Answer Generator"
    )

    st.caption(
        "Upload a question paper or enter questions manually. "
        "Generate textbook-grounded answers and download complete PDF notes."
    )

    if "pdf_questions" not in st.session_state:
        st.session_state.pdf_questions = []

    if "generated_notes" not in st.session_state:
        st.session_state.generated_notes = ""

    # -----------------------------------------------------
    # OPTION 1: UPLOAD QUESTION PAPER
    # -----------------------------------------------------

    st.subheader(
        "📚 Option 1: Upload VTU Question Paper"
    )

    uploaded_question_paper = st.file_uploader(
        "Upload your question paper PDF",
        type=["pdf"],
        key="bulk_question_paper"
    )

    if uploaded_question_paper:

        st.success(
            f"Uploaded: {uploaded_question_paper.name}"
        )

        if st.button(
            "🚀 Read Question Paper & Generate All Answers",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Reading question paper and extracting questions..."
                ):

                    extracted_questions = extract_questions_from_pdf(
                        client,
                        uploaded_question_paper
                    )

                if not extracted_questions:

                    st.warning(
                        "No questions could be extracted."
                    )

                else:

                    st.session_state.pdf_questions = []

                    for item in extracted_questions:

                        question = str(
                            item.get(
                                "question",
                                ""
                            )
                        ).strip()

                        marks = item.get(
                            "marks",
                            5
                        )

                        try:
                            marks = int(marks)

                        except (ValueError, TypeError):
                            marks = 5

                        if marks not in [
                            2,
                            5,
                            8,
                            10,
                            15,
                            20
                        ]:

                            marks = 5

                        if question:

                            st.session_state.pdf_questions.append({
                                "question": question,
                                "marks": f"{marks} Marks"
                            })

                    st.success(
                        f"Extracted {len(st.session_state.pdf_questions)} questions!"
                    )

                    st.rerun()

            except Exception as e:

                st.error(
                    f"Question paper processing failed: {e}"
                )

    st.markdown("---")

    # -----------------------------------------------------
    # OPTION 2: MANUAL QUESTION ENTRY
    # -----------------------------------------------------

    st.subheader(
        "✍️ Option 2: Enter Exam Questions Manually"
    )

    with st.form(
        "add_question_form",
        clear_on_submit=True
    ):

        col1, col2 = st.columns([3, 1])

        with col1:

            new_q = st.text_input(
                "Enter Exam Question",
                placeholder=(
                    "e.g., Explain the principles of Software Engineering."
                )
            )

        with col2:

            new_marks = st.selectbox(
                "Allotted Marks",
                [
                    "2 Marks",
                    "5 Marks",
                    "8 Marks",
                    "10 Marks"
                ],
                index=1
            )

        submitted = st.form_submit_button(
            "➕ Add Question",
            use_container_width=True
        )

        if submitted:

            if new_q.strip():

                st.session_state.pdf_questions.append({
                    "question": new_q.strip(),
                    "marks": new_marks
                })

                st.success(
                    "Question added successfully!"
                )

            else:

                st.warning(
                    "Please enter a question."
                )

    st.markdown("---")

    # -----------------------------------------------------
    # DISPLAY QUESTION LIST
    # -----------------------------------------------------

    if st.session_state.pdf_questions:

        st.subheader(
            f"📋 Question Bank ({len(st.session_state.pdf_questions)} Questions)"
        )

        for idx, item in enumerate(
            st.session_state.pdf_questions,
            1
        ):

            st.markdown(
                f"**Q{idx}.** {item['question']} "
                f"— `{item['marks']}`"
            )

        col1, col2 = st.columns(2)

        with col1:

            generate_all = st.button(
                "✨ Generate All Answers & Create PDF",
                type="primary",
                use_container_width=True
            )

        with col2:

            if st.button(
                "🗑️ Clear All Questions",
                use_container_width=True
            ):

                st.session_state.pdf_questions = []

                st.session_state.generated_notes = ""

                st.rerun()

        # -------------------------------------------------
        # GENERATE ANSWERS
        # -------------------------------------------------

        if generate_all:

            log_activity(
                "PDF Notes Generation",
                (
                    f"Generated notes for "
                    f"{len(st.session_state.pdf_questions)} questions."
                ),
                "Generate PDF Notes"
            )

            compiled_sections = []

            progress = st.progress(0)

            status = st.empty()

            total = len(
                st.session_state.pdf_questions
            )

            for idx, item in enumerate(
                st.session_state.pdf_questions,
                1
            ):

                question = item["question"]

                marks = item["marks"]

                status.info(
                    f"Generating answer {idx}/{total}..."
                )

                results, match_score = hybrid_retrieve(
                    question,
                    model,
                    collection,
                    documents,
                    metadatas,
                    bm25,
                    top_k=6
                )

                if not results:

                    answer = (
                        "No relevant information was found "
                        "in the uploaded VTU textbooks. "
                        "Please upload the relevant textbook."
                    )

                else:

                    context, sources = format_context(
                        results
                    )

                    prompt = f"""
You are an experienced VTU professor and student-friendly AI tutor.

Your task is to generate an excellent examination-ready answer.

QUESTION:
{question}

MARKS:
{marks}

TEXTBOOK MATERIAL:
{context}

STRICT INSTRUCTIONS:

1. Read and understand the supplied textbook material.
2. Generate a clear, meaningful answer using the textbook concepts.
3. Do not simply copy the textbook passages.
4. Explain difficult concepts in simple student-friendly English.
5. Preserve important technical terminology.
6. Organize the answer using suitable headings and numbered points.
7. Include definitions, explanations and examples when supported.
8. Match the answer length to the allotted marks.
9. Do not invent unsupported textbook facts.
10. Include the textbook name and page references.

ANSWER STRUCTURE:

- Definition / Introduction
- Detailed Explanation
- Important Points
- Examples (if available in the textbook)
- Conclusion

For comparison questions, use a neat comparison table.

For diagram-based questions, explain the diagram and its components
if the supplied textbook material supports them.

Generate a complete answer suitable for a VTU engineering examination.
"""

                    try:

                        response = generate_gemini_with_retry(
                            client,
                            prompt,
                            max_output_tokens=2500
                        )

                        answer = response.text

                    except Exception as e:

                        answer = (
                            f"AI generation failed for this question: {e}"
                        )

                compiled_sections.append(
                    f"""
Q{idx}. {question}

Marks: {marks}

{answer}

--------------------------------------------------
"""
                )

                progress.progress(
                    idx / total
                )

            status.empty()

            full_notes = "\n\n".join(
                compiled_sections
            )

            st.session_state.generated_notes = full_notes

            pdf_bytes = build_qa_pdf(
                "VTU Question Paper Answers",
                f"{total} Questions",
                full_notes
            )

            st.success(
                "Your question paper answers have been generated!"
            )

            st.download_button(
                "⬇️ Download Complete Answer PDF",
                data=pdf_bytes,
                file_name="VTU_Question_Paper_Answers.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True
            )

    # -----------------------------------------------------
    # DISPLAY GENERATED ANSWERS
    # -----------------------------------------------------

    if st.session_state.generated_notes:

        st.markdown("---")

        st.subheader(
            "🤖 Generated Student-Friendly Answers"
        )

        st.markdown(
            st.session_state.generated_notes
        )


# =========================================================
# 23. TEXTBOOK MANAGEMENT
# =========================================================

elif page == "Textbook Management":

    st.header(
        "📚 Textbook Management"
    )

    st.caption(
        "Upload VTU textbooks into your personal knowledge base "
        "or remove previously indexed textbooks."
    )

    # -----------------------------------------------------
    # GET CURRENT USER'S TEXTBOOKS ONLY
    # -----------------------------------------------------

    all_meta_data = collection.get(
        include=["metadatas"]
    )

    all_metas = (
        all_meta_data.get("metadatas")
        or []
    )

    book_counts = {}

    book_subjects = {}

    for m in all_metas:

        m = m or {}

        b_name = m.get(
            "book",
            "VTU Textbook"
        )

        s_name = m.get(
            "subject",
            "General"
        )

        book_counts[b_name] = (
            book_counts.get(b_name, 0) + 1
        )

        book_subjects[b_name] = s_name

    col_m1, col_m2 = st.columns(2)

    with col_m1:

        st.metric(
            "Total Indexed Chunks",
            collection.count()
        )

    with col_m2:

        st.metric(
            "Indexed Textbooks / PDFs",
            len(book_counts)
        )

    st.markdown("---")

    left_col, right_col = st.columns(
        2,
        gap="large"
    )

    # -----------------------------------------------------
    # ADD TEXTBOOK
    # -----------------------------------------------------

    with left_col:

        st.subheader(
            "➕ Add New Textbook"
        )

        subject_input = st.text_input(
            "Subject Name / Code:",
            placeholder=(
                "e.g., Artificial Intelligence (BCS515B)"
            )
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
                    "Please select a PDF file first."
                )

            else:

                with st.spinner(
                    f"Extracting and indexing {uploaded_pdf.name}..."
                ):

                    try:

                        pdf_bytes = uploaded_pdf.getvalue()

                        doc = fitz.open(
                            stream=pdf_bytes,
                            filetype="pdf"
                        )

                        book_title = uploaded_pdf.name

                        subj_title = (
                            subject_input.strip()
                            if subject_input.strip()
                            else "VTU Subject"
                        )

                        chunk_texts = []

                        chunk_metas = []

                        chunk_ids = []

                        chunk_size = 1000

                        overlap = 200

                        for page_idx, pdf_page in enumerate(doc):

                            text = pdf_page.get_text("text")

                            if not text.strip():
                                continue

                            start = 0

                            while start < len(text):

                                piece = text[
                                    start:start + chunk_size
                                ].strip()

                                if piece:

                                    # Include account identity in chunk ID.

                                    cid = hashlib.sha256(
                                        (
                                            CURRENT_USER_EMAIL
                                            + "_"
                                            + book_title
                                            + "_"
                                            + str(page_idx + 1)
                                            + "_"
                                            + piece
                                        ).encode("utf-8")
                                    ).hexdigest()

                                    chunk_texts.append(
                                        piece
                                    )

                                    chunk_metas.append({

                                        "book": book_title,

                                        "subject": subj_title,

                                        "page": page_idx + 1,

                                        "user_email": CURRENT_USER_EMAIL

                                    })

                                    chunk_ids.append(
                                        cid
                                    )

                                start += (
                                    chunk_size - overlap
                                )

                        doc.close()

                        if not chunk_texts:

                            st.error(
                                "No extractable text found. "
                                "The PDF may contain scanned images."
                            )

                        else:

                            embeddings = model.encode(
                                chunk_texts,
                                normalize_embeddings=True
                            ).tolist()

                            for i in range(
                                0,
                                len(chunk_ids),
                                64
                            ):

                                collection.upsert(
                                    ids=chunk_ids[i:i + 64],

                                    documents=chunk_texts[i:i + 64],

                                    embeddings=embeddings[i:i + 64],

                                    metadatas=chunk_metas[i:i + 64]
                                )

                            # Refresh the current user's RAG cache.

                            load_system.clear()

                            st.success(
                                f"✅ Indexed {book_title} "
                                f"({len(chunk_ids)} chunks added)!"
                            )

                            time.sleep(1)

                            st.rerun()

                    except Exception as e:

                        st.error(
                            f"Failed to index PDF: {e}"
                        )

    # -----------------------------------------------------
    # DELETE TEXTBOOK
    # -----------------------------------------------------

    with right_col:

        st.subheader(
            "🗑️ Indexed Textbooks & Delete"
        )

        if not book_counts:

            st.info(
                "No textbooks found in your account."
            )

        else:

            for b_name, cnt in book_counts.items():

                with st.container(border=True):

                    st.markdown(
                        f"**📘 {b_name}**"
                    )

                    st.caption(
                        f"Subject: {book_subjects.get(b_name, 'General')} "
                        f"• {cnt} chunks"
                    )

            st.markdown("")

            book_to_delete = st.selectbox(
                "Select a Textbook to Remove:",
                options=list(book_counts.keys())
            )

            confirm_delete = st.checkbox(
                f"I confirm that I want to delete {book_to_delete}"
            )

            if st.button(
                "🗑️ Delete Selected Textbook",
                type="secondary"
            ):

                if not confirm_delete:

                    st.warning(
                        "Please confirm before deleting the textbook."
                    )

                else:

                    try:

                        before = collection.count()

                        # Delete only from the logged-in user's collection.

                        collection.delete(
                            where={
                                "book": book_to_delete,
                                "user_email": CURRENT_USER_EMAIL
                            }
                        )

                        deleted = (
                            before - collection.count()
                        )

                        if deleted > 0:

                            load_system.clear()

                            st.success(
                                f"Deleted {book_to_delete} "
                                f"({deleted} chunks) from your Vector DB!"
                            )

                            time.sleep(1)

                            st.rerun()

                        else:

                            st.warning(
                                f"No chunks matched '{book_to_delete}'."
                            )

                    except Exception as e:

                        st.error(
                            f"Delete failed: {e}"
                        )


# =========================================================
# 24. HISTORY
# =========================================================
# =========================================================
# 17. PERSONAL ACTIVITY HISTORY
# =========================================================
elif page == "History":

    st.title("📚 Your Complete History")
    st.write(
        "Revisit your previous questions, AI-generated answers, "
        "exam answers and other activities."
    )

    # Initialize selected history
    if "selected_history_id" not in st.session_state:
        st.session_state.selected_history_id = None

    # =====================================================
    # 1. DISPLAY SELECTED HISTORY
    # =====================================================

    if st.session_state.selected_history_id is not None:

        record = get_activity_by_id(
            st.session_state.selected_history_id
        )

        if record is not None:

            if st.button("← Back to History"):
                st.session_state.selected_history_id = None
                st.rerun()

            st.divider()

            st.subheader(
                f"📌 {record.get('activity', 'Activity')}"
            )

            st.caption(
                f"📅 {record.get('timestamp', 'Unknown date')} "
                f"| 📍 {record.get('page', 'Unknown page')}"
            )

            st.divider()

            st.markdown("### 📝 Complete Activity Details")

            details = record.get("details") or ""

            if details.strip():

                st.text_area(
                    "Original Question and AI Answer",
                    value=details,
                    height=500,
                    disabled=True,
                    key=f"history_details_{record['id']}"
                )

            else:

                st.info(
                    "No additional details were saved for this activity."
                )

        else:

            st.error("History record not found.")

            if st.button("← Return to History"):
                st.session_state.selected_history_id = None
                st.rerun()

    # =====================================================
    # 2. DISPLAY COMPLETE HISTORY LIST
    # =====================================================

    else:

        history = get_activity_history()

        if not history:

            st.info(
                "📭 No activity history available yet. "
                "Start asking questions to build your history!"
            )

        else:

            st.success(
                f"📚 Total activities recorded: {len(history)}"
            )

            st.divider()

            for item in history:

                activity_id = item.get("id")
                activity = item.get("activity", "Activity")
                details = item.get("details") or ""
                activity_page = item.get("page", "Unknown page")
                timestamp = item.get("timestamp", "Unknown date")

                with st.container(border=True):

                    col1, col2 = st.columns([5, 1])

                    with col1:

                        st.markdown(
                            f"### 📌 {activity}"
                        )

                        st.caption(
                            f"📅 {timestamp} | 📍 {activity_page}"
                        )

                        preview = details.replace("\n", " ").strip()

                        if preview:

                            st.write(
                                preview[:200] +
                                ("..." if len(preview) > 200 else "")
                            )

                        else:

                            st.caption("No additional details available.")

                    with col2:

                        st.write("")

                        if st.button(
                            "View ↗",
                            key=f"view_history_{activity_id}",
                            use_container_width=True
                        ):

                            st.session_state.selected_history_id = activity_id
                            st.rerun()
