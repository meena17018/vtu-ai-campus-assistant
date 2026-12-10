import os
import re
import io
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
    page_title="VTU Campus Knowledge Assistant",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# 2. WEBSITE THEME
# ============================================================

st.markdown("""
<style>

.stApp {
    background: #111522;
    color: #F4F6FC;
}

[data-testid="stSidebar"] {
    background: #191F30;
    border-right: 1px solid #303A50;
}

h1, h2, h3 {
    color: #F4F6FC !important;
}

p, label {
    color: #C5CDDE;
}

.stTextInput input,
.stTextArea textarea,
[data-baseweb="select"] > div {
    background: #202A3D !important;
    color: white !important;
    border: 1px solid #3A4964 !important;
    border-radius: 10px !important;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(110deg, #7563E9, #477CEB) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    min-height: 43px;
}

.stButton > button:hover {
    filter: brightness(1.15);
}

[data-testid="stFileUploader"] section {
    background: #202A3D !important;
    border: 1px dashed #7183B5 !important;
    border-radius: 13px !important;
}

[data-testid="stMetric"] {
    background: #202A3D;
    padding: 15px;
    border-radius: 12px;
}

.login-brand {
    padding: 40px 32px;
    background: linear-gradient(145deg, #242C4D, #172A42, #172238);
    border: 1px solid #394666;
    border-radius: 22px;
    min-height: 520px;
}

.brand-title {
    font-size: 36px;
    font-weight: 800;
    line-height: 1.35;
    color: white;
}

.brand-gradient {
    background: linear-gradient(90deg, #A89AFF, #6FB9FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.brand-description {
    color: #B9C5DB;
    font-size: 15px;
    line-height: 1.9;
    margin-top: 18px;
}

.brand-feature {
    color: #E3E9F5;
    padding: 12px 0;
    font-size: 14px;
}

.upload-card {
    background: #1C2639;
    border: 1px solid #405170;
    border-radius: 15px;
    padding: 20px;
    margin: 15px 0;
}

.upload-heading {
    color: #F2F4FF;
    font-size: 20px;
    font-weight: 700;
}

.upload-description {
    color: #AEBBD2;
    font-size: 14px;
    margin-top: 7px;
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
            salt TEXT NOT NULL
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS evaluation_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT,
            question TEXT,
            score TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)


def hash_password(password, salt=None):

    salt = salt or os.urandom(16).hex()

    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        bytes.fromhex(salt),
        310000
    ).hex()

    return hashed, salt


def create_user(name, email, password):

    hashed, salt = hash_password(password)

    try:

        with sqlite3.connect(AUTH_DB) as conn:

            conn.execute("""
            INSERT INTO users (
                name, email, password_hash, salt
            )
            VALUES (?, ?, ?, ?)
            """, (
                name.strip(),
                email.strip().lower(),
                hashed,
                salt
            ))

        return True

    except sqlite3.IntegrityError:

        return False


def verify_user(email, password):

    with sqlite3.connect(AUTH_DB) as conn:

        row = conn.execute("""
        SELECT name, email, password_hash, salt
        FROM users
        WHERE email = ? COLLATE NOCASE
        """, (email.strip(),)).fetchone()

    if not row:
        return None

    hashed, _ = hash_password(password, row[3])

    if hmac.compare_digest(hashed, row[2]):

        return {
            "name": row[0],
            "email": row[1]
        }

    return None


def save_evaluation(email, question, score):

    with sqlite3.connect(AUTH_DB) as conn:

        conn.execute("""
        INSERT INTO evaluation_history (
            user_email, question, score
        )
        VALUES (?, ?, ?)
        """, (email, question, score))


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
        [1.1, 1],
        gap="large"
    )

    with left:

        st.markdown("""
        <div class="login-brand">

            <div style="font-size:55px;">🎓</div>

            <div class="brand-title">
                VTU Campus<br>
                <span class="brand-gradient">
                    Knowledge Assistant
                </span>
            </div>

            <div class="brand-description">
                Your intelligent academic companion.

                Learn smarter, prepare better and excel
                in your VTU examinations with
                textbook-grounded AI assistance.
            </div>

            <br>

            <div class="brand-feature">
                📚 &nbsp; Ask doubts from VTU textbooks
            </div>

            <div class="brand-feature">
                ✨ &nbsp; Generate exam-ready answers
            </div>

            <div class="brand-feature">
                📝 &nbsp; Evaluate handwritten answer papers
            </div>

            <div class="brand-feature">
                📄 &nbsp; Generate personalized study notes
            </div>

            <br>

            <div style="color:#9CAFD0;font-size:12px;">
                YOUR LEARNING. YOUR ACCOUNT. YOUR PROGRESS.
            </div>

        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown("<br><br>", unsafe_allow_html=True)

        if st.session_state.auth_view == "login":

            st.title("Welcome Back 👋")

            st.caption(
                "Sign in to continue your academic journey."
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

                user = verify_user(email, password)

                if user:

                    st.session_state.authenticated_user = user

                    st.rerun()

                else:

                    st.error("Invalid email or password.")

            st.markdown("---")

            st.write(
                "New to VTU Campus Knowledge Assistant?"
            )

            if st.button(
                "Create Student Account",
                use_container_width=True
            ):

                st.session_state.auth_view = "signup"

                st.rerun()

        else:

            st.title("Create Your Account 👋")

            st.caption(
                "Create your personal student account."
            )

            with st.form("signup_form"):

                name = st.text_input("Full Name")

                email = st.text_input("Email Address")

                password = st.text_input(
                    "Create Password",
                    type="password"
                )

                confirm = st.text_input(
                    "Confirm Password",
                    type="password"
                )

                submitted = st.form_submit_button(
                    "Create Account →",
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
                        "Password must contain at least 8 characters."
                    )

                elif password != confirm:

                    st.error("Passwords do not match.")

                else:

                    if create_user(name, email, password):

                        st.success(
                            "Account created successfully!"
                        )

                        st.session_state.auth_view = "login"

                        st.rerun()

                    else:

                        st.error("Email already registered.")

            if st.button(
                "← Back to Login",
                use_container_width=True
            ):

                st.session_state.auth_view = "login"

                st.rerun()


if not st.session_state.authenticated_user:

    render_auth()

    st.stop()


user = st.session_state.authenticated_user


# ============================================================
# 5. LOAD RAG SYSTEM
# ============================================================

@st.cache_resource
def load_model():

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_gemini():

    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:

        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured."
            )

    return genai.Client(api_key=api_key)


model = load_model()

client = load_gemini()

VECTOR_PATH = os.environ.get(
    "VECTOR_DB_DIR",
    "./vector_db"
)

db = chromadb.PersistentClient(
    path=VECTOR_PATH
)

collection = db.get_or_create_collection(
    name="vtu_textbook_chunks",
    metadata={"hnsw:space": "cosine"}
)

GEMINI_MODEL = os.environ.get(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)


# ============================================================
# 6. LOAD FRESH TEXTBOOK DATA
# ============================================================

def load_textbook_data():

    data = collection.get(
        include=["documents", "metadatas"]
    )

    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []

    tokenized = [
        re.findall(r"\w+", doc.lower())
        for doc in documents
    ]

    bm25 = (
        BM25Okapi(tokenized)
        if tokenized else None
    )

    return documents, metadatas, bm25


documents, metadatas, bm25 = load_textbook_data()


# ============================================================
# 7. HYBRID RETRIEVAL
# ============================================================

STOPWORDS = {
    "what", "is", "are", "the", "a", "an",
    "of", "in", "to", "for", "and", "or",
    "explain", "define", "describe", "discuss",
    "write", "note", "on", "with", "between",
    "how", "why", "vtu", "question"
}


def hybrid_retrieve(query, top_k=6):

    if collection.count() == 0:
        return []

    combined = {}

    vector = model.encode(
        query,
        normalize_embeddings=True
    )

    semantic = collection.query(
        query_embeddings=[vector.tolist()],
        n_results=min(8, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    docs = semantic.get("documents") or [[]]
    metas = semantic.get("metadatas") or [[]]
    distances = semantic.get("distances") or [[]]

    if docs and docs[0]:

        for i, doc in enumerate(docs[0]):

            distance = distances[0][i]

            if distance <= 0.72 or i < 3:

                meta = metas[0][i] or {}

                combined[doc[:150]] = {
                    "text": doc,
                    "metadata": meta
                }

    if bm25 and documents:

        tokens = [
            w for w in re.findall(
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
            )[:top_k]

            for idx in indexes:

                if scores[idx] > 0:

                    doc = documents[idx]

                    combined[doc[:150]] = {
                        "text": doc,
                        "metadata": metadatas[idx] or {}
                    }

    return list(combined.values())[:top_k]


# ============================================================
# 8. FORMAT TEXTBOOK CONTEXT
# ============================================================

def format_context(results):

    context = ""
    sources = []

    for i, item in enumerate(results, 1):

        meta = item["metadata"] or {}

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

        text = item["text"]

        context += f"""
SOURCE {i}

Book: {book}
Subject: {subject}
Page: {page}

Content:
{text}

"""

        sources.append(
            (book, subject, page, text)
        )

    return context, sources


# ============================================================
# 9. GEMINI ANSWER GENERATION
# ============================================================

def generate_answer(prompt):

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.25,
            max_output_tokens=5000
        )
    )

    if not response or not response.text:

        raise RuntimeError(
            "Gemini returned an empty response."
        )

    return response.text.strip()


# ============================================================
# 10. DISPLAY SOURCES
# ============================================================

def show_sources(sources):

    with st.expander("📚 View Textbook References"):

        for book, subject, page, text in sources:

            st.markdown(
                f"**{book} | {subject} | Page {page}**"
            )

            st.write(text)


# ============================================================
# 11. FILE UTILITIES
# ============================================================

MAX_UPLOAD_MB = 20


def validate_upload(uploaded):

    if uploaded is None:
        return False

    if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:

        st.error(
            f"File exceeds {MAX_UPLOAD_MB} MB."
        )

        return False

    if uploaded.type not in {
        "application/pdf",
        "image/png",
        "image/jpeg"
    }:

        st.error("Unsupported file format.")

        return False

    return True


def upload_to_gemini(uploaded):

    return types.Part.from_bytes(
        data=uploaded.getvalue(),
        mime_type=uploaded.type
    )


def extract_pdf_text(uploaded):

    if uploaded.type != "application/pdf":
        return ""

    pdf = fitz.open(
        stream=uploaded.getvalue(),
        filetype="pdf"
    )

    pages = []

    for page in pdf:

        pages.append(
            page.get_text("text")
        )

    pdf.close()

    return "\n".join(pages)


# ============================================================
# 12. GENERATE PDF
# ============================================================

def create_pdf(content, title="VTU Study Notes"):

    pdf = fitz.open()

    page = pdf.new_page()

    page.insert_text(
        (50, 50),
        title,
        fontsize=18,
        fontname="helv"
    )

    y = 90

    for paragraph in content.splitlines():

        if y > 750:

            page = pdf.new_page()
            y = 50

        result = page.insert_textbox(
            fitz.Rect(50, y, 550, 780),
            paragraph,
            fontsize=10,
            fontname="helv",
            lineheight=1.4
        )

        if result >= 0:
            y += 20
        else:
            page = pdf.new_page()
            y = 50

            page.insert_textbox(
                fitz.Rect(50, y, 550, 780),
                paragraph,
                fontsize=10
            )

            y += 25

    output = pdf.tobytes()

    pdf.close()

    return output


# ============================================================
# 13. WEBSITE HEADER
# ============================================================

st.title("🎓 VTU Campus Knowledge Assistant")

st.caption(
    "Dual-Pane Grounded AI: Verbatim VTU Textbook Evidence "
    "+ Structured Synthesized Explanation."
)


# ============================================================
# 14. SIDEBAR
# ============================================================

st.sidebar.title("🧭 Navigation")

st.sidebar.markdown(
    f"### Welcome, {user['name']}!"
)

st.sidebar.caption(user["email"])

if st.sidebar.button(
    "Logout",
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

            try:

                with st.spinner(
                    "Retrieving textbook passages and generating explanation..."
                ):

                    results = hybrid_retrieve(question)

                    if not results:

                        st.error(
                            "No relevant textbook content found."
                        )

                    else:

                        context, sources = format_context(results)

                        prompt = f"""
You are an expert VTU professor.

Answer the question using the provided VTU textbook
content as the factual foundation.

Give:
1. A clear definition.
2. Five to seven well-explained key points.
3. Suitable examples where supported.
4. A quick exam takeaway.

Preserve textbook terminology.
Do not invent textbook facts.
If the context is unrelated, clearly state that no
answer was found in the uploaded textbooks.

TEXTBOOK CONTENT:
{context}

STUDENT QUESTION:
{question}
"""

                        answer = generate_answer(prompt)

                        st.success(
                            "Textbook references retrieved successfully."
                        )

                        left, right = st.columns(
                            2,
                            gap="large"
                        )

                        with left:

                            st.subheader(
                                "📚 Exact Textbook Evidence"
                            )

                            st.caption(
                                "Retrieved passages from uploaded VTU textbooks."
                            )

                            for idx, (
                                book,
                                subject,
                                page,
                                text
                            ) in enumerate(sources, 1):

                                with st.container(border=True):

                                    st.markdown(
                                        f"**Source {idx}: {book}**"
                                    )

                                    st.caption(
                                        f"{subject} | Page {page}"
                                    )

                                    st.write(text)

                        with right:

                            st.subheader(
                                "🤖 AI-Synthesized Answer"
                            )

                            with st.container(border=True):

                                st.markdown(answer)

            except Exception as e:

                st.error(f"Answer generation failed: {e}")


# ============================================================
# 16. GENERATE EXAM ANSWERS
# ============================================================

elif page == "Generate Exam Answers":

    st.header("📝 Generate VTU Exam Answers")

    question = st.text_area(
        "Enter your exam question:"
    )

    marks = st.selectbox(
        "Select marks:",
        [2, 5, 8, 10]
    )

    if st.button(
        "✨ Generate Exam Answer",
        type="primary"
    ):

        if not question.strip():

            st.warning("Enter a question.")

        else:

            try:

                with st.spinner("Generating exam answer..."):

                    results = hybrid_retrieve(question)

                    if not results:

                        st.error(
                            "No relevant textbook content found."
                        )

                    else:

                        context, sources = format_context(results)

                        prompt = f"""
You are an experienced VTU examination answer writer.

Write a well-structured answer for {marks} marks.

Include:
- Definition
- Introduction
- Important points
- Clear explanations
- Examples where relevant
- Conclusion where appropriate
- Book and page references

Use the textbook context as the factual foundation.
Do not invent textbook information.

TEXTBOOK:
{context}

QUESTION:
{question}
"""

                        answer = generate_answer(prompt)

                        st.markdown(answer)

                        show_sources(sources)

            except Exception as e:

                st.error(f"Generation failed: {e}")


# ============================================================
# 17. ANSWER PAPER EVALUATION
# ============================================================

elif page == "Answer Paper Evaluation":

    st.header("📊 AI Answer Paper Evaluation")

    st.write(
        "Upload your VTU question paper and handwritten answer "
        "sheet to receive question-wise evaluation."
    )

    st.markdown("""
    <div class="upload-card">
        <div class="upload-heading">
            📄 Step 1 — Question Paper
        </div>
        <div class="upload-description">
            Upload the original VTU question paper.
            The AI will identify questions, subquestions and marks.
        </div>
    </div>
    """, unsafe_allow_html=True)

    question_paper = st.file_uploader(
        "Ask us to upload the question paper",
        type=["pdf", "png", "jpg", "jpeg"],
        key="question_paper",
        help="Upload the original question paper."
    )

    if question_paper:

        st.success(
            f"Question paper uploaded: {question_paper.name}"
        )

        if question_paper.type.startswith("image"):

            st.image(
                question_paper,
                caption="Question Paper Preview",
                use_container_width=True
            )

    st.markdown("""
    <div class="upload-card">
        <div class="upload-heading">
            📝 Step 2 — Your Answer Sheet
        </div>
        <div class="upload-description">
            Upload your handwritten answer sheet.
            Ensure that handwriting and question numbers are visible.
        </div>
    </div>
    """, unsafe_allow_html=True)

    answer_sheet = st.file_uploader(
        "Upload your handwritten answer sheet",
        type=["pdf", "png", "jpg", "jpeg"],
        key="answer_sheet"
    )

    if answer_sheet:

        st.success(
            f"Answer sheet uploaded: {answer_sheet.name}"
        )

        if answer_sheet.type.startswith("image"):

            st.image(
                answer_sheet,
                caption="Answer Sheet Preview",
                use_container_width=True
            )

    st.markdown("---")

    max_marks = st.selectbox(
        "Default marks per question",
        [2, 5, 8, 10, 15]
    )

    instructions = st.text_area(
        "Additional instructions (optional)",
        placeholder="Example: Evaluate only Questions 1 to 5."
    )

    if st.button(
        "🚀 Evaluate My Answer Paper",
        type="primary",
        use_container_width=True
    ):

        if not question_paper:

            st.warning("Please upload the question paper.")

        elif not answer_sheet:

            st.warning("Please upload the answer sheet.")

        elif not validate_upload(question_paper):

            st.stop()

        elif not validate_upload(answer_sheet):

            st.stop()

        else:

            try:

                question_part = upload_to_gemini(
                    question_paper
                )

                answer_part = upload_to_gemini(
                    answer_sheet
                )

                with st.spinner(
                    "Reading question paper and evaluating answers..."
                ):

                    question_text = extract_pdf_text(
                        question_paper
                    )

                    if not question_text.strip():

                        ocr_prompt = """
Read the attached VTU question paper carefully.

Extract all questions and subquestions.

Preserve:
- Question numbers
- Subquestion numbers
- Printed marks
- Instructions

Do not invent missing text.
Mark unreadable content as [unclear].
"""

                        ocr_response = client.models.generate_content(
                            model=GEMINI_MODEL,
                            contents=[
                                question_part,
                                ocr_prompt
                            ]
                        )

                        question_text = (
                            ocr_response.text or ""
                        )

                    if not question_text.strip():

                        raise RuntimeError(
                            "Could not read the question paper."
                        )

                    results = hybrid_retrieve(
                        question_text[:5000],
                        top_k=8
                    )

                    context, sources = format_context(results)

                    evaluation_prompt = f"""
You are an experienced VTU university examination evaluator.

Evaluate the attached handwritten answer sheet
against the uploaded question paper.

QUESTION PAPER TRANSCRIPTION:

{question_text}

DEFAULT MARKS PER QUESTION:

{max_marks}

ADDITIONAL INSTRUCTIONS:

{instructions or "None"}

RELEVANT VTU TEXTBOOK REFERENCES:

{context if context else "No matching textbook passages were retrieved."}

The attached answer sheet belongs to the student.

EVALUATION REQUIREMENTS:

1. Identify each attempted question.
2. Match answers with the correct question numbers.
3. Read handwriting carefully.
4. Award marks based on correctness and completeness.
5. Identify correct concepts.
6. Identify missing concepts.
7. Identify incorrect explanations.
8. Explain every major deduction.
9. Use printed question marks whenever available.
10. Do not award marks for invisible or unreadable content.

REPORT FORMAT:

A. QUESTION-WISE EVALUATION

For every attempted question include:
- Question number
- Question
- Student answer summary
- Correct points
- Missing points
- Mistakes
- Marks awarded
- Maximum marks

B. MARKS SUMMARY

- Total marks obtained
- Total possible marks
- Percentage
- Overall performance

C. IMPROVEMENT SUGGESTIONS

- Concepts to revise
- Missing keywords
- How to improve VTU exam presentation

D. FINAL FEEDBACK

Provide constructive feedback.

Be fair and objective.
Do not invent answers.
Clearly distinguish textbook-supported feedback
from general evaluation.

This is an AI practice estimate, not an official VTU result.
"""

                    evaluation_response = client.models.generate_content(
                        model=GEMINI_MODEL,
                        contents=[
                            question_part,
                            answer_part,
                            evaluation_prompt
                        ],
                        config=types.GenerateContentConfig(
                            temperature=0.2,
                            max_output_tokens=8192
                        )
                    )

                    evaluation = (
                        evaluation_response.text or ""
                    )

                    if not evaluation.strip():

                        raise RuntimeError(
                            "Gemini returned an empty evaluation."
                        )

                st.success("Evaluation completed successfully!")

                st.markdown("---")

                st.header("📊 Your Evaluation Report")

                st.markdown(evaluation)

                save_evaluation(
                    user["email"],
                    question_paper.name,
                    "Evaluation completed"
                )

                if sources:

                    show_sources(sources)

                st.download_button(
                    "⬇️ Download Evaluation Report",
                    data=evaluation,
                    file_name="VTU_Answer_Evaluation.txt",
                    mime="text/plain"
                )

            except Exception as e:

                st.error(f"Evaluation failed: {e}")

                st.info(
                    "Check your Gemini API access, API quota, "
                    "document size and uploaded files."
                )

    st.markdown("---")

    st.subheader("🗂️ Your Evaluation History")

    history = get_history(user["email"])

    if history:

        for question, score, created in history:

            st.write(
                f"📄 {question} | {score} | {created}"
            )

    else:

        st.caption("No evaluation history yet.")
