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
    page_title="VTU Campus Knowledge Assistant",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# 2. PROFESSIONAL WEBSITE THEME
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

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(110deg,#7563E9,#477CEB) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    min-height: 43px;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    filter: brightness(1.15);
}

[data-testid="stFileUploader"] section {
    background: #202A3D !important;
    border: 1px dashed #7183B5 !important;
    border-radius: 13px !important;
}

[data-testid="stFileUploader"] small {
    color: #BFC9DD !important;
}

[data-testid="stMetric"] {
    background: #202A3D;
    padding: 15px;
    border-radius: 12px;
}

.login-brand {
    padding: 45px 35px;
    background: linear-gradient(
        145deg,
        #242C4D,
        #172A42,
        #172238
    );
    border: 1px solid #394666;
    border-radius: 22px;
    min-height: 510px;
}

.login-card {
    padding: 35px 28px;
    background: #1B2334;
    border: 1px solid #35415A;
    border-radius: 22px;
    min-height: 510px;
}

.brand-title {
    font-size: 37px;
    font-weight: 800;
    line-height: 1.3;
    color: white;
}

.brand-gradient {
    background: linear-gradient(
        90deg,
        #A89AFF,
        #6FB9FF
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.brand-description {
    color: #B9C5DB;
    font-size: 15px;
    line-height: 1.8;
    margin-top: 18px;
}

.brand-feature {
    color: #E3E9F5;
    padding: 11px 0;
    font-size: 14px;
}

.upload-card {
    background: #1C2639;
    border: 1px solid #405170;
    border-radius: 15px;
    padding: 20px;
    margin: 12px 0;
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

.section-footer {
    color: #8794AC;
    text-align: center;
    font-size: 12px;
    margin-top: 25px;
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
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS evaluation_history(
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
            INSERT INTO users(name,email,password_hash,salt)
            VALUES(?,?,?,?)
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
        SELECT name,email,password_hash,salt
        FROM users
        WHERE email=?
        """, (email.strip().lower(),)).fetchone()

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
        INSERT INTO evaluation_history(
            user_email,question,score
        )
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
# 4. LOGIN PAGE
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

        st.markdown(
            '<div class="login-card">',
            unsafe_allow_html=True
        )

        if st.session_state.auth_view == "login":

            st.markdown(
                "## Welcome Back 👋"
            )

            st.caption(
                "Sign in to continue your academic journey."
            )

            with st.form("login_form"):

                email = st.text_input(
                    "Email Address",
                    placeholder="Enter your email"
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

                    st.error(
                        "Invalid email or password."
                    )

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

            st.markdown(
                "## Create Your Account"
            )

            st.caption(
                "Create your personal student account."
            )

            with st.form("signup_form"):

                name = st.text_input(
                    "Full Name"
                )

                email = st.text_input(
                    "Email Address"
                )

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

                if not name.strip() or not email.strip():

                    st.error(
                        "Please complete all fields."
                    )

                elif not re.match(
                    r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
                    email.strip()
                ):

                    st.error(
                        "Enter a valid email address."
                    )

                elif len(password) < 8:

                    st.error(
                        "Password must contain at least 8 characters."
                    )

                elif password != confirm:

                    st.error(
                        "Passwords do not match."
                    )

                else:

                    if create_user(
                        name,
                        email,
                        password
                    ):

                        st.success(
                            "Account created successfully!"
                        )

                        st.session_state.auth_view = "login"

                        st.rerun()

                    else:

                        st.error(
                            "Email already registered."
                        )

            if st.button(
                "← Back to Login",
                use_container_width=True
            ):

                st.session_state.auth_view = "login"

                st.rerun()

        st.markdown(
            '<div class="section-footer">'
            'VTU Campus Knowledge Assistant'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


if not st.session_state.authenticated_user:

    render_auth()

    st.stop()


user = st.session_state.authenticated_user


# ============================================================
# 5. LOAD RAG SYSTEM
# ============================================================

@st.cache_resource
def load_system():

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
    ]

    bm25 = (
        BM25Okapi(tokenized)
        if tokenized else None
    )

    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:

        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured."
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


try:

    with st.spinner("Loading VTU knowledge base..."):

        (
            model,
            collection,
            documents,
            metadatas,
            bm25,
            client
        ) = load_system()

except Exception as e:

    st.error(str(e))

    st.stop()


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
    "write", "note", "on", "with", "between"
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
        n_results=min(6, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    for i, doc in enumerate(
        semantic["documents"][0]
    ):

        distance = semantic["distances"][0][i]

        if distance <= 0.65:

            combined[doc[:120]] = {
                "text": doc,
                "metadata": semantic["metadatas"][0][i]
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
            )[:4]

            for idx in indexes:

                if scores[idx] > 2:

                    doc = documents[idx]

                    combined[doc[:120]] = {
                        "text": doc,
                        "metadata": metadatas[idx]
                    }

    return list(combined.values())[:top_k]


# ============================================================
# 7. FORMAT TEXTBOOK CONTEXT
# ============================================================

def format_context(results):

    context = ""
    sources = []

    for i, item in enumerate(results, 1):

        meta = item["metadata"] or {}

        book = meta.get(
            "book_title",
            meta.get("book", "VTU Textbook")
        )

        subject = meta.get(
            "subject",
            "General"
        )

        page = meta.get(
            "page",
            "Unknown"
        )

        text = item["text"]

        context += f"""
SOURCE {i}
Book: {book}
Subject: {subject}
Page: {page}
Content: {text}

"""

        sources.append(
            (book, subject, page, text)
        )

    return context, sources


# ============================================================
# 8. GEMINI ANSWER GENERATION
# ============================================================

def generate_answer(prompt):

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            max_output_tokens=4096
        )
    )

    if not response or not response.text:
        raise RuntimeError(
            "Gemini returned an empty response."
        )

    return response.text


# ============================================================
# 9. DISPLAY SOURCES
# ============================================================

def show_sources(sources):

    with st.expander(
        "📚 View Textbook References"
    ):

        for book, subject, page, text in sources:

            st.markdown(
                f"**{book} | {subject} | Page {page}**"
            )

            st.write(text)


# ============================================================
# 10. FILE UPLOAD UTILITIES
# ============================================================

MAX_UPLOAD_MB = 20


def validate_upload(uploaded):

    if uploaded is None:
        return False

    if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:

        st.error(
            f"{uploaded.name} exceeds the "
            f"{MAX_UPLOAD_MB} MB upload limit."
        )

        return False

    allowed = {
        "application/pdf",
        "image/png",
        "image/jpeg"
    }

    if uploaded.type not in allowed:

        st.error(
            "Unsupported file format."
        )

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

    return "\n".join(pages)


# ============================================================
# 11. WEBSITE HEADER
# ============================================================

st.title(
    "🎓 VTU Campus Knowledge Assistant"
)

st.caption(
    "Dual-Pane Grounded AI: Verbatim VTU Textbook Evidence "
    "+ Structured Synthesized Explanation."
)


# ============================================================
# 12. SIDEBAR
# ============================================================

st.sidebar.title(
    "🧭 Navigation"
)

st.sidebar.markdown(
    f"### Welcome, {user['name']}!"
)

st.sidebar.caption(
    user["email"]
)

if st.sidebar.button(
    "Logout",
    use_container_width=True
):

    st.session_state.authenticated_user = None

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

    st.header(
        "💬 Ask Your Academic Doubt"
    )

    question = st.text_area(
        "Enter your VTU question",
        placeholder="Explain Software Project Management."
    )

    if st.button(
        "✨ Generate Dual Answer"
    ):

        if not question.strip():

            st.warning(
                "Enter a question."
            )

        else:

            with st.spinner(
                "Searching textbooks..."
            ):

                results = hybrid_retrieve(question)

                if not results:

                    st.error(
                        "No relevant textbook content found."
                    )

                else:

                    context, sources = format_context(
                        results
                    )

                    prompt = f"""
Answer the following VTU question using
only the provided textbook content.

Give a clear definition, explanation and
important points.

Include source book and page references.

TEXTBOOK CONTENT:
{context}

QUESTION:
{question}
"""

                    answer = generate_answer(prompt)

                    left, right = st.columns(2)

                    with left:

                        st.subheader(
                            "📚 Textbook Evidence"
                        )

                        show_sources(sources)

                    with right:

                        st.subheader(
                            "🤖 AI Answer"
                        )

                        st.markdown(answer)


# ============================================================
# 14. GENERATE EXAM ANSWERS
# ============================================================

elif page == "Generate Exam Answers":

    st.header(
        "📝 Generate VTU Exam Answers"
    )

    question = st.text_area(
        "Enter your exam question"
    )

    marks = st.selectbox(
        "Marks",
        [2, 5, 8, 10]
    )

    if st.button(
        "Generate Exam Answer"
    ):

        if not question.strip():

            st.warning(
                "Enter a question."
            )

        else:

            with st.spinner(
                "Generating exam answer..."
            ):

                results = hybrid_retrieve(question)

                if not results:

                    st.error(
                        "No relevant textbook content found."
                    )

                else:

                    context, sources = format_context(
                        results
                    )

                    prompt = f"""
Write a VTU examination answer
for {marks} marks.

Use the textbook context only.

Include:
- Definition
- Introduction
- Important points
- Explanation
- Conclusion where appropriate
- Book and page references

TEXTBOOK:
{context}

QUESTION:
{question}
"""

                    answer = generate_answer(prompt)

                    st.markdown(answer)

                    show_sources(sources)


# ============================================================
# 15. ANSWER PAPER EVALUATION
# ============================================================

elif page == "Answer Paper Evaluation":

    st.header(
        "📊 AI Answer Paper Evaluation"
    )

    st.write(
        "Evaluate your handwritten answers using "
        "your uploaded VTU question paper and textbook references."
    )

    # QUESTION PAPER BLOCK

    st.markdown("""
    <div class="upload-card">

        <div class="upload-heading">
            📄 Step 1: Upload Your Question Paper
        </div>

        <div class="upload-description">
            Ask us to upload the question paper.
            Upload the complete question paper in PDF
            or image format. The AI will identify
            questions and their marks.
        </div>

    </div>
    """, unsafe_allow_html=True)

    question_paper = st.file_uploader(
        "Ask us to upload the question paper",
        type=["pdf", "png", "jpg", "jpeg"],
        key="question_paper",
        help="Upload the original VTU question paper."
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

        else:

            st.info(
                "PDF question paper ready for processing."
            )


    st.markdown("""
    <div class="upload-card">

        <div class="upload-heading">
            📝 Step 2: Upload Your Answer Sheet
        </div>

        <div class="upload-description">
            Upload your handwritten answer sheet.
            Make sure your handwriting and question
            numbers are clearly visible.
        </div>

    </div>
    """, unsafe_allow_html=True)


    answer_sheet = st.file_uploader(
        "Upload your handwritten answer sheet",
        type=["pdf", "png", "jpg", "jpeg"],
        key="answer_sheet",
        help="Upload your scanned answer sheet."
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

        else:

            st.info(
                "PDF answer sheet ready for evaluation."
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


    # EVALUATION BUTTON

    if st.button(
        "🚀 Evaluate My Answer Paper",
        type="primary",
        use_container_width=True
    ):

        if not question_paper:

            st.warning(
                "Please upload your question paper."
            )

        elif not answer_sheet:

            st.warning(
                "Please upload your answer sheet."
            )

        elif not validate_upload(question_paper):

            st.stop()

        elif not validate_upload(answer_sheet):

            st.stop()

        else:

            try:

                with st.spinner(
                    "Reading question paper..."
                ):

                    question_text = extract_pdf_text(
                        question_paper
                    )

                    # For image question papers, use Gemini OCR.

                    if not question_text.strip():

                        ocr_prompt = """
Read this VTU question paper carefully.

Extract all questions and subquestions.

Preserve:
- Question numbers
- Subquestion numbers
- Marks
- Instructions

Do not invent missing text.
Mark unreadable content as [unclear].
"""

                        ocr_response = client.models.generate_content(

                            model=GEMINI_MODEL,

                            contents=[
                                upload_to_gemini(question_paper),
                                ocr_prompt
                            ]

                        )

                        question_text = (
                            ocr_response.text or ""
                        )


                    if not question_text.strip():

                        raise RuntimeError(
                            "Could not extract the question paper."
                        )


                st.success(
                    "Question paper successfully processed."
                )

                with st.expander(
                    "View Extracted Question Paper"
                ):

                    st.write(question_text)


                with st.spinner(
                    "Retrieving VTU textbook references..."
                ):

                    results = hybrid_retrieve(
                        question_text[:5000],
                        top_k=8
                    )

                    context, sources = format_context(
                        results
                    )


                with st.spinner(
                    "Evaluating handwritten answers..."
                ):

                    evaluation_prompt = f"""
You are an experienced VTU university examiner.

Evaluate the student's handwritten answer sheet
against the uploaded question paper.

QUESTION PAPER:

{question_text}


MAXIMUM DEFAULT MARKS:

{max_marks}


ADDITIONAL INSTRUCTIONS:

{instructions or "None"}


RELEVANT VTU TEXTBOOK REFERENCES:

{context if context else "No matching textbook references were retrieved."}


STUDENT ANSWER SHEET:

The attached document is the student's original answer sheet.

EVALUATION REQUIREMENTS:

1. Identify each attempted question.
2. Match answers to the correct question numbers.
3. Read the student's handwriting carefully.
4. Award marks based on correctness and completeness.
5. Identify correct concepts.
6. Identify missing concepts.
7. Identify incorrect explanations.
8. Give a clear reason for every deduction.
9. Use printed question marks whenever available.
10. Do not invent answers or award marks for unreadable content.

REPORT FORMAT:

A. QUESTION-WISE EVALUATION

For every attempted question show:

- Question number
- Question
- Student's answer (brief summary)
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

Give constructive feedback.

IMPORTANT:

Be fair and objective.

Do not assume unreadable content is correct.

Clearly distinguish textbook-supported feedback
from general evaluation.

This is an AI practice evaluation,
not an official VTU result.
"""

                    evaluation_response = client.models.generate_content(

                        model=GEMINI_MODEL,

                        contents=[

                            upload_to_gemini(question_paper),

                            upload_to_gemini(answer_sheet),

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


                st.markdown("---")

                st.success(
                    "Evaluation completed successfully!"
                )

                st.header(
                    "📊 Your Evaluation Report"
                )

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

                st.error(
                    f"Evaluation failed: {e}"
                )

                st.info(
                    "Check your Gemini model access, "
                    "API quota, document size and file format."
                )


    # STUDENT HISTORY

    st.markdown("---")

    st.subheader(
        "🗂️ Your Evaluation History"
    )

    history = get_history(
        user["email"]
    )

    if history:

        for question, score, created in history:

            st.write(
                f"📄 {question} | {score} | {created}"
            )

    else:

        st.caption(
            "No evaluation history yet."
        )


# ============================================================
# 16. GENERATE PDF NOTES
# ============================================================

elif page == "Generate PDF Notes":

    st.header(
        "📄 Generate VTU Study Notes"
    )

    question = st.text_area(
        "Enter questions separated by new lines"
    )

    marks = st.selectbox(
        "Marks per question",
        [2, 5, 8, 10]
    )

    if st.button(
        "Generate Study Notes"
    ):

        if not question.strip():

            st.warning(
                "Enter your questions."
            )

        else:

            questions = [
                q.strip()
                for q in question.split("\n")
                if q.strip()
            ]

            output = []

            progress = st.progress(0)

            for i, q in enumerate(questions):

                results = hybrid_retrieve(q)

                if results:

                    context, sources = format_context(
                        results
                    )

                    prompt = f"""
Generate a VTU exam answer for {marks} marks.

Use textbook content only.

Include suitable headings and explanations.

TEXTBOOK:
{context}

QUESTION:
{q}
"""

                    answer = generate_answer(prompt)

                else:

                    answer = (
                        "No relevant textbook content found."
                    )

                output.append(
                    f"QUESTION {i+1}\n{q}\n\n{answer}"
                )

                progress.progress(
                    (i+1)/len(questions)
                )

            final_notes = "\n\n".join(output)

            st.markdown(final_notes)

            st.download_button(
                "Download Study Notes",
                data=final_notes,
                file_name="VTU_Study_Notes.txt",
                mime="text/plain"
            )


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
            "Only authorized administrators can manage textbooks."
        )

        st.stop()


    st.header(
        "📚 Textbook Management"
    )

    st.metric(
        "Total Indexed Chunks",
        collection.count()
    )

    st.markdown("---")

    subject = st.text_input(
        "Subject Name / Code"
    )

    uploaded_pdf = st.file_uploader(
        "Upload VTU Textbook PDF",
        type=["pdf"],
        key="textbook_pdf"
    )

    if st.button(
        "📥 Index Textbook",
        type="primary"
    ):

        if not uploaded_pdf:

            st.warning(
                "Upload a PDF."
            )

        else:

            try:

                with st.spinner(
                    "Processing textbook..."
                ):

                    pdf = fitz.open(
                        stream=uploaded_pdf.getvalue(),
                        filetype="pdf"
                    )

                    texts = []
                    metadata = []
                    ids = []

                    for page_no, page in enumerate(
                        pdf,
                        start=1
                    ):

                        content = page.get_text(
                            "text"
                        )

                        if not content.strip():
                            continue

                        chunk_size = 1000
                        overlap = 200

                        for start in range(
                            0,
                            len(content),
                            chunk_size-overlap
                        ):

                            chunk = content[
                                start:start+chunk_size
                            ].strip()

                            if not chunk:
                                continue

                            cid = hashlib.sha256(
                                f"{uploaded_pdf.name}_{page_no}_{chunk}".encode()
                            ).hexdigest()

                            texts.append(chunk)

                            metadata.append({

                                "book": uploaded_pdf.name,

                                "subject": subject or "VTU Subject",

                                "page": page_no

                            })

                            ids.append(cid)


                    if not texts:

                        st.error(
                            "No extractable text found. "
                            "The PDF may contain scanned pages."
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

                                metadatas=metadata[start:start+64]

                            )


                        load_system.clear()

                        st.success(
                            f"Successfully indexed {len(ids)} chunks."
                        )

                        st.rerun()


            except Exception as e:

                st.error(
                    f"Textbook indexing failed: {e}"
                )


    st.markdown("---")

    st.subheader(
        "Indexed Textbooks"
    )

    all_data = collection.get(
        include=["metadatas"]
    )

    books = {}

    for meta in all_data["metadatas"]:

        name = meta.get(
            "book",
            "VTU Textbook"
        )

        books[name] = books.get(name, 0) + 1


    if books:

        for name, count in books.items():

            st.write(
                f"📘 {name} — {count} chunks"
            )

        selected = st.selectbox(
            "Select textbook to delete",
            list(books.keys())
        )

        if st.button(
            "Delete Selected Textbook"
        ):

            collection.delete(
                where={"book": selected}
            )

            load_system.clear()

            st.success(
                "Textbook deleted."
            )

            st.rerun()

    else:

        st.info(
            "No textbooks indexed yet."
        )
