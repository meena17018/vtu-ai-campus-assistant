import os
import re
import io
import hashlib
import hmac
import sqlite3
import zipfile

import streamlit as st
import chromadb
import fitz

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
# 2. PROFESSIONAL DARK THEME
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

h1, h2, h3, h4 {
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
    background: linear-gradient(145deg, #242C4D, #172A42, #172238);
    border: 1px solid #394666;
    border-radius: 22px;
    padding: 35px;
    min-height: 480px;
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
}

.upload-card {
    background: #1C2639;
    border: 1px solid #405170;
    border-radius: 15px;
    padding: 18px;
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

hr {
    border-color: #35415A;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. STUDENT AUTHENTICATION
# ============================================================

AUTH_DB = os.environ.get("AUTH_DB_PATH", "vtu_users.db")


def initialize_database():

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


initialize_database()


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
        WHERE email=? COLLATE NOCASE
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


# ============================================================
# 4. LOGIN AND SIGNUP
# ============================================================

if "authenticated_user" not in st.session_state:
    st.session_state.authenticated_user = None

if "auth_view" not in st.session_state:
    st.session_state.auth_view = "login"


def render_auth():

    left, right = st.columns([1.1, 1], gap="large")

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
                📚 &nbsp; Ask doubts using VTU textbooks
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
                YOUR ACCOUNT · YOUR LEARNING · YOUR PROGRESS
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
                    type="password"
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

                    st.error("Incorrect email or password.")

            st.markdown("---")

            st.write("New to VTU Campus Knowledge Assistant?")

            if st.button(
                "Create Student Account",
                use_container_width=True
            ):

                st.session_state.auth_view = "signup"
                st.rerun()

        else:

            st.title("Create Your Account 👋")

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

                    st.error("Complete all fields.")

                elif not re.match(
                    r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
                    email.strip()
                ):

                    st.error("Enter a valid email address.")

                elif len(password) < 8:

                    st.error("Password must contain at least 8 characters.")

                elif password != confirm:

                    st.error("Passwords do not match.")

                elif create_user(name, email, password):

                    st.success("Account created successfully!")

                    st.session_state.auth_view = "login"
                    st.rerun()

                else:

                    st.error("Email already registered.")

            if st.button("← Back to Login"):

                st.session_state.auth_view = "login"
                st.rerun()


if not st.session_state.authenticated_user:

    render_auth()
    st.stop()


user = st.session_state.authenticated_user


# ============================================================
# 5. RAG SYSTEM CONFIGURATION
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

    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:

        try:
            api_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            api_key = ""

    if not api_key:

        raise RuntimeError(
            "GEMINI_API_KEY is missing. Configure Streamlit Secrets."
        )

    client = genai.Client(api_key=api_key)

    return model, collection, client


model, collection, client = load_system()

GEMINI_MODEL = os.environ.get(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)


# ============================================================
# 6. FRESH TEXTBOOK DATA
# ============================================================

STOPWORDS = {
    "what", "is", "are", "the", "a", "an", "of",
    "in", "to", "for", "and", "or", "explain",
    "define", "describe", "discuss", "write",
    "note", "on", "with", "between", "difference",
    "short", "notes", "vtu", "question", "how", "why"
}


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

    bm25 = BM25Okapi(tokenized) if tokenized else None

    return documents, metadatas, bm25


def hybrid_retrieve(query, top_k=6):

    documents, metadatas, bm25 = load_textbook_data()

    if not query.strip() or collection.count() == 0:

        return [], 0.0

    combined = {}

    vector = model.encode(
        query,
        normalize_embeddings=True
    )

    semantic = collection.query(
        query_embeddings=[vector.tolist()],
        n_results=min(10, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    docs = (semantic.get("documents") or [[]])[0]
    metas = (semantic.get("metadatas") or [[]])[0]
    distances = (semantic.get("distances") or [[]])[0]

    best_distance = 1.0

    for i, doc in enumerate(docs):

        distance = distances[i]

        best_distance = min(best_distance, distance)

        if distance <= 0.72 or i < 3:

            combined[doc[:160]] = {
                "text": doc,
                "metadata": metas[i] or {}
            }

    if bm25 and documents:

        tokens = [
            word for word in re.findall(r"\w+", query.lower())
            if word not in STOPWORDS and len(word) > 2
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

                    combined[doc[:160]] = {
                        "text": doc,
                        "metadata": metadatas[idx] or {}
                    }

    similarity = round(
        max(0, (1 - best_distance) * 100),
        1
    )

    return list(combined.values())[:top_k], similarity


# ============================================================
# 7. TEXTBOOK CONTEXT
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

        text = item["text"]

        context += f"""
SOURCE {i}
Book: {book}
Subject: {subject}
Page: {page}
Content:
{text}

"""

        sources.append((book, subject, page, text))

    return context, sources


# ============================================================
# 8. GEMINI GENERATION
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

        raise RuntimeError("Gemini returned an empty response.")

    return response.text.strip()


def show_sources(sources):

    with st.expander("📚 View Textbook References"):

        for book, subject, page, text in sources:

            st.markdown(
                f"**{book} | {subject} | Page {page}**"
            )

            st.write(text)


# ============================================================
# 9. PDF GENERATION
# ============================================================

def create_pdf(content, title="VTU Study Notes"):

    pdf = fitz.open()

    page = pdf.new_page()

    page.insert_text(
        (45, 45),
        title,
        fontsize=17
    )

    y = 80

    for paragraph in content.splitlines():

        if y > 740:

            page = pdf.new_page()
            y = 45

        remaining = paragraph

        while remaining:

            rect = fitz.Rect(45, y, 550, 780)

            result = page.insert_textbox(
                rect,
                remaining,
                fontsize=10,
                lineheight=1.4
            )

            if result >= 0:
                y += max(18, 12 * (remaining.count("\n") + 1))
                break

            words = remaining.split()

            if len(words) < 2:
                y += 15
                break

            midpoint = len(words) // 2

            first = " ".join(words[:midpoint])

            page.insert_textbox(
                fitz.Rect(45, y, 550, y + 45),
                first,
                fontsize=10
            )

            remaining = " ".join(words[midpoint:])
            y += 35

    data = pdf.tobytes()

    pdf.close()

    return data


# ============================================================
# 10. FILE UTILITIES
# ============================================================

MAX_UPLOAD_SIZE = 20 * 1024 * 1024


def validate_upload(uploaded):

    if uploaded is None:
        return False

    if uploaded.size > MAX_UPLOAD_SIZE:

        st.error("Maximum upload size is 20 MB.")

        return False

    if uploaded.type not in [
        "application/pdf",
        "image/png",
        "image/jpeg"
    ]:

        st.error("Upload a PDF, PNG or JPG file.")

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

    text = "\n".join(
        page.get_text("text")
        for page in pdf
    )

    pdf.close()

    return text


# ============================================================
# 11. MAIN WEBSITE HEADER
# ============================================================

st.title("🎓 VTU Campus Knowledge Assistant")

st.caption(
    "Dual-Pane Grounded AI: Verbatim VTU Textbook Evidence "
    "+ Structured Synthesized Explanation."
)


# ============================================================
# 12. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🧭 Navigation")

st.sidebar.markdown(
    f"### Welcome, {user['name']}!"
)

st.sidebar.caption(user["email"])

if st.sidebar.button("Logout", use_container_width=True):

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
        placeholder="e.g., Define AI or Explain Software Project Management",
        key="doubt_question"
    )

    if st.button(
        "✨ Generate Dual Answer",
        type="primary"
    ):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner("Generating your dual answer..."):

                    results, score = hybrid_retrieve(question)

                    if not results:

                        st.error(
                            "No relevant textbook content found."
                        )

                    else:

                        context, sources = format_context(results)

                        prompt = f"""
You are an expert VTU professor.

Answer the student's question using the retrieved
VTU textbook content as the factual foundation.

Provide:
1. Definition.
2. Clear explanation.
3. Important points.
4. Examples where supported.
5. Exam takeaway.

Do not invent textbook facts.

TEXTBOOK CONTENT:
{context}

QUESTION:
{question}
"""

                        answer = generate_answer(prompt)

                # Display both panels directly after generation.

                st.success(
                    f"Answer generated successfully | Match: {score}%"
                )

                left, right = st.columns(2, gap="large")

                with left:

                    st.subheader("📚 Exact Textbook Evidence")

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

                    st.subheader("🤖 AI-Synthesized Answer")

                    with st.container(border=True):

                        st.markdown(answer)

            except Exception as e:

                st.error(f"Answer generation failed: {e}")


# ============================================================
# 14. GENERATE EXAM ANSWERS
# ============================================================

elif page == "Generate Exam Answers":

    st.header("📝 Generate VTU Exam Answers")

    question = st.text_area(
        "Enter your exam question:",
        key="exam_question"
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

                with st.spinner("Preparing exam-ready answer..."):

                    results, score = hybrid_retrieve(question)

                    if not results:

                        st.error("No relevant textbook content found.")

                    else:

                        context, sources = format_context(results)

                        prompt = f"""
You are an experienced VTU examination answer writer.

Prepare a well-structured answer for {marks} marks.

Include:
- Definition
- Introduction
- Important points
- Explanation
- Examples where relevant
- Conclusion

Use textbook terminology.
Do not invent textbook facts.

TEXTBOOK:
{context}

QUESTION:
{question}
"""

                        answer = generate_answer(prompt)

                st.success("Exam answer generated.")

                st.markdown(answer)

                show_sources(sources)

            except Exception as e:

                st.error(f"Generation failed: {e}")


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
    <div class="upload-card">

        <div class="upload-heading">
            📄 Step 1 — Upload Question Paper
        </div>

        <div class="upload-description">
            Ask us to upload the question paper.
            Upload your original VTU question paper in PDF or image format.
        </div>

    </div>
    """, unsafe_allow_html=True)

    question_paper = st.file_uploader(
        "Question Paper",
        type=["pdf", "png", "jpg", "jpeg"],
        key="question_paper_upload"
    )

    if question_paper:

        st.success(
            f"Question paper uploaded: {question_paper.name}"
        )

        if question_paper.type.startswith("image/"):

            st.image(
                question_paper,
                caption="Question Paper Preview",
                use_container_width=True
            )

    st.markdown("""
    <div class="upload-card">

        <div class="upload-heading">
            📝 Step 2 — Upload Answer Sheet
        </div>

        <div class="upload-description">
            Upload your handwritten answer sheet.
            Make sure your handwriting and question numbers are readable.
        </div>

    </div>
    """, unsafe_allow_html=True)

    answer_sheet = st.file_uploader(
        "Handwritten Answer Sheet",
        type=["pdf", "png", "jpg", "jpeg"],
        key="answer_sheet_upload"
    )

    if answer_sheet:

        st.success(
            f"Answer sheet uploaded: {answer_sheet.name}"
        )

        if answer_sheet.type.startswith("image/"):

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
        "Additional Instructions (Optional)",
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
                    "Reading and evaluating your answer paper..."
                ):

                    # Extract question paper text internally.
                    # Never display this intermediate extraction.

                    question_text = extract_pdf_text(
                        question_paper
                    )

                    if not question_text.strip():

                        extraction_prompt = """
Read the attached question paper.

Extract every question and subquestion.

Preserve:
- Question numbering
- Subquestion numbering
- Printed marks
- Instructions

Do not solve questions.
Mark unreadable content as [unclear].
"""

                        extraction_response = client.models.generate_content(
                            model=GEMINI_MODEL,
                            contents=[
                                question_part,
                                extraction_prompt
                            ]
                        )

                        question_text = (
                            extraction_response.text or ""
                        )

                    if not question_text.strip():

                        raise RuntimeError(
                            "Could not read the question paper."
                        )

                    results, score = hybrid_retrieve(
                        question_text[:5000],
                        top_k=8
                    )

                    context, sources = format_context(results)

                    evaluation_prompt = f"""
You are an experienced VTU examination evaluator.

Evaluate the attached handwritten answer sheet
against the uploaded question paper.

QUESTION PAPER:
{question_text}

DEFAULT MARKS PER QUESTION:
{max_marks}

ADDITIONAL INSTRUCTIONS:
{instructions or "None"}

VTU TEXTBOOK REFERENCES:
{context if context else "No relevant textbook passages retrieved."}

EVALUATION REQUIREMENTS:

1. Identify each attempted question.
2. Match each answer with its question number.
3. Read handwritten answers carefully.
4. Award marks based on correctness and completeness.
5. Identify correct concepts.
6. Identify missing concepts.
7. Identify incorrect explanations.
8. Explain deductions.
9. Use printed question marks whenever available.
10. Do not award marks for unreadable or invisible content.

REPORT FORMAT:

A. QUESTION-WISE EVALUATION

For every question include:
- Question number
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
- How to improve exam presentation

D. FINAL FEEDBACK

Provide constructive feedback.

Do not invent textbook facts.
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
                    ).strip()

                    if not evaluation:

                        raise RuntimeError(
                            "Gemini returned an empty evaluation."
                        )

                st.success("Evaluation completed successfully!")

                st.markdown("---")

                st.subheader("📊 Your Evaluation Report")

                st.markdown(evaluation)

                save_evaluation(
                    user["email"],
                    question_paper.name,
                    "Evaluation completed"
                )

                st.download_button(
                    "⬇️ Download Evaluation Report",
                    data=evaluation,
                    file_name="VTU_Answer_Evaluation.txt",
                    mime="text/plain"
                )

                if sources:

                    show_sources(sources)

            except Exception as e:

                st.error(f"Evaluation failed: {e}")

                st.info(
                    "Check your Gemini API access, model availability, "
                    "file size and uploaded documents."
                )

    st.markdown("---")

    st.subheader("🗂️ Your Evaluation History")

    history = get_history(user["email"])

    if history:

        for question, score, created in history:

            st.caption(
                f"{created} | {question} | {score}"
            )

    else:

        st.info("No evaluation history yet.")


# ============================================================
# 16. GENERATE PDF NOTES
# ============================================================

elif page == "Generate PDF Notes":

    st.header("📄 Generate VTU Study Notes")

    st.caption(
        "Create your own question bank, generate answers "
        "and download them as a PDF."
    )

    if "pdf_questions" not in st.session_state:

        st.session_state.pdf_questions = []

    with st.form(
        "add_question_form",
        clear_on_submit=True
    ):

        question = st.text_input(
            "Enter your question:"
        )

        marks = st.selectbox(
            "Marks:",
            [2, 5, 8, 10]
        )

        submitted = st.form_submit_button(
            "➕ Add Question"
        )

        if submitted:

            if question.strip():

                st.session_state.pdf_questions.append({
                    "question": question.strip(),
                    "marks": marks
                })

                st.success("Question added.")

            else:

                st.warning("Enter a question.")

    questions = st.session_state.pdf_questions

    if questions:

        st.subheader(
            f"Your Questions ({len(questions)})"
        )

        for i, item in enumerate(questions):

            col1, col2 = st.columns([5, 1])

            col1.write(
                f"**Q{i+1}.** {item['question']} "
                f"({item['marks']} marks)"
            )

            if col2.button(
                "Remove",
                key=f"remove_question_{i}"
            ):

                st.session_state.pdf_questions.pop(i)
                st.rerun()

        col1, col2 = st.columns(2)

        generate = col1.button(
            "✨ Generate Answers & PDF",
            type="primary",
            use_container_width=True
        )

        clear = col2.button(
            "🗑️ Clear All",
            use_container_width=True
        )

        if clear:

            st.session_state.pdf_questions = []
            st.rerun()

        if generate:

            sections = []

            progress = st.progress(0)

            try:

                for i, item in enumerate(questions):

                    q = item["question"]
                    m = item["marks"]

                    results, score = hybrid_retrieve(q)

                    if not results:

                        answer = "No relevant textbook content found."

                    else:

                        context, sources = format_context(results)

                        prompt = f"""
Generate a VTU examination answer for {m} marks.

Include suitable headings, definitions,
important points and explanations.

Use the provided textbook content.
Do not invent facts.

TEXTBOOK:
{context}

QUESTION:
{q}
"""

                        answer = generate_answer(prompt)

                    sections.append(
                        f"QUESTION {i+1}: {q}\n\n"
                        f"MARKS: {m}\n\n"
                        f"{answer}"
                    )

                    progress.progress(
                        (i + 1) / len(questions)
                    )

                final_notes = "\n\n".join(sections)

                pdf_data = create_pdf(
                    final_notes,
                    "VTU Campus Knowledge Assistant - Study Notes"
                )

                st.success(
                    "Your study notes are ready!"
                )

                st.download_button(
                    "⬇️ Download Study Notes PDF",
                    data=pdf_data,
                    file_name="VTU_Study_Notes.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

                with st.expander("Preview Answers"):

                    st.markdown(final_notes)

            except Exception as e:

                st.error(f"PDF generation failed: {e}")

    else:

        st.info("Add your first question to begin.")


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
            "Textbook Management is restricted to administrators."
        )

        st.stop()

    st.header("📚 Textbook Management")

    st.caption(
        "Upload, index, view and delete your VTU textbooks."
    )

    # Always retrieve fresh metadata.

    all_data = collection.get(
        include=["metadatas"]
    )

    all_ids = all_data.get("ids") or []

    all_metas = all_data.get("metadatas") or []

    books = {}

    for chunk_id, meta in zip(all_ids, all_metas):

        meta = meta or {}

        name = (
            meta.get("book")
            or meta.get("book_title")
            or meta.get("source_file")
            or meta.get("filename")
            or "VTU Textbook"
        )

        books.setdefault(name, []).append(chunk_id)

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Indexed Chunks",
        collection.count()
    )

    col2.metric(
        "Indexed Textbooks",
        len(books)
    )

    st.markdown("---")

    left, right = st.columns(2, gap="large")

    # --------------------------------------------------------
    # UPLOAD TEXTBOOK
    # --------------------------------------------------------

    with left:

        st.subheader("➕ Upload New Textbook")

        subject = st.text_input(
            "Subject Name / Code:",
            placeholder="Example: Software Engineering (BCS501)"
        )

        uploaded_pdf = st.file_uploader(
            "Upload VTU Textbook PDF",
            type=["pdf"],
            key="textbook_upload"
        )

        if st.button(
            "📥 Index Textbook",
            type="primary"
        ):

            if not uploaded_pdf:

                st.warning("Upload a textbook first.")

            else:

                try:

                    with st.spinner(
                        "Extracting and indexing textbook..."
                    ):

                        pdf = fitz.open(
                            stream=uploaded_pdf.getvalue(),
                            filetype="pdf"
                        )

                        texts = []
                        metadatas = []
                        ids = []

                        book_name = uploaded_pdf.name

                        subject_name = (
                            subject.strip() or "VTU Subject"
                        )

                        chunk_size = 1000
                        overlap = 200

                        for page_no, page in enumerate(
                            pdf,
                            start=1
                        ):

                            content = page.get_text("text")

                            if not content.strip():
                                continue

                            step = chunk_size - overlap

                            for start in range(
                                0,
                                len(content),
                                step
                            ):

                                chunk = content[
                                    start:start + chunk_size
                                ].strip()

                                if not chunk:
                                    continue

                                chunk_id = hashlib.sha256(
                                    (
                                        f"{book_name}_{page_no}_{chunk}"
                                    ).encode()
                                ).hexdigest()

                                texts.append(chunk)

                                metadatas.append({
                                    "book": book_name,
                                    "book_title": book_name,
                                    "source_file": book_name,
                                    "subject": subject_name,
                                    "page": page_no
                                })

                                ids.append(chunk_id)

                        pdf.close()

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

                            for start in range(
                                0,
                                len(ids),
                                64
                            ):

                                end = start + 64

                                collection.upsert(
                                    ids=ids[start:end],
                                    documents=texts[start:end],
                                    embeddings=vectors[start:end],
                                    metadatas=metadatas[start:end]
                                )

                            st.success(
                                f"Successfully indexed {book_name}: "
                                f"{len(ids)} chunks."
                            )

                            st.rerun()

                except Exception as e:

                    st.error(
                        f"Textbook indexing failed: {e}"
                    )

    # --------------------------------------------------------
    # VIEW AND DELETE TEXTBOOKS
    # --------------------------------------------------------

    with right:

        st.subheader("🗑️ Manage Indexed Textbooks")

        if books:

            for name, ids in books.items():

                with st.container(border=True):

                    st.markdown(f"**📘 {name}**")

                    st.caption(
                        f"{len(ids)} indexed chunks"
                    )

            st.markdown("---")

            selected = st.selectbox(
                "Select textbook to delete:",
                sorted(books.keys()),
                key="delete_book_select"
            )

            confirm = st.checkbox(
                f"Confirm permanent deletion of {selected}",
                key="confirm_delete"
            )

            if st.button(
                "🗑️ Delete Selected Textbook",
                disabled=not confirm
            ):

                try:

                    # Re-read current data before deletion.

                    fresh = collection.get(
                        include=["metadatas"]
                    )

                    ids_to_delete = []

                    for chunk_id, meta in zip(
                        fresh["ids"],
                        fresh["metadatas"]
                    ):

                        meta = meta or {}

                        stored_name = (
                            meta.get("book")
                            or meta.get("book_title")
                            or meta.get("source_file")
                            or meta.get("filename")
                            or "VTU Textbook"
                        )

                        if stored_name == selected:

                            ids_to_delete.append(chunk_id)

                    if ids_to_delete:

                        for start in range(
                            0,
                            len(ids_to_delete),
                            500
                        ):

                            collection.delete(
                                ids=ids_to_delete[start:start + 500]
                            )

                        st.success(
                            f"Successfully deleted {selected}. "
                            f"{len(ids_to_delete)} chunks removed."
                        )

                        st.rerun()

                    else:

                        st.warning(
                            "No matching textbook chunks found."
                        )

                except Exception as e:

                    st.error(
                        f"Deletion failed: {e}"
                    )

        else:

            st.info(
                "No textbooks indexed yet. Upload your first textbook."
            )


# ============================================================
# 18. FOOTER
# ============================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "🎓 VTU Campus Knowledge Assistant"
)

st.sidebar.caption(
    "Learn Smarter. Prepare Better. Achieve More."
)
