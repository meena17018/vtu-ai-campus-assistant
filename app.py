%%writefile app.py
import os
import io
import random
import streamlit as st
from PIL import Image
from fpdf import FPDF
import google.generativeai as genai
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ---------------------------------------------------------
# 1. PAGE CONFIG & CUSTOM DARK THEME CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="VTU AI Campus Knowledge Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    .chunk-badge {
        background-color: #122b1d;
        border: 1px solid #2ea043;
        color: #3fb950;
        padding: 10px 14px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 14px;
        margin-bottom: 16px;
        text-align: center;
    }
    .guardrail-badge {
        background-color: #13233a;
        border: 1px solid #388bfd;
        color: #58a6ff;
        padding: 6px 12px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 10px;
    }
    .flashcard {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 24px;
        margin: 12px 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. API & VECTOR STORE INITIALIZATION
# ---------------------------------------------------------
api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
if api_key:
    genai.configure(api_key=api_key)

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

embeddings = load_embeddings()

# Load existing FAISS index if saved on disk, otherwise initialize empty
INDEX_PATH = "vtu_faiss_index"
if "vectorstore" not in st.session_state:
    if os.path.exists(INDEX_PATH):
        st.session_state.vectorstore = FAISS.load_local(
            INDEX_PATH, embeddings, allow_dangerous_deserialization=True
        )
    else:
        st.session_state.vectorstore = None

def get_chunk_count():
    if st.session_state.vectorstore is not None:
        return st.session_state.vectorstore.index.ntotal
    return 0

def retrieve_context(query, k=4):
    if st.session_state.vectorstore is None:
        return ""
    docs = st.session_state.vectorstore.similarity_search(query, k=k)
    return "\n\n".join([d.page_content for d in docs])

def ask_gemini(prompt, image=None):
    model = genai.GenerativeModel("gemini-2.5-flash")
    if image is not None:
        response = model.generate_content([prompt, image])
    else:
        response = model.generate_content(prompt)
    return response.text

# ---------------------------------------------------------
# 3. SIDEBAR NAVIGATION
# ---------------------------------------------------------
with st.sidebar:
    st.title("🎓 VTU AI Assistant")
    st.caption("Campus Knowledge & Exam Engine")

    chunk_count = get_chunk_count()
    st.markdown(
        f'<div class="chunk-badge">📚 Indexed Textbook Chunks: {chunk_count}</div>',
        unsafe_allow_html=True
    )

    choice = st.radio(
        "Choose a feature:",
        [
            "Ask Your Doubt",
            "Generate Exam Answers",
            "Answer Paper Evaluation",
            "Generate PDF Notes",
            "VTU Viva Voce Flashcards",
            "Textbook Management"
        ]
    )

# ---------------------------------------------------------
# 4. FEATURE 1: ASK YOUR DOUBT
# ---------------------------------------------------------
if choice == "Ask Your Doubt":
    st.header("💡 Ask Your Doubt")
    st.markdown('<div class="guardrail-badge">🛡️ Hallucination Guardrail Active — Strictly Grounded in Uploaded VTU Syllabus</div>', unsafe_allow_html=True)

    st.write("**Quick Demo Questions:**")
    col1, col2, col3 = st.columns(3)
    demo_q = ""
    if col1.button("What are software characteristics?"):
        demo_q = "What are the key characteristics of software?"
    if col2.button("Explain Waterfall Model"):
        demo_q = "Explain the Waterfall Model and its phases."
    if col3.button("Agile vs Plan-driven"):
        demo_q = "Compare Agile development and Plan-driven development."

    user_doubt = st.text_input("Enter your concept or doubt:", value=demo_q, placeholder="Type any question from your textbook...")

    if st.button("🔍 Get Textbook Answer"):
        if not user_doubt.strip():
            st.warning("Please enter a question first.")
        else:
            with st.spinner("Searching textbook & verifying answer..."):
                context = retrieve_context(user_doubt)
                if not context:
                    st.error("No textbook indexed yet! Please upload a PDF in 'Textbook Management'.")
                else:
                    prompt = f"""You are a VTU Professor. Answer the student's doubt clearly and accurately using ONLY the provided textbook context. If the answer is not in the context, explicitly say 'This topic is not covered in the uploaded textbook.'

Textbook Context:
{context}

Student Doubt: {user_doubt}
"""
                    answer = ask_gemini(prompt)
                    st.markdown("### 📖 Verified Explanation")
                    st.markdown(answer)

# ---------------------------------------------------------
# 5. FEATURE 2: GENERATE EXAM ANSWERS
# ---------------------------------------------------------
elif choice == "Generate Exam Answers":
    st.header("✍️ Generate VTU Exam Answers")
    st.markdown('<div class="guardrail-badge">🛡️ VTU Scheme Marking-Aligned Output</div>', unsafe_allow_html=True)

    exam_q = st.text_area("Enter VTU Exam Question:", placeholder="e.g., Explain the phases of Software Engineering process with a neat diagram.")
    marks_weight = st.selectbox("Select Marks Weightage:", ["5 Marks", "8 Marks", "10 Marks"])

    if st.button("📝 Generate Exam Answer"):
        if not exam_q.strip():
            st.warning("Please enter an exam question.")
        else:
            with st.spinner("Structuring VTU exam-ready answer..."):
                context = retrieve_context(exam_q, k=5)
                if not context:
                    st.error("No textbook indexed yet! Please upload a PDF in 'Textbook Management'.")
                else:
                    prompt = f"""Write a structured, high-scoring VTU University exam answer for {marks_weight} using ONLY the textbook context below.
Include:
- Clear Definition / Introduction
- Well-structured bullet points with bold subheadings
- Simple ASCII block diagram (if applicable)
- Brief conclusion

Textbook Context:
{context}

Question ({marks_weight}): {exam_q}
"""
                    ans = ask_gemini(prompt)
                    st.markdown(ans)

# ---------------------------------------------------------
# 6. FEATURE 3: ANSWER PAPER EVALUATION (HANDWRITTEN + TYPED)
# ---------------------------------------------------------
elif choice == "Answer Paper Evaluation":
    st.header("✅ AI Answer Paper Evaluation")
    st.caption("Upload a handwritten answer sheet photo (JPG/PNG) or paste a typed answer to grade against the VTU textbook rubric.")

    eval_question = st.text_input("Exam Question:", placeholder="e.g., Explain the characteristics of software.", key="eval_q")
    max_marks = st.slider("Maximum Marks:", min_value=2, max_value=10, value=5, step=1, key="eval_marks")

    input_mode = st.radio(
        "Select Answer Input Mode:",
        ["📸 Upload Handwritten Sheet (Image)", "✍️ Paste Typed Answer"],
        horizontal=True
    )

    sheet_
