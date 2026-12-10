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
# PAGE CONFIG + THEME
# ============================================================
st.set_page_config(page_title="VTU AI Campus Assistant", page_icon="🎓", layout="wide")

st.markdown("""
<style>
.stApp { background:#171615; color:#f3f1ef; }
[data-testid="stSidebar"] { background:#211f1e; border-right:1px solid #393635; }
h1,h2,h3 { color:#f5f2ef !important; }
p, label, .stCaption { color:#d2ceca; }
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
    background:#2b2927 !important; color:#f5f2ef !important;
    border:1px solid #514d49 !important; border-radius:9px !important;
}
.stButton > button, .stFormSubmitButton > button {
    background:linear-gradient(100deg,#d64b65,#c93450) !important;
    color:white !important; border:0 !important; border-radius:9px !important;
    padding:0.55rem 1.15rem !important; font-weight:600 !important;
}
.stButton > button:hover, .stFormSubmitButton > button:hover { filter:brightness(1.12); }
div[data-testid="stFileUploader"] section {
    background:#242220; border:1px dashed #c94b63; border-radius:12px;
}
div[data-testid="stFileUploader"] small { color:#d4cfca !important; }
.vtu-login-card {
    max-width:560px; margin:5vh auto 0; padding:2.2rem 2.4rem;
    background:#211f1e; border:1px solid #45403d; border-radius:18px;
    box-shadow:0 15px 50px rgba(0,0,0,.28);
}
.vtu-brand { text-align:center; font-size:2rem; font-weight:800; margin-bottom:.3rem; }
.vtu-sub { text-align:center; color:#aaa39d; margin-bottom:1.7rem; }
.vtu-upload-card {
    background:#242220; border:1px solid #514943; border-radius:13px;
    padding:1rem 1.2rem; margin:.5rem 0 1rem;
}
div[data-testid="stMetric"] { background:#242220; padding:12px; border-radius:10px; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# USER AUTHENTICATION (SQLite + PBKDF2 password hashing)
# ============================================================
AUTH_DB = os.environ.get("AUTH_DB_PATH", "vtu_users.db")

def auth_db():
    with sqlite3.connect(AUTH_DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS evaluation_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT NOT NULL,
            question TEXT,
            score TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")

def hash_password(password, salt=None):
    salt = salt or os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 310000).hex()
    return digest, salt

def create_user(name, email, password):
    password_hash, salt = hash_password(password)
    try:
        with sqlite3.connect(AUTH_DB) as conn:
            conn.execute("INSERT INTO users(name,email,password_hash,salt) VALUES(?,?,?,?)",
                         (name.strip(), email.strip().lower(), password_hash, salt))
        return True, "Account created. You can now log in."
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists."

def verify_user(email, password):
    with sqlite3.connect(AUTH_DB) as conn:
        row = conn.execute(
            "SELECT name,email,password_hash,salt FROM users WHERE email=? COLLATE NOCASE",
