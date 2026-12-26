import io
import os
import re
import hmac
import hashlib
import sqlite3
import time
import requests
import secrets
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.arima.model import ARIMA

# ----------------------------- Page setup ------------------------------------
st.set_page_config(
    page_title="BizPredict | Revenue Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_NAME = "BizPredict"
BUSINESS_TYPES = [
    "Retail Shop", "Restaurant", "Grocery Store",
    "E-commerce", "Manufacturing", "Other"
]

# Render persistent disk: create a disk mounted at /var/data.
DATA_DIR = os.getenv("DATA_DIR", "/var/data")
try:
    os.makedirs(DATA_DIR, exist_ok=True)
    DB_PATH = os.path.join(DATA_DIR, "bizpredict_users.db")
    # Test that the selected location is writable.
    with open(os.path.join(DATA_DIR, ".write_test"), "w") as test_file:
        test_file.write("ok")
    os.remove(os.path.join(DATA_DIR, ".write_test"))
except OSError:
    DB_PATH = "bizpredict_users.db"

# ----------------------------- Styling ---------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root{--ink:#211f1a;--green:#344b35;--olive:#68764d;--brown:#60452f;--muted:#554b3f;--cream:#f7f1e7;--card:#fffdf8}
html,body,[class*="css"],.stApp{font-family:'DM Sans',sans-serif!important;color:var(--ink)!important}
.stApp,[data-testid="stAppViewContainer"]{background:var(--cream)!important;color:var(--ink)!important}
.block-container{max-width:1280px;padding-top:1.4rem;padding-bottom:3rem}
header[data-testid="stHeader"],[data-testid="stToolbar"]{display:none!important;height:0!important;visibility:hidden!important;pointer-events:none!important}
#MainMenu,footer{visibility:hidden!important}[data-testid="stSidebar"]{display:none}
/* Readable text: dark ink on every light surface. */
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,[data-testid="stMarkdownContainer"] span,
[data-testid="stWidgetLabel"] p,[data-testid="stCaptionContainer"] p,
.stText,[data-testid="stMetricLabel"],[data-testid="stMetricValue"],
[data-testid="stMetricDelta"],label,.stSelectbox,.stRadio,.stCheckbox,
[data-baseweb="select"] *,[data-baseweb="input"] *,[data-baseweb="textarea"] *{color:var(--ink)!important;opacity:1!important}
h1,h2,h3,h4,h5,h6{color:var(--green)!important}
.brand{font-size:1.5rem;font-weight:800;letter-spacing:-.7px;color:var(--green)!important;opacity:1!important}.brand span{color:var(--olive)!important}.nav-caption{color:var(--muted)!important;font-size:.82rem}
.hero{background:linear-gradient(135deg,#fffaf1 0%,#f1e4d0 100%);border:1px solid rgba(255,255,255,.9);border-radius:28px;padding:2.5rem;margin:1.2rem 0 1.5rem;box-shadow:0 12px 35px rgba(82,65,43,.07)}
.hero h1{font-size:clamp(2rem,4vw,3.2rem);line-height:1.12;margin:0 0 .8rem;color:#382d22!important}.hero p{color:#554b3f!important;font-size:1.05rem;max-width:760px;margin:0}
.eyebrow,.step-label{color:#52633e!important;font-size:.78rem;font-weight:800;letter-spacing:1.5px;text-transform:uppercase}
.soft-card{background:#fffdf8;border:1px solid #eee5d8;padding:1.4rem;border-radius:22px;min-height:145px;box-shadow:0 8px 22px rgba(82,65,43,.045)}
.login-wrap{max-width:480px;margin:2rem auto 0}.login-heading{text-align:center;margin-bottom:1.3rem}.login-heading h1{color:#382d22!important;font-size:2rem;margin-bottom:.35rem}.login-heading p{color:#554b3f!important}
[data-testid="stMetric"]{background:#fffdf8;border:1px solid #e5dccf;padding:15px;border-radius:16px}div[data-testid="stForm"]{background:#fffdf9;border:1px solid #e5dccf;padding:1.4rem;border-radius:22px}
.stButton>button,.stDownloadButton>button{border-radius:999px;font-weight:700;min-height:2.7rem}.stButton>button[kind="primary"]{background:#344b35!important;border:1px solid #344b35!important;color:#fff!important}.stButton>button[kind="primary"] *{color:#fff!important}.stButton>button[kind="secondary"]{background:#fffdf8!important;border:1px solid #d8cebf!important;color:#344b35!important}.stButton>button[kind="secondary"] *{color:#344b35!important}
[data-testid="stAlert"]{border-radius:14px}.footer{text-align:center;color:#554b3f!important;font-size:.82rem;padding:2rem 0 1rem}.muted{color:#554b3f!important}
.contact-panel{background:linear-gradient(135deg,#f1e2ca,#fff8ed);border:1px solid #fff;border-radius:28px;padding:1.8rem;box-shadow:0 10px 30px rgba(82,65,43,.06)}.contact-card{background:#fffdf9;border:1px solid #fff;border-radius:24px;padding:1.5rem;box-shadow:0 8px 24px rgba(82,65,43,.05)}.contact-kicker{color:#52633e!important;font-size:.76rem;font-weight:800;letter-spacing:1.4px}
div[data-testid="stTextInput"] input,div[data-testid="stTextArea"] textarea{border-radius:14px!important;background:#fff!important;color:#211f1a!important}input::placeholder,textarea::placeholder{color:#62584c!important;opacity:1!important}
/* Dark surfaces intentionally use white text. */
.dark-panel{background:#344b35!important;color:#fff!important;border-radius:20px;padding:1.2rem}.dark-panel *{color:#fff!important}
.assistant-launchers{display:flex;justify-content:flex-end;gap:10px;margin:1.4rem 0 .4rem}
.st-key-assistant-launchers{position:fixed!important;right:18px!important;bottom:18px!important;z-index:9999!important;width:125px!important;background:transparent!important}
.st-key-assistant-launchers button{width:48px;height:48px;min-height:48px;border-radius:50%!important;padding:0!important;font-size:19px!important;box-shadow:0 5px 16px rgba(45,55,35,.18)}
.dashboard-card{background:#fffdf8;border:1px solid #e8dfd2;border-radius:20px;padding:1.1rem 1.25rem;box-shadow:0 8px 22px rgba(82,65,43,.04)}
@media(max-width:800px){.block-container{padding-left:1rem;padding-right:1rem}.hero{padding:1.5rem}}

/* Contrast rules: preserve each section's background; change text only. */
/* Default and light surfaces use dark text. */
[data-testid="stAppViewContainer"] { color: #211f1a; }
[data-testid="stAppViewContainer"] .soft-card,
[data-testid="stAppViewContainer"] .dashboard-card,
[data-testid="stAppViewContainer"] .contact-card,
[data-testid="stAppViewContainer"] .contact-panel,
[data-testid="stAppViewContainer"] .hero,
[data-testid="stAppViewContainer"] [data-testid="stMetric"],
[data-testid="stAppViewContainer"] [data-testid="stAlert"],
[data-testid="stAppViewContainer"] [data-testid="stForm"] {
    color: #211f1a !important;
}
[data-testid="stAppViewContainer"] .soft-card *,
[data-testid="stAppViewContainer"] .dashboard-card *,
[data-testid="stAppViewContainer"] .contact-card *,
[data-testid="stAppViewContainer"] .contact-panel *,
[data-testid="stAppViewContainer"] .hero *,
[data-testid="stAppViewContainer"] [data-testid="stMetric"] *,
[data-testid="stAppViewContainer"] [data-testid="stAlert"] *,
[data-testid="stAppViewContainer"] [data-testid="stForm"] * {
    color: #211f1a !important;
    opacity: 1 !important;
}
/* Dark green panels keep their existing background and use white text. */
[data-testid="stAppViewContainer"] .dark-panel,
[data-testid="stAppViewContainer"] .dark-panel * {
    color: #ffffff !important;
    opacity: 1 !important;
}
[data-testid="stAppViewContainer"] .dark-panel svg,
[data-testid="stAppViewContainer"] .dark-panel svg * {
    fill: currentColor !important;
}
/* Streamlit text and data widgets sit on light surfaces. */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span,
[data-testid="stWidgetLabel"] *,
[data-testid="stCaptionContainer"] *,
[data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"] *,
[data-testid="stMetricDelta"] *,
[data-testid="stDataFrame"] *,
[data-testid="stTable"] * {
    color: #211f1a !important;
}
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] *,
[data-testid="stMultiSelect"] * {
    color: #211f1a !important;
}
[data-testid="stDataFrame"] { background: #fffdf8 !important; }
/* Button text follows its button background. */
.stButton > button[kind="primary"],
.stButton > button[kind="primary"] * {
    color: #ffffff !important;
}
.stButton > button[kind="secondary"],
.stButton > button[kind="secondary"] * {
    color: #344b35 !important;
}
/* Avoid forced text shadows or decorative contrast effects. */
[data-testid="stAppViewContainer"] * { text-shadow: none; } [data-testid*="primary"], [data-testid*="primary"] *, button[kind^="primary"] * { color: #ffffff !important; }
/* Keep every control light with dark text, even if the device is in dark mode. */
:root, .stApp { color-scheme: light; }
[data-baseweb="select"] > div,
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"],
[data-testid="stNumberInput"] button,
[data-testid="stFileUploaderDropzone"],
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea,
[data-testid="stChatMessage"],
[data-testid="stCode"] pre {
    background-color: #fffdf8 !important;
    color: #211f1a !important;
}
[data-testid="stFileUploaderDropzone"] *, [data-testid="stCode"] pre *,
[data-testid="stChatMessage"] * { color: #211f1a !important; }
[data-testid="stFileUploaderDropzone"] button { background: #fff !important; }
/* Info, success, warning and error boxes */
[data-testid="stAlert"] [data-baseweb="notification"],
[data-testid="stAlertContainer"] {
    background-color: #e9efe0 !important;
    border: 1px solid #c5d1b4 !important;
}
/* Dropdown menus and tooltips are drawn outside the app container */
[data-baseweb="popover"] > div, [data-baseweb="popover"] ul,
[data-baseweb="popover"] li, [data-baseweb="tooltip"],
[data-testid="stTooltipContent"] {
    background-color: #fffdf8 !important;
    color: #211f1a !important;
}
[data-baseweb="popover"] *, [data-testid="stTooltipContent"] * { color: #211f1a !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] {
    background-color: #e9efe0 !important;
}
/* Round, light chat and voice buttons */
.st-key-assistant-launchers button {
    min-width: 48px !important;
    background: #fffdf8 !important;
    border: 1px solid #c5d1b4 !important;
}


</style>
""", unsafe_allow_html=True)

# ----------------------------- Database / authentication ----------------------
DATABASE_URL = os.getenv("DATABASE_URL", "")
DB_ERRORS = (sqlite3.IntegrityError,)
if DATABASE_URL:
    import psycopg
    DB_ERRORS += (psycopg.IntegrityError,)

class PostgresConnection:
    """Lets the existing SQLite-style queries run on Postgres."""
    def __enter__(self):
        self.conn = psycopg.connect(DATABASE_URL)
        return self
    def __exit__(self, *error):
        return self.conn.__exit__(*error)
    def execute(self, query, params=None):
        query = query.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
        return self.conn.execute(query.replace("?", "%s"), params)
    def commit(self):
        self.conn.commit()

def get_connection():
    if DATABASE_URL:
        return PostgresConnection()
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                business_type TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL, email TEXT, rating INTEGER NOT NULL,
                message TEXT NOT NULL, created_at TEXT NOT NULL
            )
        """)
        conn.commit()

def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), 310000
    ).hex()
    return digest, salt

def create_user(name, email, password):
    password_hash, salt = hash_password(password)
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO users(name,email,password_hash,salt,created_at) VALUES(?,?,?,?,?)",
                (name.strip(), email.strip().lower(), password_hash, salt,
                 datetime.utcnow().isoformat(timespec="seconds"))
            )
            conn.commit()
        return True, "Account created. You can now log in."
    except DB_ERRORS:
        return False, "An account with this email already exists."

def authenticate(email, password):
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id,name,email,password_hash,salt,business_type FROM users WHERE email=?",
            (email.strip().lower(),)
        ).fetchone()
    if not row:
        return None
    candidate, _ = hash_password(password, row[4])
    if not hmac.compare_digest(candidate, row[3]):
        return None
    return {
        "id": row[0], "name": row[1], "email": row[2],
        "business_type": row[5]
    }

def google_user(email, name):
    email = email.strip().lower()
    query = "SELECT id,name,email,business_type FROM users WHERE email=?"
    with get_connection() as conn:
        row = conn.execute(query, (email,)).fetchone()
    if not row:
        create_user(name, email, secrets.token_urlsafe(32))
        with get_connection() as conn:
            row = conn.execute(query, (email,)).fetchone()
    return dict(zip(("id", "name", "email", "business_type"), row))

def google_ready():
    try:
        return "auth" in st.secrets
    except Exception:
        return False

def send_reset_code(email):
    email = email.strip().lower()
    url, token = os.getenv("MAIL_URL"), os.getenv("MAIL_TOKEN")
    if not url or not token:
        return False, "Password reset email is not set up yet."
    done = (True, "If this email is registered, a code has been sent. Check spam too.")
    with get_connection() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS resets (email TEXT PRIMARY KEY, code_hash TEXT, salt TEXT, sent DOUBLE PRECISION, attempts INTEGER)")
        known = conn.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone()
        last = conn.execute("SELECT sent FROM resets WHERE email=?", (email,)).fetchone()
    if not known or (last and time.time() - last[0] < 60):
        return done
    code = f"{secrets.randbelow(1000000):06d}"
    code_hash, salt = hash_password(code)
    try:
        reply = requests.post(url, timeout=30, json={
            "token": token, "to": email, "subject": "Your BizPredict reset code",
            "text": f"Your code is {code}. It expires in 10 minutes."})
        reply.raise_for_status()
        if reply.text.strip() != "ok":
            return False, "The email could not be sent. Please try again later."
    except requests.RequestException:
        return False, "The email could not be sent. Please try again later."
    with get_connection() as conn:
        conn.execute("INSERT INTO resets VALUES(?,?,?,?,0) ON CONFLICT(email) DO UPDATE SET code_hash=excluded.code_hash, salt=excluded.salt, sent=excluded.sent, attempts=0", (email, code_hash, salt, time.time()))
    return done

def reset_password(email, code, new_password):
    email = email.strip().lower()
    bad = (False, "Invalid or expired code.")
    if len(new_password) < 8:
        return False, "Use at least 8 characters."
    try:
        with get_connection() as conn:
            conn.execute("UPDATE resets SET attempts=attempts+1 WHERE email=?", (email,))
            row = conn.execute("SELECT code_hash,salt,sent,attempts FROM resets WHERE email=?", (email,)).fetchone()
        if not row or row[3] > 5 or time.time() - row[2] > 600:
            return bad
        if not secrets.compare_digest(hash_password(code.strip(), row[1])[0], row[0]):
            return bad
        password_hash, salt = hash_password(new_password)
        with get_connection() as conn:
            conn.execute("UPDATE users SET password_hash=?, salt=? WHERE email=?", (password_hash, salt, email))
            conn.execute("DELETE FROM resets WHERE email=?", (email,))
    except Exception:
        return bad
    return True, "Password changed. You can now log in."

def save_business_type(user_id, business_type):
    with get_connection() as conn:
        conn.execute("UPDATE users SET business_type=? WHERE id=?", (business_type, user_id))
        conn.commit()

def save_feedback(name, email, rating, message):
    with get_connection() as conn:
        conn.execute("INSERT INTO feedback(name,email,rating,message,created_at) VALUES(?,?,?,?,?)",
                     (name.strip(), email.strip().lower(), int(rating), message.strip(), datetime.utcnow().isoformat(timespec="seconds")))
        conn.commit()
    to = os.getenv("FEEDBACK_EMAIL")
    if to and os.getenv("MAIL_URL"):
        try:
            requests.post(os.getenv("MAIL_URL"), timeout=30, json={
                "token": os.getenv("MAIL_TOKEN"), "to": to, "replyTo": email.strip(),
                "subject": f"BizPredict feedback: {int(rating)}/5",
                "text": f"Name: {name}\nEmail: {email}\n\n{message}"})
        except requests.RequestException:
            pass  # the feedback is already saved in the database

def bizzy_answer(question):
    q=question.lower()
    rules=[
      (("upload","file","excel","csv","data"),"To upload data: log in, choose your business type, open Upload Data, select a CSV or Excel file, then match the date and revenue columns. At least 12 months are needed for forecasting."),
      (("forecast","predict","future","arima"),"After processing your data, open Forecast, choose 3, 6 or 12 months, then press Generate revenue forecast. Results are estimates based on your historical data."),
      (("business","category","type"),"Choose the category that best describes your business: Retail Shop, Restaurant, Grocery Store, E-commerce, Manufacturing or Other."),
      (("login","sign up","account","password"),"Choose Login in the top navigation. New users can select Sign Up, enter their name, email and password, then log in."),
      (("contact","support","help","feedback"),"Use the feedback form on this page to leave your name, rating and message. Feedback is saved in the app database; no support email is sent automatically."),
      (("voice","speak","audio","microphone"),"Use the Voice Guide below. Allow microphone access, press Start listening and ask how to upload data, create a forecast or contact support. Chrome and Edge are recommended.")]
    for words,answer in rules:
        if any(w in q for w in words): return answer
    return "I can guide you through account setup, business selection, uploading CSV or Excel data, generating forecasts and sending feedback. What would you like help with?"


def ai_business_answer(question, language="English", monthly=None, forecast=None, business_type=None):
    """Use Gemini when configured; otherwise return a clearly-labelled local help answer."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            import requests
            context = ""
            if monthly is not None and len(monthly):
                context = (
                    f"\nUser's business type: {business_type or 'Not specified'}."
                    f"\nUploaded monthly revenue total: {money(monthly['Revenue'].sum())}."
                )
                if "Expenses" in monthly.columns:
                    context += f"\nUploaded expenses total: {money(monthly['Expenses'].fillna(0).sum())}."
                if forecast is not None and len(forecast):
                    context += f"\nFirst forecast value: {money(forecast.iloc[0]['Forecast'])}."
            prompt = (
                "You are Bizzy, a careful and practical assistant inside BizPredict, "
                "a small-business revenue analysis and forecasting website. Answer questions "
                "about small-business operations, budgeting, pricing, inventory, marketing, "
                "cash flow, revenue analysis, forecasting, and how to use this website. "
                "Use plain, accessible language and step-by-step instructions when useful. "
                "Never claim to be a licensed accountant, lawyer, or financial adviser. "
                "Do not invent the user's data or promise guaranteed business outcomes. "
                f"Reply in {language}. If a question is unrelated to business or this website, "
                "politely say what topics you can help with.\n\n"
                f"Website/business context:{context}\n\nUser question: {question}"
            )
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                "gemini-2.5-flash:generateContent"
            )
            response = requests.post(
                url,
                params={"key": api_key},
                json={"contents": [{"parts": [{"text": prompt}]}],
                      "generationConfig": {"temperature": 0.4, "maxOutputTokens": 700}},
                timeout=25,
            )
            response.raise_for_status()
            data = response.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception:
            return ("I couldn't reach the AI service just now. Please check the API key and "
                    "internet connection, or try again in a moment.")
    return assistant_intent_answer(question, language)

def render_contact_page(prefill_name="", prefill_email=""):
    st.markdown("<section class='hero'><div class='eyebrow'>WE ARE HERE TO HELP</div><h1>Let's make business planning simpler.</h1><p>From setting up your workspace to understanding your revenue forecast, find the help you need right here.</p></section>",unsafe_allow_html=True)
    st.markdown('<div class="contact-panel">',unsafe_allow_html=True)
    a,b=st.columns([1.05,2.8],gap="large")
    with a:
        st.markdown("### How can we help?")
        st.write("Choose the kind of assistance you need and we’ll guide you to the right part of BizPredict.")
    with b:
        x,y=st.columns(2,gap="medium")
        with x:
            st.markdown('<div class="contact-card"><div class="contact-kicker">01 · BUSINESS SETUP</div><h3>Business onboarding</h3><p>Help choosing your business category and setting up your forecasting workspace.</p></div>',unsafe_allow_html=True)
            if st.button("Get setup help",key="contact_setup_help",use_container_width=True): st.session_state.bizzy_suggestion="How do I choose my business type?"
        with y:
            st.markdown('<div class="contact-card"><div class="contact-kicker">02 · DATA & FORECAST</div><h3>Forecast assistance</h3><p>Help preparing sales data, uploading files and understanding forecast results.</p></div>',unsafe_allow_html=True)
            if st.button("Get forecast help",key="contact_forecast_help",use_container_width=True): st.session_state.bizzy_suggestion="How do I upload data and generate a forecast?"
    st.markdown('</div>',unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="contact-panel">',unsafe_allow_html=True)
    a,b=st.columns([1.05,2.8],gap="large")
    with a:
        st.markdown("### Customer feedback")
        st.write("Tell us how we did. Your feedback helps us improve the experience.")
    with b:
        with st.form("bizpredict_feedback_form",clear_on_submit=True):
            rating=st.select_slider("Your rating",options=[1,2,3,4,5],value=5,format_func=lambda n:"★"*n+"☆"*(5-n))
            name=st.text_input("Your name",value=prefill_name,placeholder="Your name")
            email=st.text_input("Email address (optional)",value=prefill_email,placeholder="you@example.com")
            message=st.text_area("Your review or question",placeholder="Tell us how we can help...")
            submitted=st.form_submit_button("Submit feedback",type="primary")
        if submitted:
            if not name.strip() or not message.strip(): st.error("Please enter your name and feedback.")
            elif email.strip() and not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$",email.strip()): st.error("Please enter a valid email address.")
            else:
                save_feedback(name,email,rating,message)
                st.success("Thank you! Your feedback has been saved.")
    st.markdown('</div>',unsafe_allow_html=True)
    st.write("")
    # Contact Us intentionally has no floating chat or voice assistant.


VOICE_TEXT = {
    "English": {
        "welcome": "Hello! I am Bizzy. I can help you use BizPredict. You can ask me about choosing your business type, uploading data, opening your dashboard or generating a forecast.",
        "upload": "To upload your data, open Upload Data, choose your CSV or Excel file, then select the date and revenue columns. You need at least twelve months of data.",
        "forecast": "Open Forecast after uploading your data. Choose three, six or twelve months and select Generate revenue forecast.",
        "dashboard": "Your dashboard shows your revenue summary, monthly sales trend, recent records and forecast status.",
        "business": "Choose the business category that best describes your business, then save it to continue.",
        "fallback": "I can help with login, business setup, uploading sales data, dashboard information and revenue forecasts. Please ask one of these questions."
    },
    "తెలుగు": {
        "welcome": "నమస్కారం! నేను బిజ్జీ. బిజ్ ప్రిడిక్ట్ ఏఐ వెబ్‌సైట్ ఉపయోగించడంలో మీకు సహాయం చేస్తాను. వ్యాపార రకం ఎంచుకోవడం, డేటా అప్‌లోడ్ చేయడం, డ్యాష్‌బోర్డ్ చూడడం లేదా అంచనా రూపొందించడం గురించి అడగండి.",
        "upload": "డేటా అప్‌లోడ్ చేయడానికి అప్‌లోడ్ డేటా పేజీని తెరిచి, సి ఎస్ వి లేదా ఎక్సెల్ ఫైల్ ఎంచుకోండి. తేదీ మరియు ఆదాయం కాలమ్‌లను ఎంచుకోండి. కనీసం పన్నెండు నెలల డేటా అవసరం.",
        "forecast": "డేటా అప్‌లోడ్ చేసిన తర్వాత ఫోర్‌కాస్ట్ పేజీకి వెళ్లండి. మూడు, ఆరు లేదా పన్నెండు నెలలు ఎంచుకుని ఫోర్‌కాస్ట్ రూపొందించండి.",
        "dashboard": "డ్యాష్‌బోర్డ్‌లో మొత్తం ఆదాయం, నెలవారీ అమ్మకాల గ్రాఫ్, తాజా రికార్డులు మరియు అంచనా స్థితి కనిపిస్తాయి.",
        "business": "మీ వ్యాపారానికి సరిపోయే రకాన్ని ఎంచుకుని సేవ్ చేయండి.",
        "fallback": "లాగిన్, వ్యాపార రకం, డేటా అప్‌లోడ్, డ్యాష్‌బోర్డ్ మరియు ఆదాయ అంచనాలో నేను సహాయం చేయగలను. దయచేసి వీటిలో ఒక విషయం అడగండి."
    },
    "हिन्दी": {
        "welcome": "नमस्ते! मैं बिज़्ज़ी हूँ। मैं आपको BizPredict वेबसाइट इस्तेमाल करने में मदद करूँगा। व्यवसाय का प्रकार चुनने, डेटा अपलोड करने, डैशबोर्ड देखने या पूर्वानुमान बनाने के बारे में पूछें।",
        "upload": "डेटा अपलोड करने के लिए Upload Data पेज खोलें और CSV या Excel फ़ाइल चुनें। फिर तारीख और आय वाले कॉलम चुनें। कम से कम बारह महीनों का डेटा ज़रूरी है।",
        "forecast": "डेटा अपलोड करने के बाद Forecast पेज खोलें। तीन, छह या बारह महीने चुनें और Generate Revenue Forecast दबाएँ।",
        "dashboard": "डैशबोर्ड में कुल आय, महीने के हिसाब से बिक्री का चार्ट, हाल के रिकॉर्ड और पूर्वानुमान की स्थिति दिखती है।",
        "business": "अपने व्यवसाय के लिए सही श्रेणी चुनें और आगे बढ़ने के लिए उसे सेव करें।",
        "fallback": "मैं लॉगिन, व्यवसाय सेटअप, डेटा अपलोड, डैशबोर्ड और आय के पूर्वानुमान में मदद कर सकता हूँ। कृपया इनमें से कुछ पूछें।"
    },
    "தமிழ்": {
        "welcome": "வணக்கம்! நான் பிஸ்ஸி. BizPredict இணையதளத்தைப் பயன்படுத்த உங்களுக்கு உதவுவேன். வணிக வகையைத் தேர்வு செய்வது, தரவைப் பதிவேற்றுவது, டாஷ்போர்டைப் பார்ப்பது அல்லது கணிப்பை உருவாக்குவது பற்றி கேளுங்கள்.",
        "upload": "தரவைப் பதிவேற்ற Upload Data பக்கத்தைத் திறந்து CSV அல்லது Excel கோப்பைத் தேர்ந்தெடுக்கவும். தேதி மற்றும் வருவாய் நெடுவரிசைகளைத் தேர்ந்தெடுக்கவும். குறைந்தது பன்னிரண்டு மாதத் தரவு தேவை.",
        "forecast": "தரவைப் பதிவேற்றிய பிறகு Forecast பக்கத்தைத் திறக்கவும். மூன்று, ஆறு அல்லது பன்னிரண்டு மாதங்களைத் தேர்ந்தெடுத்து கணிப்பை உருவாக்கவும்.",
        "dashboard": "டாஷ்போர்டில் மொத்த வருவாய், மாதாந்திர விற்பனை வரைபடம், சமீபத்திய பதிவுகள் மற்றும் கணிப்பு நிலை காட்டப்படும்.",
        "business": "உங்கள் வணிகத்திற்குப் பொருத்தமான வகையைத் தேர்ந்தெடுத்து சேமிக்கவும்.",
        "fallback": "உள்நுழைவு, வணிக அமைப்பு, தரவு பதிவேற்றம், டாஷ்போர்டு மற்றும் வருவாய் கணிப்பில் நான் உதவ முடியும். இவற்றில் ஒன்றைக் கேளுங்கள்."
    }
}

def assistant_intent_answer(question, language):
    q = question.lower()
    key = "fallback"
    if any(w in q for w in ["upload", "file", "excel", "csv", "డేటా", "అప్", "தரவு", "பதிவேற்ற", "अपलोड", "डेटा"]): key = "upload"
    elif any(w in q for w in ["forecast", "predict", "future", "అంచనా", "கணிப்பு", "पूर्वानुमान"]): key = "forecast"
    elif any(w in q for w in ["dashboard", "డ్యాష్", "டாஷ்", "डैशबोर्ड"]): key = "dashboard"
    elif any(w in q for w in ["business", "category", "व्यापार", "வணிக", "వ్యాపార"]): key = "business"
    elif any(w in q for w in ["hello", "hi", "నమస్కారం", "வணக்கம்", "नमस्ते"]): key = "welcome"
    return VOICE_TEXT[language][key]


def render_page_assistants():
    """Two compact floating assistant controls on every page except Contact Us."""
    if st.session_state.page == "Contact Us":
        return
    if "show_bizzy_chat" not in st.session_state: st.session_state.show_bizzy_chat = False
    if "show_bizzy_voice" not in st.session_state: st.session_state.show_bizzy_voice = False

    st.markdown("""
    <style>
    .assistant-float-note {position:fixed;right:22px;bottom:20px;z-index:9990;color:#344b35;font-size:11px}
    </style>
    """, unsafe_allow_html=True)
    with st.container(key="assistant-launchers"):
        _, chat_col, voice_col = st.columns([1, .65, .65])
        with chat_col:
            if st.button("💬", key="global_bizzy_chat", help="Open Bizzy business assistant"):
                st.session_state.show_bizzy_chat = not st.session_state.show_bizzy_chat
                st.session_state.show_bizzy_voice = False
        with voice_col:
            if st.button("🎙️", key="global_bizzy_voice", help="Open multilingual voice assistant"):
                st.session_state.show_bizzy_voice = not st.session_state.show_bizzy_voice
                st.session_state.show_bizzy_chat = False

    if st.session_state.show_bizzy_chat:
        with st.container(border=True):
            st.markdown("### 💬 Ask Bizzy")
            lang = st.selectbox("Answer language", list(VOICE_TEXT.keys()), key="global_chat_language")
            question = st.text_area("Ask any question about your business or this website",
                                    key="global_assistant_question",
                                    placeholder="For example: How can I improve my restaurant's monthly sales?")
            if st.button("Ask Bizzy", key="global_assistant_ask", type="primary"):
                if question.strip():
                    current_monthly = st.session_state.get("monthly_data")
                    current_forecast = st.session_state.get("forecast_data")
                    answer = ai_business_answer(
                        question, lang, current_monthly, current_forecast,
                        st.session_state.get("business_type")
                    )
                    st.session_state["global_assistant_answer"] = answer
                else:
                    st.info("Please type your question.")
            if st.session_state.get("global_assistant_answer"):
                st.markdown(st.session_state["global_assistant_answer"])

    if st.session_state.show_bizzy_voice:
        with st.container(border=True):
            st.markdown("### 🎙️ Bizzy Voice Assistant")
            lang = st.selectbox("Choose your language",
                                list(VOICE_TEXT.keys()), key="global_voice_language")
            lang_codes = {"English":"en-IN", "తెలుగు":"te-IN", "हिन्दी":"hi-IN", "தமிழ்":"ta-IN"}
            st.caption("Record your question with the microphone control below. Then Bizzy will transcribe it and answer in your selected language.")
            audio_value = st.audio_input("Record your question", key="bizzy_voice_recording")
            if audio_value is not None:
                if st.button("Understand and answer", key="bizzy_voice_process", type="primary"):
                    try:
                        import speech_recognition as sr
                        import io
                        recognizer = sr.Recognizer()
                        with sr.AudioFile(io.BytesIO(audio_value.getvalue())) as source:
                            audio_data = recognizer.record(source)
                        spoken_question = recognizer.recognize_google(audio_data, language=lang_codes[lang])
                        st.success(f"You said: {spoken_question}")
                        current_monthly = st.session_state.get("monthly_data")
                        current_forecast = st.session_state.get("forecast_data")
                        answer = ai_business_answer(
                            spoken_question, lang, current_monthly, current_forecast,
                            st.session_state.get("business_type")
                        )
                        st.markdown("**Bizzy:** " + answer)
                        try:
                            from gtts import gTTS
                            speech = gTTS(text=answer, lang={"English":"en","తెలుగు":"te","हिन्दी":"hi","தமிழ்":"ta"}[lang])
                            audio_buffer = io.BytesIO()
                            speech.write_to_fp(audio_buffer)
                            audio_buffer.seek(0)
                            st.audio(audio_buffer, format="audio/mp3")
                        except Exception:
                            st.info("Text answer is ready. Speech playback could not be generated; check your internet connection.")
                    except ImportError:
                        st.error("Voice packages are missing. Run: pip install SpeechRecognition gTTS")
                    except Exception as exc:
                        st.error("I couldn't understand the recording. Please check microphone permission, speak clearly, and try again. Details: " + str(exc))
            st.caption("Microphone recording and speech recognition require browser permission and an internet connection. You can always type your question in the chat assistant.")

init_db()

# ----------------------------- State -----------------------------------------
defaults = {
    "user": None, "auth_mode": "Login", "page": "Login",
    "business_type": None, "monthly_data": None, "raw_rows": None,
    "source_name": None, "forecast_data": None, "model_order": None,
    "chat_history": []
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

def logout():
    for key in defaults:
        st.session_state[key] = defaults[key]
    if getattr(st.user, "is_logged_in", False):
        st.logout()
    st.rerun()

# ----------------------------- Data helpers ----------------------------------
def money(value):
    if pd.isna(value):
        return "—"
    return f"₹{value:,.0f}"

def find_column(columns, words):
    for col in columns:
        name = str(col).strip().lower()
        if any(word in name for word in words):
            return col
    return columns[0] if len(columns) else None

def load_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin-1")
    if name.endswith((".xlsx", ".xls")):
        uploaded_file.seek(0)
        return pd.read_excel(uploaded_file)
    raise ValueError("Please upload a CSV or Excel file.")

def prepare_monthly_data(raw, date_col, revenue_col, expense_col=None):
    df = raw.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
    df[revenue_col] = pd.to_numeric(
        df[revenue_col].astype(str).str.replace(r"[₹,$,\s]", "", regex=True),
        errors="coerce"
    )
    if expense_col and expense_col != "(Not provided)":
        df[expense_col] = pd.to_numeric(
            df[expense_col].astype(str).str.replace(r"[₹,$,\s]", "", regex=True),
            errors="coerce"
        )
    df = df.dropna(subset=[date_col, revenue_col])
    if df.empty:
        raise ValueError("No valid date and revenue rows were found. Check the selected columns.")
    df = df.sort_values(date_col).set_index(date_col)
    monthly = pd.DataFrame()
    monthly["Revenue"] = df[revenue_col].resample("MS").sum().fillna(0)
    if expense_col and expense_col != "(Not provided)":
        monthly["Expenses"] = df[expense_col].resample("MS").sum().fillna(0)
    else:
        monthly["Expenses"] = np.nan
    monthly.index.name = "Month"
    return monthly

def fit_forecast(series, steps):
    clean = pd.to_numeric(series, errors="coerce").astype(float).dropna()
    if len(clean) < 12:
        raise ValueError("At least 12 months of valid revenue data are required.")
    last_error = None
    for order in [(1, 1, 1), (1, 1, 0), (0, 1, 1)]:
        try:
            fitted = ARIMA(
                clean, order=order, enforce_stationarity=False,
                enforce_invertibility=False
            ).fit()
            result = fitted.get_forecast(steps=steps)
            ci = result.conf_int()
            future_index = pd.date_range(
                clean.index[-1] + pd.offsets.MonthBegin(1),
                periods=steps, freq="MS"
            )
            forecast = pd.DataFrame({
                "Forecast": np.maximum(np.asarray(result.predicted_mean), 0),
                "Lower": np.maximum(np.asarray(ci.iloc[:, 0]), 0),
                "Upper": np.maximum(np.asarray(ci.iloc[:, 1]), 0)
            }, index=future_index)
            forecast.index.name = "Month"
            return forecast, order
        except Exception as exc:
            last_error = exc
    raise ValueError(f"The forecasting model could not be fitted: {last_error}")

def build_insights(monthly, forecast):
    insights = []
    revenue = monthly["Revenue"].dropna()
    if len(revenue) >= 2 and revenue.iloc[-2] > 0:
        change = (revenue.iloc[-1] - revenue.iloc[-2]) / revenue.iloc[-2] * 100
        if change <= -10:
            insights.append(("warning", f"Revenue decreased by {abs(change):.1f}% in the latest month. Review sales activity and customer demand."))
        elif change >= 10:
            insights.append(("success", f"Revenue increased by {change:.1f}% in the latest month. Identify what contributed to the growth."))
        else:
            insights.append(("info", f"Revenue changed by {change:.1f}% compared with the previous month."))
    if monthly["Expenses"].notna().any():
        pe = monthly.dropna(subset=["Expenses"])
        if len(pe) >= 2 and pe["Expenses"].iloc[-1] > pe["Expenses"].iloc[-2] and pe["Revenue"].iloc[-1] <= pe["Revenue"].iloc[-2]:
            insights.append(("warning", "Expenses increased while revenue did not grow. Review recurring costs."))
        profit = pe["Revenue"] - pe["Expenses"]
        if len(profit) and profit.iloc[-1] < 0:
            insights.append(("warning", "The latest available month shows expenses higher than revenue. Review costs and pricing."))
    if forecast is not None:
        avg_future = forecast["Forecast"].mean()
        avg_recent = revenue.tail(3).mean()
        if avg_recent > 0 and avg_future < avg_recent * .9:
            insights.append(("warning", "The forecast average is below the recent three-month average. Consider a cautious budget."))
        elif avg_recent > 0 and avg_future > avg_recent * 1.1:
            insights.append(("success", "The forecast average is above the recent three-month average. Plan stock and costs carefully."))
    return insights or [("info", "Your data is ready. Continue monitoring revenue and expenses as new records become available.")]

def chatbot_answer(question, monthly, forecast, business_type):
    q = question.lower()
    revenue = monthly["Revenue"].dropna()
    expenses = monthly["Expenses"].dropna()
    if any(w in q for w in ["forecast", "future", "predict", "next month"]):
        if forecast is None:
            return "Generate a forecast first. At least 12 months of historical data are required."
        return f"For your {business_type.lower()}, the next forecast is {money(forecast.iloc[0]['Forecast'])}. The average over the selected period is {money(forecast['Forecast'].mean())}. These are estimates, not guarantees."
    if any(w in q for w in ["expense", "cost", "spend"]):
        return f"Total recorded expenses are {money(expenses.sum())}." if len(expenses) else "No expense column was included in your upload."
    if any(w in q for w in ["profit", "earning", "loss"]):
        if not len(expenses):
            return "Upload an Expenses column to calculate estimated profit (revenue minus expenses)."
        profit = (monthly["Revenue"] - monthly["Expenses"]).dropna()
        return f"Estimated profit across months with expense data is {money(profit.sum())}."
    if any(w in q for w in ["highest", "best month", "maximum"]):
        idx = revenue.idxmax()
        return f"Your highest-revenue month was {idx.strftime('%B %Y')} with {money(revenue.max())}."
    if any(w in q for w in ["lowest", "worst month", "minimum"]):
        idx = revenue.idxmin()
        return f"Your lowest-revenue month was {idx.strftime('%B %Y')} with {money(revenue.min())}."
    if any(w in q for w in ["total", "overall", "revenue"]):
        return f"Your total recorded revenue is {money(revenue.sum())}. Latest month revenue is {money(revenue.iloc[-1])}."
    return "Ask me about total revenue, highest sales month, expenses, estimated profit or your revenue forecast."

def make_excel(monthly, forecast):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        monthly.to_excel(writer, sheet_name="Historical Data")
        if forecast is not None:
            forecast.to_excel(writer, sheet_name="Revenue Forecast")
    output.seek(0)
    return output

# ----------------------------- Navigation ------------------------------------
if (not st.session_state.user and getattr(st.user, "is_logged_in", False)
        and st.user.get("email_verified")):
    st.session_state.user = google_user(st.user.email, st.user.get("name") or st.user.email)
    st.session_state.business_type = st.session_state.user["business_type"]
    st.session_state.page = "Dashboard" if st.session_state.business_type else "Business"

def top_nav():
    """Minimal public navigation; full product navigation appears after login."""
    if st.session_state.user:
        options = ["Dashboard", "Business", "Upload Data", "Forecast", "About Us", "Contact Us"]
        weights = [2.0, 1.0, 1.25, 1.0, 1.0, 1.0, 1.15]
    else:
        options = ["Login", "Sign Up"]
        weights = [3.2, 1.15, 1.15]

    cols = st.columns(weights, vertical_alignment="center")
    with cols[0]:
        st.markdown('<div class="brand">BizPredict</div>', unsafe_allow_html=True)
        st.markdown('<div class="nav-caption">Small Business Intelligence</div>', unsafe_allow_html=True)

    for i, option in enumerate(options, start=1):
        with cols[i]:
            active = (
                st.session_state.auth_mode == option
                if not st.session_state.user
                else st.session_state.page == option
            )
            if st.button(
                option,
                key=f"nav_{'user' if st.session_state.user else 'public'}_{option.lower().replace(' ', '_')}",
                type="primary" if active else "secondary",
                use_container_width=True,
            ):
                if st.session_state.user:
                    st.session_state.page = option
                else:
                    st.session_state.auth_mode = option
                    st.session_state.page = option
                st.rerun()
    st.divider()

top_nav()
render_page_assistants()

# ----------------------------- Public pages ----------------------------------
if not st.session_state.user:
    page = st.session_state.page
    if page in ("Home", "Login", "Sign Up"):
        st.markdown('<div class="login-wrap"><div class="login-heading"><div class="eyebrow">WELCOME TO BIZPREDICT</div><h1>Plan your business with clarity.</h1><p>Sign in or create an account to continue.</p></div></div>', unsafe_allow_html=True)
        mode = st.session_state.auth_mode
        _, center, _ = st.columns([1, 1.5, 1])
        with center:
            if mode == "Sign Up":
                with st.form("signup_form"):
                    name = st.text_input("Full name", placeholder="Your name")
                    email = st.text_input("Email address", placeholder="name@example.com")
                    password = st.text_input("Password", type="password", placeholder="At least 8 characters")
                    confirm = st.text_input("Confirm password", type="password")
                    submitted = st.form_submit_button("Create account", type="primary", use_container_width=True)
                if submitted:
                    if not name.strip() or not email.strip() or not password:
                        st.error("Please complete all fields.")
                    elif not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email.strip()):
                        st.error("Enter a valid email address.")
                    elif len(password) < 8:
                        st.error("Use a password with at least 8 characters.")
                    elif password != confirm:
                        st.error("Passwords do not match.")
                    else:
                        ok, message = create_user(name, email, password)
                        (st.success if ok else st.error)(message)
                        if ok:
                            st.session_state.auth_mode = "Login"
                if google_ready() and st.button("Sign up with Google", use_container_width=True):
                    st.login()
            else:
                with st.form("login_form"):
                    email = st.text_input("Email address", placeholder="name@example.com")
                    password = st.text_input("Password", type="password")
                    submitted = st.form_submit_button("Login", type="primary", use_container_width=True)
                if submitted:
                    user = authenticate(email, password)
                    if user:
                        st.session_state.user = user
                        st.session_state.business_type = user["business_type"]
                        st.session_state.page = "Business" if not user["business_type"] else "Dashboard"
                        st.success("Login successful.")
                        st.rerun()
                    else:
                        st.error("Incorrect email or password.")
                if google_ready() and st.button("Sign in with Google", use_container_width=True):
                    st.login()
                with st.expander("Forgot password?"):
                    reset_email = st.text_input("Registered email", key="reset_email")
                    if st.button("Send code"):
                        ok, message = send_reset_code(reset_email)
                        (st.success if ok else st.error)(message)
                    reset_code = st.text_input("6-digit code", key="reset_code")
                    new_password = st.text_input("New password", type="password", key="new_password")
                    if st.button("Change password"):
                        ok, message = reset_password(reset_email, reset_code, new_password)
                        (st.success if ok else st.error)(message)
        st.markdown('<div class="footer">Your password is stored as a salted PBKDF2 hash.</div>', unsafe_allow_html=True)

    st.markdown('<div class="footer">© 2026 BizPredict · Small Business Revenue Forecasting</div>', unsafe_allow_html=True)
    st.stop()

# ----------------------------- Authenticated pages ---------------------------
user = st.session_state.user
page = st.session_state.page

if page in ("Home", "Login", "Sign Up"):
    st.session_state.page = "Dashboard"
    st.rerun()

if page == "Business":
    st.markdown('<section class="hero"><div class="eyebrow">STEP 1 OF 3</div><h1>Tell us about your business.</h1><p>Choose the category that best describes your business. We will use this to label your forecasting workspace.</p></section>', unsafe_allow_html=True)
    selected = st.selectbox("What type of business do you operate?", BUSINESS_TYPES,
                            index=BUSINESS_TYPES.index(st.session_state.business_type)
                            if st.session_state.business_type in BUSINESS_TYPES else 0)
    descriptions = {
        "Retail Shop": "Track store sales, product demand and stock planning.",
        "Restaurant": "Understand food sales patterns and operating costs.",
        "Grocery Store": "Review regular sales patterns and inventory needs.",
        "E-commerce": "Analyze online order revenue and monthly performance.",
        "Manufacturing": "Monitor product sales and revenue trends.",
        "Other": "Use the general revenue forecasting workspace."
    }
    st.info(descriptions[selected])
    if st.button("Save business type and continue", type="primary"):
        save_business_type(user["id"], selected)
        st.session_state.business_type = selected
        st.session_state.user["business_type"] = selected
        st.session_state.page = "Upload Data"
        st.rerun()

elif page == "Upload Data":
    if not st.session_state.business_type:
        st.warning("Please select your business type first.")
        if st.button("Choose business type"):
            st.session_state.page = "Business"
            st.rerun()
        st.stop()
    st.markdown('<section class="hero"><div class="eyebrow">STEP 2 OF 3</div><h1>Upload your business data.</h1><p>Upload a CSV or Excel file containing historical dates and revenue or sales values. An expense column is optional.</p></section>', unsafe_allow_html=True)
    st.markdown("**Recommended columns**")
    st.code("Date,Revenue,Expenses\n2025-01-01,45000,28000\n2025-02-01,52000,31000\n2025-03-01,49000,29500", language="csv")
    uploaded_file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx", "xls"], key="business_upload")
    if uploaded_file:
        try:
            raw_df = load_file(uploaded_file)
            if raw_df.empty or len(raw_df.columns) < 2:
                st.error("The uploaded file needs at least two columns.")
                st.stop()
            st.success(f"File uploaded: {uploaded_file.name} · {len(raw_df):,} rows")
            st.subheader("Match your columns")
            columns = list(raw_df.columns)
            c1, c2, c3 = st.columns(3)
            with c1:
                date_default = find_column(columns, ["date", "day", "month", "time"])
                date_col = st.selectbox("Date column", columns, index=columns.index(date_default))
            with c2:
                revenue_default = find_column(columns, ["revenue", "sales", "income", "amount", "total"])
                revenue_col = st.selectbox("Revenue / sales column", columns, index=columns.index(revenue_default))
            with c3:
                expense_options = ["(Not provided)"] + columns
                expense_default = find_column(columns, ["expense", "cost", "spend"])
                expense_index = expense_options.index(expense_default) if expense_default in expense_options else 0
                expense_col = st.selectbox("Expenses column (optional)", expense_options, index=expense_index)
            if date_col == revenue_col or (expense_col != "(Not provided)" and expense_col in [date_col, revenue_col]):
                st.error("Date, revenue and expense columns must be different.")
            else:
                if st.button("Process data and continue to forecast", type="primary"):
                    monthly = prepare_monthly_data(raw_df, date_col, revenue_col, expense_col)
                    if len(monthly) < 12:
                        st.error(f"Only {len(monthly)} monthly periods were found. ARIMA forecasting requires at least 12 months.")
                    else:
                        st.session_state.monthly_data = monthly
                        st.session_state.raw_rows = len(raw_df)
                        st.session_state.source_name = uploaded_file.name
                        st.session_state.forecast_data = None
                        st.session_state.page = "Forecast"
                        st.success("Your data has been processed.")
                        st.rerun()
        except Exception as exc:
            st.error(f"Could not process this file: {exc}")
    st.caption("Your uploaded file remains in this active browser session. Re-upload it if you start a new session.")

elif page == "Forecast":
    monthly = st.session_state.monthly_data
    if monthly is None:
        st.warning("Upload and process your business data before opening the forecast.")
        if st.button("Go to Upload Data", type="primary"):
            st.session_state.page = "Upload Data"
            st.rerun()
        st.stop()

    st.markdown(f'<section class="hero"><div class="eyebrow">STEP 3 OF 3 · {st.session_state.business_type.upper()}</div><h1>Your business forecast.</h1><p>Explore your historical revenue, estimate future performance and review data-based business insights.</p></section>', unsafe_allow_html=True)
    horizon = st.selectbox("Forecast period", [3, 6, 12], format_func=lambda x: f"Next {x} months")
    if st.button("Generate revenue forecast", type="primary"):
        try:
            forecast, order = fit_forecast(monthly["Revenue"], horizon)
            st.session_state.forecast_data = forecast
            st.session_state.model_order = order
        except Exception as exc:
            st.error(f"Forecast unavailable: {exc}")

    forecast = st.session_state.forecast_data
    revenue = monthly["Revenue"].dropna()
    expenses = monthly["Expenses"].dropna()
    total_expenses = expenses.sum() if len(expenses) else np.nan
    profit = (monthly["Revenue"] - monthly["Expenses"]).dropna() if len(expenses) else pd.Series(dtype=float)
    total_profit = profit.sum() if len(profit) else np.nan

    st.subheader("Business overview")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total revenue", money(revenue.sum()))
    m2.metric("Total expenses", money(total_expenses))
    m3.metric("Estimated profit", money(total_profit))
    m4.metric("Months analyzed", len(monthly))

    tab1, tab2, tab3, tab4 = st.tabs(["Dashboard", "Forecast results", "Business insights", "Ask assistant"])
    with tab1:
        left, right = st.columns([1.5, 1])
        with left:
            fig = px.line(monthly.reset_index(), x="Month", y="Revenue", markers=True, title="Monthly revenue trend")
            fig.update_layout(height=360, yaxis_title="Revenue (₹)", xaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("#### Latest recorded month")
            st.metric("Revenue", money(revenue.iloc[-1]))
            st.write(f"**Month:** {revenue.index[-1].strftime('%B %Y')}")
            st.write(f"**Business:** {st.session_state.business_type}")
            st.write(f"**Source file:** {st.session_state.source_name or 'Uploaded data'}")
        st.markdown("#### Recent monthly records")
        st.dataframe(monthly.tail(12).style.format({"Revenue": "₹{:,.0f}", "Expenses": "₹{:,.0f}"}), use_container_width=True)
        if len(expenses):
            pe = monthly.dropna(subset=["Expenses"]).copy()
            pe["Estimated Profit"] = pe["Revenue"] - pe["Expenses"]
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(x=pe.index, y=pe["Revenue"], name="Revenue"))
            fig2.add_trace(go.Bar(x=pe.index, y=pe["Expenses"], name="Expenses"))
            fig2.update_layout(barmode="group", title="Revenue vs expenses", yaxis_title="Amount (₹)")
            st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        if forecast is None:
            st.info("Select a forecast period above and click **Generate revenue forecast**.")
        else:
            st.success(f"Forecast generated using ARIMA{st.session_state.model_order}.")
            st.metric("Average forecast", money(forecast["Forecast"].mean()))
            try:
                test = revenue.iloc[-3:]
                predicted = fit_forecast(revenue.iloc[:-3], 3)[0]["Forecast"].to_numpy()
                nonzero = test.to_numpy() != 0
                mape = np.mean(np.abs((test.to_numpy()[nonzero] - predicted[nonzero]) / test.to_numpy()[nonzero])) * 100
                if np.isfinite(mape):
                    st.metric("Forecast error (MAPE)", f"{mape:.1f}%")
                    st.caption("Tested by predicting your last 3 months from the earlier data. Lower is better.")
            except Exception:
                st.caption("Not enough data to test forecast accuracy.")
            st.download_button("Download forecast CSV", data=forecast.to_csv().encode("utf-8"),
                               file_name="bizpredict_forecast.csv", mime="text/csv")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=monthly.index, y=monthly["Revenue"], mode="lines+markers", name="Historical revenue"))
            fig.add_trace(go.Scatter(x=forecast.index, y=forecast["Forecast"], mode="lines+markers", name="Forecast revenue", line=dict(dash="dash")))
            fig.add_trace(go.Scatter(
                x=list(forecast.index) + list(forecast.index[::-1]),
                y=list(forecast["Upper"]) + list(forecast["Lower"][::-1]),
                fill="toself", fillcolor="rgba(54,130,190,.15)",
                line=dict(color="rgba(255,255,255,0)"), name="Approx. 95% range",
                hoverinfo="skip"
            ))
            fig.update_layout(title="Historical revenue and future estimate", yaxis_title="Revenue (₹)", height=430)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(forecast.style.format({"Forecast": "₹{:,.0f}", "Lower": "₹{:,.0f}", "Upper": "₹{:,.0f}"}), use_container_width=True)
            st.caption("The shaded range is an approximate model confidence interval, not a guarantee.")
            excel = make_excel(monthly, forecast)
            st.download_button("Download Excel report", data=excel, file_name="bizpredict_report.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    with tab3:
        for level, message in build_insights(monthly, forecast):
            if level == "warning":
                st.warning(message)
            elif level == "success":
                st.success(message)
            else:
                st.info(message)
        st.markdown("**Helpful business checks**")
        st.markdown("- Compare the latest three months with the previous three months.\n- Check whether expenses are growing faster than revenue.\n- Review low-revenue months before making large purchases.\n- Keep records consistent and include important expenses.")

    with tab4:
        st.caption("This built-in assistant answers common questions using the data in this session. It does not send business data to an external AI service.")
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
        prompt = st.chat_input("Ask about revenue, profit, expenses or forecast...")
        if prompt:
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            answer = chatbot_answer(prompt, monthly, forecast, st.session_state.business_type)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()
        if st.button("Clear chat"):
            st.session_state.chat_history = []
            st.rerun()

    st.write("")
    if st.button("Upload a different dataset"):
        st.session_state.monthly_data = None
        st.session_state.forecast_data = None
        st.session_state.page = "Upload Data"
        st.rerun()

elif page == "Dashboard":
    monthly = st.session_state.monthly_data
    st.markdown(f'<section class="hero"><div class="eyebrow">YOUR BUSINESS AT A GLANCE</div><h1>Welcome back, {user["name"].split()[0]}.</h1><p>Your business overview, sales performance and forecasting workspace — all in one place.</p></section>', unsafe_allow_html=True)
    if monthly is None:
        st.markdown('<div class="dashboard-card"><div class="eyebrow">GET STARTED</div><h3>Let’s prepare your first business forecast.</h3><p>Complete these simple steps to see your business performance and future revenue estimates.</p></div>', unsafe_allow_html=True)
        st.write("")
        c1,c2,c3=st.columns(3)
        with c1: st.markdown('<div class="soft-card"><div class="step-label">STEP 01</div><h3>Business profile</h3><p class="muted">Tell us what kind of business you run.</p></div>',unsafe_allow_html=True)
        with c2: st.markdown('<div class="soft-card"><div class="step-label">STEP 02</div><h3>Upload records</h3><p class="muted">Add your sales history in CSV or Excel format.</p></div>',unsafe_allow_html=True)
        with c3: st.markdown('<div class="soft-card"><div class="step-label">STEP 03</div><h3>View forecast</h3><p class="muted">Explore monthly revenue estimates and insights.</p></div>',unsafe_allow_html=True)
        st.write("")
        st.write(f"**Business type:** {st.session_state.business_type or 'Not selected yet'}")
        if st.button("Continue setup" if not st.session_state.business_type else "Upload my business data",type="primary"):
            st.session_state.page = "Business" if not st.session_state.business_type else "Upload Data"
            st.rerun()
    else:
        revenue=monthly["Revenue"].dropna()
        expenses=monthly["Expenses"].dropna()
        profit=(monthly["Revenue"]-monthly["Expenses"]).dropna() if len(expenses) else pd.Series(dtype=float)
        k1,k2,k3,k4=st.columns(4)
        k1.metric("Total revenue",money(revenue.sum()))
        k2.metric("Latest month",money(revenue.iloc[-1]) if len(revenue) else "—")
        k3.metric("Estimated profit",money(profit.sum()) if len(profit) else "Not available")
        k4.metric("Months analyzed",len(monthly))
        left,right=st.columns([1.65,1],gap="large")
        with left:
            fig=px.line(monthly.reset_index(),x="Month",y="Revenue",markers=True,title="Your monthly revenue")
            fig.update_traces(line=dict(color="#526b43",width=3),marker=dict(color="#60452f",size=7))
            fig.update_layout(height=360,paper_bgcolor="#fffdf8",plot_bgcolor="#fffdf8",font_color="#211f1a",title_font_color="#344b35",margin=dict(l=15,r=15,t=55,b=15),yaxis_title="Revenue (₹)",xaxis_title="")
            st.plotly_chart(fig,use_container_width=True)
        with right:
            st.markdown('<div class="dashboard-card"><div class="eyebrow">BUSINESS PROFILE</div><h3>'+str(st.session_state.business_type or 'Your business')+'</h3><p class="muted">Source file: '+str(st.session_state.source_name or 'Uploaded dataset')+'</p><hr><b>Latest recorded month</b><p>'+ (revenue.index[-1].strftime('%B %Y') if len(revenue) else '—')+'</p><b>Forecast status</b><p>'+('Ready — forecast generated' if st.session_state.forecast_data is not None else 'Not generated yet')+'</p></div>',unsafe_allow_html=True)
            if st.button("Generate or view forecast",type="primary",use_container_width=True):
                st.session_state.page="Forecast"
                st.rerun()
        st.subheader("Recent business records")
        st.dataframe(monthly.tail(8).style.format({"Revenue":"₹{:,.0f}","Expenses":"₹{:,.0f}"}),use_container_width=True)
        st.caption("Dashboard figures are calculated from the dataset uploaded in this active session.")
        if st.button("Upload a different dataset"):
            st.session_state.monthly_data=None
            st.session_state.forecast_data=None
            st.session_state.page="Upload Data"
            st.rerun()

elif page == "About Us":
    st.subheader("About BizPredict")
    st.write("BizPredict helps small businesses analyze historical monthly revenue and estimate future performance using an ARIMA time-series model.")
    st.markdown("- Revenue trend analysis\n- Forecasts for 3, 6 or 12 months\n- Optional expenses and profit analysis\n- Data-based insights\n- Excel report export")

elif page == "Contact Us":
    render_contact_page(prefill_name=user["name"], prefill_email=user["email"])

# Logout control appears on all authenticated pages.
st.divider()
left, right = st.columns([5, 1])
with left:
    st.caption(f"Signed in as {user['email']} · BizPredict")
with right:
    if st.button("Log out", use_container_width=True):
        logout()
st.markdown('<div class="footer">BizPredict · Forecasts are estimates based on historical data, not guaranteed results.</div>', unsafe_allow_html=True)
