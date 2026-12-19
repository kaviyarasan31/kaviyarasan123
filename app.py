"""KAVIYARASAN PERSONAL OFFLINE AI — NEBULA NEURAL Streamlit Application."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from niresh_model import (
    DEFAULT_THRESHOLD,
    load_model,
    load_records_safe,
    predict,
)

# ---------------------------------------------------------------------------
# PAGE CONFIG & PATHS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="KAVIYARASAN PERSONAL OFFLINE AI — Nebula Neural",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "niresh_personal_ai.joblib"
DATA_PATH = ROOT / "dataset" / "personal_data.jsonl"
METADATA_PATH = ROOT / "models" / "training_metadata.json"
EVAL_PATH = ROOT / "models" / "evaluation_report.json"
PUBLIC_PROFILE_PATH = ROOT / "data" / "public_profile.json"
PROFILE_IMAGE_PATH = ROOT / "assets" / "profile.webp"
PROFILE_AVATAR_PATH = ROOT / "assets" / "profile_avatar.webp"
RESUME_PATH = ROOT / "assets" / "Niresh_B_Resume.pdf"

NAV_PAGES = [
    "Home",
    "About",
    "Skills",
    "Projects",
    "Experience",
    "Education",
    "Certifications",
    "Achievements",
    "Resume",
    "AI Assistant",
    "Contact",
    "AI Lab",
    "Settings",
]

SUGGESTION_CARDS = [
    {
        "title": "Explore My Profile",
        "question": "Tell me about Kaviyarasan M. and his background.",
        "tag": "Profile",
    },
    {
        "title": "Academic Performance",
        "question": "Show semester results and CGPA.",
        "tag": "Education",
    },
    {
        "title": "Explore My Projects",
        "question": "Showcase Kaviyarasan's projects and technologies.",
        "tag": "Projects",
    },
    {
        "title": "Certifications",
        "question": "Tell me about the NPTEL certification.",
        "tag": "Credentials",
    },
]

QUICK_FILTER_PROMPTS: dict[str, list[str]] = {
    "Profile": [
        "What is your name?",
        "Who is Kaviyarasan?",
        "What are Kaviyarasan's technical skills?",
    ],
    "Education": [
        "What is Kaviyarasan's education?",
        "What is Kaviyarasan's CGPA?",
        "What are Kaviyarasan's 10th and 12th marks?",
    ],
    "Projects": [
        "List Kaviyarasan's projects.",
        "Tell me about the ATLAS RAG AI Chatbot project.",
        "What is the name of Kaviyarasan's weather project?",
    ],
}


# ---------------------------------------------------------------------------
# NEBULA NEURAL — NIRESH EDITION DESIGN SYSTEM
# ---------------------------------------------------------------------------

def inject_theme_css(compact_mode: bool = False) -> None:
    padding_top = "1.1rem" if compact_mode else "1.75rem"
    card_pad = "0.95rem 1.15rem" if compact_mode else "1.25rem 1.45rem"
    st.markdown(
        f"""
<style>
:root {{
    --bg-main: #080B18;
    --bg-sidebar: #10101D;
    --bg-chat: #10172A;
    --bg-card: #1A1B32;
    --purple-primary: #7136CA;
    --purple-deep: #5925B5;
    --purple-highlight: #B88AFF;
    --text-main: #F5F3FF;
    --text-secondary: #A6A7BD;
    --border-color: #393354;
}}

.stApp {{
    background: radial-gradient(circle at 50% 0%, rgba(113, 54, 202, 0.14) 0%, #080B18 52%);
    background-color: var(--bg-main);
    color: var(--text-main);
}}

[data-testid="stSidebar"] {{
    background-color: var(--bg-sidebar);
    border-right: 1px solid var(--border-color);
}}

[data-testid="stSidebar"] * {{
    color: var(--text-main);
}}

[data-testid="stSidebar"] [data-testid="stImage"] img {{
    border-radius: 50%;
    width: 76px;
    height: 76px;
    object-fit: cover;
    border: 2px solid rgba(184, 138, 255, 0.75);
}}

.block-container {{
    padding-top: {padding_top};
    padding-bottom: 2.5rem;
    max-width: 1080px;
}}

[data-testid="stToolbar"] {{
    visibility: hidden;
}}
footer {{
    visibility: hidden;
}}

/* Sidebar Brand */
.niresh-brand {{
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.25rem 0 0.65rem 0;
}}

.niresh-brand-title {{
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--text-main);
    letter-spacing: -0.01em;
    line-height: 1.2;
}}

.niresh-brand-sub {{
    font-size: 0.72rem;
    color: var(--purple-highlight);
    letter-spacing: 0.08em;
    text-transform: uppercase;
}}

.sidebar-section-label {{
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-secondary);
    margin: 0.65rem 0 0.35rem 0;
}}

.sidebar-status-box {{
    background: rgba(26, 27, 50, 0.72);
    border: 1px solid var(--border-color);
    border-radius: 12px;
    padding: 0.85rem 0.95rem;
    font-size: 0.78rem;
    line-height: 1.65;
    color: var(--text-secondary);
    margin-top: 0.75rem;
}}

.sidebar-status-box strong {{
    color: var(--text-main);
    display: block;
    font-size: 0.8rem;
    letter-spacing: 0.04em;
    margin-bottom: 0.15rem;
}}

.status-dot {{
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #B88AFF;
    box-shadow: 0 0 8px #B88AFF;
    margin-right: 6px;
}}

/* Primary & Secondary Buttons */
.stButton > button {{
    background: rgba(26, 27, 50, 0.78);
    color: var(--text-main);
    border: 1px solid var(--border-color);
    border-radius: 12px;
    font-weight: 500;
    transition: border-color 0.2s ease, background 0.2s ease, transform 0.15s ease;
}}

.stButton > button:hover {{
    border-color: var(--purple-highlight);
    background: rgba(113, 54, 202, 0.22);
    color: var(--text-main);
}}

.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, #7136CA 0%, #5925B5 100%);
    border: 1px solid rgba(184, 138, 255, 0.45);
    color: #F5F3FF;
    font-weight: 600;
}}

.stButton > button[kind="primary"]:hover {{
    background: linear-gradient(135deg, #7E44D9 0%, #662EC9 100%);
    border-color: #B88AFF;
}}

/* Glowing Neural Orb */
.welcome-wrap {{
    text-align: center;
    padding: 1.6rem 1rem 1.25rem 1rem;
}}

.neural-orb-container {{
    display: flex;
    justify-content: center;
    margin-bottom: 1.2rem;
}}

.neural-orb {{
    width: 82px;
    height: 82px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, #B88AFF 0%, #7136CA 48%, #311465 100%);
    box-shadow:
        0 0 28px rgba(113, 54, 202, 0.55),
        0 0 64px rgba(184, 138, 255, 0.22),
        inset 0 0 18px rgba(245, 243, 255, 0.28);
    display: flex;
    align-items: center;
    justify-content: center;
    animation: orbPulse 4s ease-in-out infinite;
}}

@keyframes orbPulse {{
    0%, 100% {{
        box-shadow:
            0 0 26px rgba(113, 54, 202, 0.5),
            0 0 58px rgba(184, 138, 255, 0.2),
            inset 0 0 16px rgba(245, 243, 255, 0.25);
    }}
    50% {{
        box-shadow:
            0 0 36px rgba(184, 138, 255, 0.65),
            0 0 76px rgba(113, 54, 202, 0.32),
            inset 0 0 20px rgba(245, 243, 255, 0.35);
    }}
}}

.welcome-title {{
    font-size: 2.05rem;
    font-weight: 700;
    color: var(--text-main);
    letter-spacing: -0.025em;
    margin: 0 0 0.5rem 0;
}}

.welcome-subtitle {{
    font-size: 0.98rem;
    color: var(--text-secondary);
    max-width: 640px;
    margin: 0 auto 1.4rem auto;
    line-height: 1.55;
}}

/* Glassmorphism Cards */
.nebula-card {{
    background: rgba(26, 27, 50, 0.72);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border-color);
    border-radius: 16px;
    padding: {card_pad};
    margin-bottom: 1rem;
    transition: border-color 0.2s ease;
}}

.nebula-card:hover {{
    border-color: rgba(184, 138, 255, 0.55);
}}

.nebula-card-title {{
    color: var(--text-main);
    font-size: 1.05rem;
    font-weight: 600;
    margin-bottom: 0.4rem;
}}

.nebula-card-body {{
    color: var(--text-secondary);
    font-size: 0.93rem;
    line-height: 1.6;
}}

.section-header {{
    font-size: 1.45rem;
    font-weight: 700;
    color: var(--text-main);
    margin: 0.25rem 0 0.9rem 0;
    letter-spacing: -0.02em;
}}

.section-sub {{
    color: var(--text-secondary);
    font-size: 0.9rem;
    margin-top: -0.55rem;
    margin-bottom: 1.15rem;
}}

/* Metric Cards */
[data-testid="stMetric"] {{
    background: rgba(26, 27, 50, 0.72);
    backdrop-filter: blur(10px);
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
}}

[data-testid="stMetricLabel"] {{
    color: var(--text-secondary) !important;
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}}

[data-testid="stMetricValue"] {{
    color: var(--text-main) !important;
    font-weight: 700 !important;
}}

/* Badges */
.nebula-badge {{
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    margin-right: 0.4rem;
    margin-bottom: 0.25rem;
}}

.badge-purple {{
    background: rgba(113, 54, 202, 0.25);
    color: #B88AFF;
    border: 1px solid rgba(184, 138, 255, 0.4);
}}

.badge-muted {{
    background: rgba(166, 167, 189, 0.12);
    color: #A6A7BD;
    border: 1px solid rgba(57, 51, 84, 0.8);
}}

/* Chat Panel & Messages */
[data-testid="stChatMessage"] {{
    background-color: var(--bg-chat);
    border: 1px solid var(--border-color);
    border-radius: 16px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.75rem;
}}

.chat-meta-strip {{
    margin-top: 0.6rem;
    padding-top: 0.5rem;
    border-top: 1px solid rgba(57, 51, 84, 0.7);
    font-size: 0.79rem;
    color: var(--text-secondary);
}}

/* Bottom Chat Input */
[data-testid="stChatInput"] {{
    background-color: var(--bg-chat);
    border: 1px solid var(--border-color);
    border-radius: 18px;
}}

[data-testid="stChatInput"] textarea {{
    color: var(--text-main) !important;
}}

[data-testid="stChatInput"] button {{
    background: linear-gradient(135deg, #7136CA 0%, #5925B5 100%) !important;
    color: #F5F3FF !important;
    border-radius: 12px !important;
}}

/* NEBULA SIGNAL FLOW — visible, restrained portfolio motion */
@keyframes nebulaDrift {{
    0%   {{ transform: translate3d(-1.5%, -1%, 0) scale(1); }}
    50%  {{ transform: translate3d(1.5%, 1%, 0) scale(1.035); }}
    100% {{ transform: translate3d(-0.5%, 1.5%, 0) scale(1.015); }}
}}
@keyframes heroReveal {{
    from {{ opacity: 0; transform: translate3d(0, 22px, 0); filter: blur(3px); }}
    to   {{ opacity: 1; transform: translate3d(0, 0, 0); filter: blur(0); }}
}}
@keyframes portraitReveal {{
    from {{ opacity: 0; transform: translate3d(0, 16px, 0) scale(.975); clip-path: inset(12% 0 0 0 round 18px); }}
    to   {{ opacity: 1; transform: translate3d(0, 0, 0) scale(1); clip-path: inset(0 0 0 0 round 18px); }}
}}
@keyframes buttonReveal {{
    from {{ opacity: 0; transform: translate3d(0, 10px, 0); }}
    to   {{ opacity: 1; transform: translate3d(0, 0, 0); }}
}}
@keyframes cardReveal {{
    from {{ opacity: 0; transform: translate3d(0, 16px, 0); }}
    to   {{ opacity: 1; transform: translate3d(0, 0, 0); }}
}}

/* Slow ambient color field behind the page; content stays above it. */
.stApp {{
    position: relative;
    isolation: isolate;
}}
.stApp::before {{
    content: "";
    position: fixed;
    inset: -18%;
    z-index: -1;
    pointer-events: none;
    background:
        radial-gradient(ellipse at 18% 22%, rgba(113, 54, 202, .16), transparent 34%),
        radial-gradient(ellipse at 82% 38%, rgba(60, 95, 190, .10), transparent 32%),
        radial-gradient(ellipse at 58% 88%, rgba(184, 138, 255, .08), transparent 36%);
    animation: nebulaDrift 24s ease-in-out infinite alternate;
}}
.block-container {{
    position: relative;
    animation: heroReveal 720ms cubic-bezier(.2,.72,.2,1) both;
}}

/* Hero text enters in a deliberate sequence. */
.hero-badge {{
    display: inline-block;
    animation: heroReveal 680ms cubic-bezier(.2,.72,.2,1) 80ms both;
}}
.hero-title {{
    animation: heroReveal 760ms cubic-bezier(.2,.72,.2,1) 190ms both;
}}
.hero-role {{
    animation: heroReveal 760ms cubic-bezier(.2,.72,.2,1) 320ms both;
}}
.hero-description {{
    animation: heroReveal 760ms cubic-bezier(.2,.72,.2,1) 450ms both;
}}

/* Portrait and project evidence reveal softly after the hero copy. */
.block-container [data-testid="stImage"] img {{
    animation: portraitReveal 900ms cubic-bezier(.2,.72,.2,1) 420ms both;
    transition: transform 260ms ease, filter 260ms ease, box-shadow 260ms ease;
    border-radius: 12px;
}}
.block-container [data-testid="stImage"] img:hover {{
    transform: translateY(-3px) scale(1.018);
    filter: saturate(1.06);
}}

/* Buttons and bordered project cards have clear interaction feedback. */
.stButton > button {{
    position: relative;
    overflow: hidden;
    transition: transform 220ms ease, box-shadow 220ms ease, border-color 220ms ease, background 220ms ease;
    animation: buttonReveal 640ms cubic-bezier(.2,.72,.2,1) 260ms both;
}}
.stButton > button:hover {{
    transform: translateY(-3px);
    box-shadow: 0 10px 26px rgba(113, 54, 202, .24);
}}
.stButton > button::after {{
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    background: linear-gradient(110deg, transparent 20%, rgba(255,255,255,.13) 48%, transparent 72%);
    transform: translateX(-130%);
    transition: transform 650ms ease;
}}
.stButton > button:hover::after {{
    transform: translateX(130%);
}}
[data-testid="stVerticalBlockBorderWrapper"] {{
    border-color: rgba(128, 111, 170, .27) !important;
    background: linear-gradient(145deg, rgba(25, 25, 48, .92), rgba(14, 17, 34, .88));
    border-radius: 18px !important;
    transition: transform 240ms ease, border-color 240ms ease, box-shadow 240ms ease;
}}
[data-testid="stVerticalBlockBorderWrapper"]:hover {{
    transform: translateY(-4px);
    border-color: rgba(184, 138, 255, .68) !important;
    box-shadow: 0 16px 36px rgba(0, 0, 0, .22), 0 0 24px rgba(113, 54, 202, .10);
}}

/* Keep the motion subtle and fully disable it for reduced-motion users. */
@media (prefers-reduced-motion: reduce) {{
    .stApp::before,
    .block-container,
    .hero-badge,
    .hero-title,
    .hero-role,
    .hero-description,
    .block-container [data-testid="stImage"] img,
    .stButton > button {{
        animation: none !important;
        transition: none !important;
        transform: none !important;
        filter: none !important;
    }}
}}

/* Project evidence gallery */
[data-testid="stImage"] img {{
    border-radius: 12px;
}}
[data-testid="stDownloadButton"] button {{
    background: linear-gradient(135deg, #7136CA 0%, #5925B5 100%);
    color: #F5F3FF;
    border: 1px solid rgba(184, 138, 255, 0.45);
    border-radius: 12px;
    font-weight: 600;
}}
</style>
""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# MODEL & DATA LOADING
# ---------------------------------------------------------------------------

@st.cache_resource
def get_model() -> dict[str, Any]:
    return load_model(MODEL_PATH)


@st.cache_data
def get_records_with_warnings() -> tuple[list[dict[str, Any]], list[str]]:
    return load_records_safe(DATA_PATH)


def read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


model: dict[str, Any] | None = None
records: list[dict[str, Any]] = []
dataset_warnings: list[str] = []

# The portfolio must remain usable without the private local TF-IDF artifacts.
# Only the AI Assistant depends on the local model and private Q&A dataset.
if MODEL_PATH.is_file() and DATA_PATH.is_file():
    try:
        model = get_model()
        records, dataset_warnings = get_records_with_warnings()
        if not records:
            dataset_warnings.append("No valid local Q&A records were found.")
            model = None
    except Exception as exc:
        dataset_warnings.append(f"Local AI model could not be loaded: {exc}")
        model = None
        records = []
else:
    dataset_warnings.append("Local AI model or private Q&A dataset is not installed. Portfolio sections remain available; AI Assistant requires the local model files.")

record_map: dict[str, dict[str, Any]] = {str(r["id"]): r for r in records}


def answer_for(record_id: str, fallback: str = "Information not available.") -> str:
    rec = record_map.get(record_id)
    return str(rec["answer"]) if rec else fallback


def get_project_records() -> list[dict[str, Any]]:
    return [r for r in records if str(r["id"]).startswith("proj-")]



def load_public_profile() -> dict[str, Any]:
    """Load the reviewed public portfolio profile committed in data/public_profile.json."""
    data = read_json_safe(PUBLIC_PROFILE_PATH)
    return data if isinstance(data, dict) else {}


public_profile = load_public_profile()
profile_data = public_profile.get("profile", {})
education_data = public_profile.get("education", {})
contact_data = public_profile.get("contact", {})
skills_data = profile_data.get("skills", []) if isinstance(profile_data, dict) else []
skill_groups = public_profile.get("skill_groups", [])
career_interests = profile_data.get("career_interests", []) if isinstance(profile_data, dict) else []
portfolio_projects = public_profile.get("projects", [])
experience_records = public_profile.get("experience", [])
certification_records = public_profile.get("certifications", [])
achievement_records = public_profile.get("achievements", [])
social_links = public_profile.get("links", {})


def display_value(value: Any, fallback: str) -> str:
    """Return a safe, readable profile value without leaking missing/null values."""
    if value is None or str(value).strip() == "":
        return fallback
    return str(value).strip()


# ---------------------------------------------------------------------------
# SESSION STATE MANAGEMENT (CONVERSATIONS & SETTINGS)
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    if "active_view" not in st.session_state:
        st.session_state.active_view = "Home"
    if "conversations" not in st.session_state:
        st.session_state.conversations = [
            {"id": 1, "title": "New Conversation", "messages": []}
        ]
    if "active_conv_id" not in st.session_state:
        st.session_state.active_conv_id = 1
    if "next_conv_id" not in st.session_state:
        st.session_state.next_conv_id = 2
    if "quick_filter" not in st.session_state:
        st.session_state.quick_filter = None
    if "show_confidence" not in st.session_state:
        st.session_state.show_confidence = True
    if "show_source" not in st.session_state:
        st.session_state.show_source = True
    if "compact_mode" not in st.session_state:
        st.session_state.compact_mode = False


def get_active_conversation() -> dict[str, Any]:
    for conv in st.session_state.conversations:
        if conv["id"] == st.session_state.active_conv_id:
            return conv
    return st.session_state.conversations[0]


def start_new_chat() -> None:
    current = get_active_conversation()
    # Reuse current empty conversation instead of creating empty duplicates.
    if not current["messages"]:
        st.session_state.active_view = "AI Assistant"
        st.session_state.quick_filter = None
        return

    new_id = st.session_state.next_conv_id
    st.session_state.next_conv_id += 1
    st.session_state.conversations.insert(
        0, {"id": new_id, "title": "New Conversation", "messages": []}
    )
    st.session_state.active_conv_id = new_id
    st.session_state.active_view = "AI Assistant"
    st.session_state.quick_filter = None


def submit_question(question_text: str) -> None:
    cleaned = question_text.strip()
    if not cleaned:
        return
    conv = get_active_conversation()
    if not conv["messages"]:
        conv["title"] = cleaned[:30] + ("..." if len(cleaned) > 30 else "")

    if model is None:
        result = {
            "answer": "The portfolio is available, but the local AI model is not configured on this installation. Add the private model and Q&A dataset locally to enable chat.",
            "matched": False,
            "score": 0.0,
            "category": "system",
            "source": "local_model_status",
            "match_type": "unavailable",
        }
    else:
        result = predict(cleaned, model)
    conv["messages"].append({"role": "user", "content": cleaned})
    conv["messages"].append({
        "role": "assistant",
        "content": result["answer"],
        "matched": bool(result["matched"]),
        "score": float(result["score"]),
        "category": result.get("category"),
        "source": result.get("source"),
        "match_type": result.get("match_type", "tfidf_retrieval"),
    })
    st.session_state.active_view = "AI Assistant"


init_session_state()
inject_theme_css(compact_mode=st.session_state.compact_mode)


# ---------------------------------------------------------------------------
# COMPACT SIDEBAR
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div class="niresh-brand">
            <svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                <rect width="36" height="36" rx="10" fill="url(#nireshGrad)"/>
                <circle cx="18" cy="18" r="6" stroke="#F5F3FF" stroke-width="2"/>
                <circle cx="18" cy="8" r="2.2" fill="#B88AFF"/>
                <circle cx="18" cy="28" r="2.2" fill="#B88AFF"/>
                <circle cx="8" cy="18" r="2.2" fill="#B88AFF"/>
                <circle cx="28" cy="18" r="2.2" fill="#B88AFF"/>
                <defs>
                    <linearGradient id="nireshGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
                        <stop stop-color="#7136CA"/>
                        <stop offset="1" stop-color="#5925B5"/>
                    </linearGradient>
                </defs>
            </svg>
            <div>
                <div class="niresh-brand-title">KAVIYARASAN AI</div>
                <div class="niresh-brand-sub">Personal Offline AI</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if PROFILE_AVATAR_PATH.is_file():
        st.image(str(PROFILE_AVATAR_PATH), width=76)
        st.caption(display_value(profile_data.get("name") if isinstance(profile_data, dict) else None, "Niresh"))

    if st.button("+ New Chat", type="primary", width="stretch"):
        start_new_chat()
        st.rerun()

    st.markdown('<div class="sidebar-section-label">Recent Conversations</div>', unsafe_allow_html=True)
    for conv in st.session_state.conversations[:6]:
        is_active = (
            st.session_state.active_view == "AI Assistant"
            and conv["id"] == st.session_state.active_conv_id
        )
        prefix = "• " if is_active else ""
        if st.button(
            f"{prefix}{conv['title']}",
            key=f"conv_{conv['id']}",
            width="stretch",
        ):
            st.session_state.active_conv_id = conv["id"]
            st.session_state.active_view = "AI Assistant"
            st.rerun()

    st.markdown('<div class="sidebar-section-label">Portfolio Navigation</div>', unsafe_allow_html=True)
    for page in NAV_PAGES:
        btn_type = "primary" if st.session_state.active_view == page else "secondary"
        if st.button(page, key=f"nav_{page}", type=btn_type, width="stretch"):
            st.session_state.active_view = page
            st.rerun()

    st.markdown(
        f"""
        <div class="sidebar-status-box">
            <strong>KAVIYARASAN PERSONAL OFFLINE AI</strong>
            <div><span class="status-dot"></span>{"Local model active" if model is not None else "Portfolio mode active"}</div>
            <div>TF-IDF Retrieval</div>
            <div>{len(records)} Local Knowledge Records</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# VIEW 1: PORTFOLIO HOME
# ---------------------------------------------------------------------------

if st.session_state.active_view == "Home":
    profile_name = display_value(profile_data.get("name") if isinstance(profile_data, dict) else None, "Niresh")
    headline = display_value(
        profile_data.get("headline") if isinstance(profile_data, dict) else None,
        "Computer Science & Engineering | AI/ML",
    )
    intro = display_value(
        profile_data.get("hero_summary") if isinstance(profile_data, dict) else None,
        "Building practical AI, machine-learning and software projects.",
    )

    hero_left, hero_right = st.columns([3, 1])
    with hero_left:
        st.markdown('<div class="nebula-badge badge-purple hero-badge">PORTFOLIO · AI / ML</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="welcome-title hero-title" style="text-align:left;font-size:2.65rem;">Hi, I’m {profile_name}.</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-header hero-role" style="font-size:1.35rem;">{headline}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="welcome-subtitle hero-description" style="text-align:left;margin-left:0;">{intro}</div>', unsafe_allow_html=True)
        cta1, cta2, cta3 = st.columns([1.15, 1, 1])
        with cta1:
            if st.button("Explore my projects", type="primary", width="stretch"):
                st.session_state.active_view = "Projects"
                st.rerun()
        with cta2:
            if st.button("View resume", width="stretch"):
                st.session_state.active_view = "Resume"
                st.rerun()
        with cta3:
            if st.button("Contact me", width="stretch"):
                st.session_state.active_view = "Contact"
                st.rerun()
        profile_links_left, profile_links_right = st.columns(2)
        with profile_links_left:
            github_profile_url = social_links.get("github") if isinstance(social_links, dict) else None
            if github_profile_url:
                st.link_button("GitHub profile", github_profile_url, width="stretch")
        with profile_links_right:
            linkedin_profile_url = social_links.get("linkedin") if isinstance(social_links, dict) else None
            if linkedin_profile_url:
                st.link_button("LinkedIn profile", linkedin_profile_url, width="stretch")
    with hero_right:
        if PROFILE_IMAGE_PATH.is_file():
            st.image(str(PROFILE_IMAGE_PATH), width=210)
        else:
            st.markdown('<div class="nebula-card">KAVIYARASAN</div>', unsafe_allow_html=True)

    st.divider()
    project_count = len(portfolio_projects) if isinstance(portfolio_projects, list) else 0
    skill_count = sum(len(x.get("items", [])) for x in skill_groups if isinstance(x, dict)) if isinstance(skill_groups, list) else len(skills_data)
    experience_count = len(experience_records) if isinstance(experience_records, list) else 0
    certification_count = len(certification_records) if isinstance(certification_records, list) else 0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Projects", project_count)
    m2.metric("Skills", skill_count)
    m3.metric("Experience", experience_count)
    m4.metric("Certifications", certification_count)

    st.markdown("## Featured Projects")
    if isinstance(portfolio_projects, list) and portfolio_projects:
        featured = [p for p in portfolio_projects if isinstance(p, dict) and p.get("featured")]
        display_projects = featured[:3] if featured else portfolio_projects[:3]
        cols = st.columns(min(3, len(display_projects)))
        for idx, project in enumerate(display_projects):
            with cols[idx % len(cols)]:
                with st.container(border=True):
                    featured_images = project.get("case_study", {}).get("screenshots", []) if isinstance(project.get("case_study"), dict) else []
                    if featured_images:
                        first_image = featured_images[0]
                        first_path = ROOT / str(first_image.get("path", ""))
                        if first_path.is_file():
                            st.image(str(first_path), caption=first_image.get("caption", "Project preview"), width="stretch")
                    st.markdown(f"**{display_value(project.get('name'), 'Project')}**")
                    st.caption(display_value(project.get("category"), "Portfolio project"))
                    st.write(display_value(project.get("tagline"), "Project details available in the Projects section."))
                    if st.button("View project", key=f"home_project_{idx}", width="stretch"):
                        st.session_state.active_view = "Projects"
                        st.rerun()
    else:
        st.info("Project details will appear here when added to data/public_profile.json.")

    st.markdown("## Explore the portfolio")
    explore = [
        ("About", "Profile, interests and background"),
        ("Skills", "Technical skills grouped by area"),
        ("Experience", "Internship and practical experience"),
        ("Education", "Academic history and results"),
        ("Certifications", "Courses and credentials"),
        ("Achievements", "Hackathons and extracurricular highlights"),
        ("Resume", "Download the ATS-friendly PDF resume"),
        ("Contact", "Professional enquiries and collaboration"),
        ("AI Assistant", "Try the local personal knowledge assistant"),
    ]
    exp_cols = st.columns(3)
    for idx, (page, desc) in enumerate(explore):
        with exp_cols[idx % 3]:
            with st.container(border=True):
                st.markdown(f"**{page}**")
                st.caption(desc)
                if st.button(f"Open {page}", key=f"home_nav_{idx}", width="stretch"):
                    st.session_state.active_view = page
                    st.rerun()

# ---------------------------------------------------------------------------
# VIEW 2: AI ASSISTANT (LOCAL TF-IDF CHAT)
# ---------------------------------------------------------------------------

elif st.session_state.active_view == "AI Assistant":
    active_conv = get_active_conversation()

    if not active_conv["messages"]:
        st.markdown(
            """
            <div class="welcome-wrap">
                <div class="neural-orb-container">
                    <div class="neural-orb">
                        <svg width="34" height="34" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                            <path d="M12 2L14.4 9.6L22 12L14.4 14.4L12 22L9.6 14.4L2 12L9.6 9.6L12 2Z" fill="#F5F3FF"/>
                        </svg>
                    </div>
                </div>
                <h1 class="welcome-title">Welcome to your personal AI copilot</h1>
                <p class="welcome-subtitle">
                    I am KAVIYARASAN PERSONAL OFFLINE AI. Ask me about my profile, education, projects, skills and achievements.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns(2)
        for idx, card in enumerate(SUGGESTION_CARDS):
            target_col = col_a if idx % 2 == 0 else col_b
            with target_col:
                label = f"**{card['title']}**\n\n{card['question']}"
                if st.button(label, key=f"card_{idx}", width="stretch"):
                    submit_question(card["question"])
                    st.rerun()
    else:
        hdr_left, hdr_right = st.columns([5, 1])
        with hdr_left:
            st.markdown(
                f'<div class="section-header">{active_conv["title"]}</div>',
                unsafe_allow_html=True,
            )
        with hdr_right:
            if st.button("Clear chat", width="stretch"):
                active_conv["messages"] = []
                active_conv["title"] = "New Conversation"
                st.rerun()

        for msg in active_conv["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and (
                    st.session_state.show_confidence or st.session_state.show_source
                ):
                    if msg.get("matched"):
                        mode = (
                            "Identity Resolver"
                            if msg.get("match_type") == "intent_resolver"
                            else "TF-IDF Retrieval"
                        )
                        parts = [f'<span class="nebula-badge badge-purple">{mode}</span>']
                        if st.session_state.show_confidence:
                            parts.append(
                                f'<span class="nebula-badge badge-muted">Confidence: {msg["score"]:.3f}</span>'
                            )
                        if st.session_state.show_source:
                            parts.append(
                                f'<span>Source: <strong>{msg.get("source", "personal_data.jsonl")}</strong> ({msg.get("category", "N/A")})</span>'
                            )
                        st.markdown(
                            f'<div class="chat-meta-strip">{" ".join(parts)}</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="chat-meta-strip"><span class="nebula-badge badge-muted">Abstained (Unavailable)</span> <span>Best similarity: {msg["score"]:.3f}</span></div>',
                            unsafe_allow_html=True,
                        )

    # Functional Quick Filters for Profile, Education, and Projects
    st.markdown('<div style="margin-top: 1.1rem;"></div>', unsafe_allow_html=True)
    qf_cols = st.columns([1, 1, 1, 1, 4])
    with qf_cols[0]:
        if st.button(
            "Profile",
            type="primary" if st.session_state.quick_filter == "Profile" else "secondary",
            width="stretch",
        ):
            st.session_state.quick_filter = (
                None if st.session_state.quick_filter == "Profile" else "Profile"
            )
            st.rerun()
    with qf_cols[1]:
        if st.button(
            "Education",
            type="primary" if st.session_state.quick_filter == "Education" else "secondary",
            width="stretch",
        ):
            st.session_state.quick_filter = (
                None if st.session_state.quick_filter == "Education" else "Education"
            )
            st.rerun()
    with qf_cols[2]:
        if st.button(
            "Projects",
            type="primary" if st.session_state.quick_filter == "Projects" else "secondary",
            width="stretch",
        ):
            st.session_state.quick_filter = (
                None if st.session_state.quick_filter == "Projects" else "Projects"
            )
            st.rerun()

    if st.session_state.quick_filter in QUICK_FILTER_PROMPTS:
        prompts = QUICK_FILTER_PROMPTS[st.session_state.quick_filter]
        p_cols = st.columns(len(prompts))
        for i, q_text in enumerate(prompts):
            with p_cols[i]:
                if st.button(q_text, key=f"qf_prompt_{i}", width="stretch"):
                    submit_question(q_text)
                    st.rerun()

    user_prompt = st.chat_input("Message KAVIYARASAN AI or ask anything about Kaviyarasan M....")
    if user_prompt:
        submit_question(user_prompt)
        st.rerun()


# ---------------------------------------------------------------------------
# VIEW 2: MY PROFILE
# ---------------------------------------------------------------------------

elif st.session_state.active_view == "About":
    st.markdown('<div class="section-header">About Me</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Public portfolio information shared by Kaviyarasan M..</div>',
        unsafe_allow_html=True,
    )

    profile_name = display_value(profile_data.get("name") if isinstance(profile_data, dict) else None, "Niresh")
    profile_status = display_value(profile_data.get("status") if isinstance(profile_data, dict) else None, "CSE (AIML) Student")
    profile_degree = display_value(
        education_data.get("degree") if isinstance(education_data, dict) else None,
        display_value(profile_data.get("degree") if isinstance(profile_data, dict) else None, "B.E. Computer Science and Engineering (AIML)"),
    )
    profile_institution = display_value(
        education_data.get("institution") if isinstance(education_data, dict) else None,
        display_value(profile_data.get("institution") if isinstance(profile_data, dict) else None, "Kathir College of Engineering"),
    )
    profile_location = display_value(
        education_data.get("institution_location") if isinstance(education_data, dict) else None,
        "Coimbatore, Tamil Nadu",
    )

    photo_col, details_col = st.columns([1, 3])
    with photo_col:
        if PROFILE_IMAGE_PATH.is_file():
            st.image(str(PROFILE_IMAGE_PATH), width=220)
        else:
            st.info("Profile photo not found. Add assets/profile.webp.")
    with details_col:
        st.markdown(f"## {profile_name}")
        st.write(profile_status)
        st.write(profile_degree)
        st.write(f"{profile_institution} · {profile_location}")
        st.caption("Computer Science & Engineering student focused on practical AI, NLP and software projects.")

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Name", profile_name)
    with c2:
        st.metric("Status", profile_status)
    with c3:
        st.metric("Degree", profile_degree)
    with c4:
        st.metric("Institution", profile_institution)

    introduction = display_value(
        profile_data.get("introduction") if isinstance(profile_data, dict) else None,
        answer_for("intro-001", "Add an introduction to data/public_profile.json."),
    )
    st.markdown("### Introduction")
    st.write(introduction)

    left, right = st.columns(2)
    with left:
        st.markdown("### Technical Skills")
        if isinstance(skills_data, list) and skills_data:
            st.write(" · ".join(str(skill) for skill in skills_data))
        else:
            st.write(answer_for("skill-001", "Add skills to data/public_profile.json."))
    with right:
        st.markdown("### Career Interests")
        if isinstance(career_interests, list) and career_interests:
            for interest in career_interests:
                st.write(f"- {interest}")
        else:
            st.write(answer_for("goal-001", "Add career interests to data/public_profile.json."))

    github_url = social_links.get("github") if isinstance(social_links, dict) else None
    if github_url:
        st.markdown(f"[GitHub profile]({github_url})")

    st.markdown("### Public Contact")
    public_email = contact_data.get("email") if isinstance(contact_data, dict) else None
    public_phone = contact_data.get("phone") if isinstance(contact_data, dict) else None
    public_location = contact_data.get("location") if isinstance(contact_data, dict) else None
    public_postal_code = contact_data.get("postal_code") if isinstance(contact_data, dict) else None
    if public_email:
        st.write(f"**Email:** {public_email}")
    if public_phone:
        st.write(f"**Phone:** {public_phone}")
    if public_location:
        st.write(f"**Location:** {public_location}")
    if public_postal_code:
        st.write(f"**PIN code:** {public_postal_code}")
    if not any([public_email, public_phone, public_location, public_postal_code]):
        st.info("Public contact details have not been added.")
    st.caption("These contact details are intentionally visible to anyone viewing this public portfolio.")

# ---------------------------------------------------------------------------
# VIEW 4: SKILLS
# ---------------------------------------------------------------------------

elif st.session_state.active_view == "Skills":
    st.markdown('<div class="section-header">Technical Skills</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Skills and tools grouped by the areas in which they have been used or studied.</div>', unsafe_allow_html=True)
    if isinstance(skill_groups, list) and skill_groups:
        for group in skill_groups:
            if not isinstance(group, dict):
                continue
            st.markdown(f"### {display_value(group.get('category'), 'Skills')}")
            chips = group.get("items", [])
            if chips:
                st.markdown(" ".join([f'<span class="nebula-badge badge-purple">{item}</span>' for item in chips]), unsafe_allow_html=True)
            if group.get("description"):
                st.caption(group["description"])
    else:
        st.write(" · ".join(str(skill) for skill in skills_data) if skills_data else "Skills will appear here when added to the public profile.")

# ---------------------------------------------------------------------------
# VIEW 5: EXPERIENCE
# ---------------------------------------------------------------------------

elif st.session_state.active_view == "Experience":
    st.markdown('<div class="section-header">Experience</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Internship and practical experience.</div>', unsafe_allow_html=True)
    if isinstance(experience_records, list) and experience_records:
        for item in experience_records:
            if not isinstance(item, dict):
                continue
            with st.container(border=True):
                st.markdown(f"### {display_value(item.get('role'), 'Experience')}")
                st.markdown(f"**{display_value(item.get('organization'), 'Organization not specified')}**")
                meta = [x for x in [item.get("mode"), item.get("duration"), item.get("period")] if x]
                if meta:
                    st.caption(" · ".join(meta))
                if item.get("summary"):
                    st.write(item["summary"])
                highlights = item.get("highlights", [])
                for highlight in highlights if isinstance(highlights, list) else []:
                    st.write(f"- {highlight}")
    else:
        st.info("Experience details have not been added yet.")

# ---------------------------------------------------------------------------
# VIEW 3: EDUCATION
# ---------------------------------------------------------------------------

elif st.session_state.active_view == "Education":
    st.markdown('<div class="section-header">Education</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">School results and semester performance from the public portfolio profile</div>', unsafe_allow_html=True)

    degree_description = display_value(
        education_data.get("degree_description") if isinstance(education_data, dict) else None,
        answer_for("edu-001", "Add degree details to data/public_profile.json."),
    )
    st.markdown("### Degree Program")
    st.write(degree_description)

    school = education_data.get("school", {}) if isinstance(education_data, dict) else {}
    school = school if isinstance(school, dict) else {}
    school_board = display_value(school.get("board"), "State Board")
    tenth = school.get("10th_percentage", 94)
    twelfth = school.get("12th_percentage", 76)
    semesters = education_data.get("semester_gpa", {"1": 7.89, "2": 7.56, "3": 8.60, "4": 7.89}) if isinstance(education_data, dict) else {"1": 7.89, "2": 7.56, "3": 8.60, "4": 7.89}
    semesters = semesters if isinstance(semesters, dict) else {}
    reported_cgpa = education_data.get("reported_cgpa", 8.02) if isinstance(education_data, dict) else 8.02

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric(f"10th ({school_board})", f"{tenth}%")
    with m2:
        st.metric(f"12th ({school_board})", f"{twelfth}%")
    with m3:
        st.metric("Reported CGPA", str(reported_cgpa))

    semester_keys = ["1", "2", "3", "4"]
    semester_cols = st.columns(4)
    for idx, semester_key in enumerate(semester_keys):
        with semester_cols[idx]:
            score = semesters.get(semester_key, "Not recorded")
            st.metric(f"Semester {semester_key}", str(score))

    milestone_names = [
        f"10th Standard ({school_board})",
        f"12th Standard ({school_board})",
        "Semester 1",
        "Semester 2",
        "Semester 3",
        "Semester 4",
        "Reported CGPA",
    ]
    milestone_scores = [
        f"{tenth}%",
        f"{twelfth}%",
        str(semesters.get("1", "Not recorded")),
        str(semesters.get("2", "Not recorded")),
        str(semesters.get("3", "Not recorded")),
        str(semesters.get("4", "Not recorded")),
        str(reported_cgpa),
    ]
    st.dataframe(
        {"Academic Milestone": milestone_names, "Score": milestone_scores},
        hide_index=True,
        width="stretch",
    )

# ---------------------------------------------------------------------------
# VIEW 6: PROJECTS
# ---------------------------------------------------------------------------

elif st.session_state.active_view == "Projects":
    st.markdown('<div class="section-header">Selected Projects & Case Studies</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Problem, approach, architecture, implementation work and evidence for each project. Status labels distinguish deployed work from prototypes.</div>', unsafe_allow_html=True)

    if isinstance(portfolio_projects, list) and portfolio_projects:
        ordered_projects = sorted(
            [item for item in portfolio_projects if isinstance(item, dict)],
            key=lambda item: (not bool(item.get("featured")), str(item.get("name", "")).lower()),
        )
        st.markdown(
            f'<div class="nebula-badge badge-purple">{len(ordered_projects)} PROJECTS · CASE STUDIES</div>',
            unsafe_allow_html=True,
        )
        for idx, project in enumerate(ordered_projects):
            case = project.get("case_study", {})
            case = case if isinstance(case, dict) else {}
            with st.container(border=True):
                head_left, head_right = st.columns([4, 1])
                with head_left:
                    st.markdown(f"### {display_value(project.get('name'), f'Project {idx + 1}')}")
                    if project.get("tagline"):
                        st.markdown(f"**{project['tagline']}**")
                with head_right:
                    if project.get("featured"):
                        st.markdown('<span class="nebula-badge badge-purple">FEATURED</span>', unsafe_allow_html=True)
                    st.caption(display_value(project.get("status"), "Status not specified"))
                st.caption(display_value(project.get("category"), "Portfolio project"))
                if project.get("description"):
                    st.write(project["description"])

                stack = project.get("stack", [])
                if isinstance(stack, list) and stack:
                    st.markdown(" ".join([f'<span class="nebula-badge badge-purple">{x}</span>' for x in stack]), unsafe_allow_html=True)

                screenshots = case.get("screenshots", [])
                valid_screenshots = []
                for shot in screenshots if isinstance(screenshots, list) else []:
                    if not isinstance(shot, dict):
                        continue
                    image_path = ROOT / str(shot.get("path", ""))
                    if image_path.is_file():
                        valid_screenshots.append((image_path, shot.get("caption", "Project screenshot")))
                if valid_screenshots:
                    image_cols = st.columns(min(3, len(valid_screenshots)))
                    for shot_idx, (image_path, caption) in enumerate(valid_screenshots[:3]):
                        with image_cols[shot_idx % len(image_cols)]:
                            st.image(str(image_path), caption=caption, width="stretch")

                overview_left, overview_right = st.columns(2)
                with overview_left:
                    if case.get("problem"):
                        st.markdown("**Problem**")
                        st.write(case["problem"])
                with overview_right:
                    if case.get("approach"):
                        st.markdown("**Approach**")
                        st.write(case["approach"])

                with st.expander("Full case study: architecture, contribution and verification", expanded=False):
                    for label, key in [
                        ("Architecture", "architecture"),
                        ("My project work", "project_work"),
                    ]:
                        values = case.get(key, [])
                        if values:
                            st.markdown(f"**{label}**")
                            for value in values:
                                st.write(f"- {value}")
                    if case.get("verification"):
                        st.markdown("**Verification & limitations**")
                        st.write(case["verification"])
                    if case.get("public_evidence"):
                        st.caption(case["public_evidence"])

                links = project.get("links", {})
                if isinstance(links, dict):
                    available_links = [(label, url) for label, url in links.items() if url]
                    if available_links:
                        link_cols = st.columns(min(3, len(available_links)))
                        for link_idx, (label, url) in enumerate(available_links):
                            with link_cols[link_idx]:
                                st.link_button(label, url, width="stretch")
    else:
        st.info("No public project records are configured.")

# ---------------------------------------------------------------------------
# VIEW 7: CERTIFICATIONS
# ---------------------------------------------------------------------------

elif st.session_state.active_view == "Certifications":
    st.markdown('<div class="section-header">Certifications</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Professional courses and verified learning credentials.</div>', unsafe_allow_html=True)
    if isinstance(certification_records, list) and certification_records:
        for cert in certification_records:
            if not isinstance(cert, dict):
                continue
            with st.container(border=True):
                st.markdown(f"### {display_value(cert.get('name'), 'Certification')}")
                if cert.get("provider"):
                    st.caption(cert["provider"])
                if cert.get("category"):
                    st.write(cert["category"])
                if cert.get("score"):
                    st.metric("Score", cert["score"])
                if cert.get("grade"):
                    st.write(f"**Grade:** {cert['grade']}")
                if cert.get("details"):
                    st.write(cert["details"])
                if cert.get("certificate_url"):
                    st.link_button("View certificate", cert["certificate_url"])
    else:
        st.info("Certification details have not been added.")

# ---------------------------------------------------------------------------
# VIEW 8: ACHIEVEMENTS
# ---------------------------------------------------------------------------

elif st.session_state.active_view == "Achievements":
    st.markdown('<div class="section-header">Achievements & Activities</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Hackathon participation, awards and extracurricular activities.</div>', unsafe_allow_html=True)
    if isinstance(achievement_records, list) and achievement_records:
        for item in achievement_records:
            if not isinstance(item, dict):
                continue
            with st.container(border=True):
                st.markdown(f"### {display_value(item.get('title'), 'Achievement')}")
                if item.get("organization"):
                    st.caption(item["organization"])
                if item.get("description"):
                    st.write(item["description"])
                if item.get("result"):
                    st.write(f"**Result:** {item['result']}")
    else:
        st.info("Achievement details have not been added.")

# ---------------------------------------------------------------------------
# VIEW 9: CONTACT
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# VIEW: RESUME
# ---------------------------------------------------------------------------

elif st.session_state.active_view == "Resume":
    st.markdown('<div class="section-header">Resume</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">A concise, ATS-friendly overview of education, projects, skills and experience.</div>', unsafe_allow_html=True)
    resume_url = social_links.get("resume_pdf") if isinstance(social_links, dict) else None

    resume_left, resume_right = st.columns([2, 1])
    with resume_left:
        st.markdown("### Niresh B.")
        st.write("B.E. Computer Science and Engineering — Artificial Intelligence and Machine Learning")
        st.write("Kathir College of Engineering")
        st.caption("Python · Java · AI/ML · NLP · RAG · Computer Vision")
    with resume_right:
        if RESUME_PATH.is_file():
            st.download_button(
                "Download resume (PDF)",
                data=RESUME_PATH.read_bytes(),
                file_name="Niresh_B_Resume.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
            )
        elif resume_url:
            st.link_button("Open resume PDF", resume_url, width="stretch")
        else:
            st.warning("Resume PDF has not been added to the assets folder.")

    if resume_url:
        st.link_button("Open public PDF", resume_url)
    st.markdown("### Selected work")
    for project_name in ["SkillPath AI", "Weather & News Briefing Agent", "ScamShield", "RoadIQ — Road Damage Detection"]:
        project = next((item for item in portfolio_projects if isinstance(item, dict) and item.get("name") == project_name), None)
        if project:
            st.markdown(f"**{project_name}**")
            st.write(project.get("tagline", ""))
    st.caption("A LinkedIn profile link can be added when the correct public URL is supplied.")

# ---------------------------------------------------------------------------

elif st.session_state.active_view == "Contact":
    st.markdown('<div class="section-header">Contact</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">For project collaboration, internships and professional opportunities.</div>', unsafe_allow_html=True)
    contact_left, contact_right = st.columns(2)
    with contact_left:
        email = contact_data.get("email") if isinstance(contact_data, dict) else None
        phone = contact_data.get("phone") if isinstance(contact_data, dict) else None
        location = contact_data.get("location") if isinstance(contact_data, dict) else None
        if email:
            st.markdown(f"**Email**  \n[{email}](mailto:{email})")
        if phone:
            st.markdown(f"**Phone**  \n[{phone}](tel:{phone})")
        if location:
            st.markdown(f"**Location**  \n{location}")
        postal = contact_data.get("postal_code") if isinstance(contact_data, dict) else None
        if postal:
            st.markdown(f"**PIN code**  \n{postal}")
    with contact_right:
        github_url = social_links.get("github") if isinstance(social_links, dict) else None
        if github_url:
            st.link_button("GitHub", github_url, width="stretch")
        resume_url = social_links.get("resume_pdf") if isinstance(social_links, dict) else None
        if resume_url:
            st.link_button("Download resume (PDF)", resume_url, width="stretch")
        linkedin_url = social_links.get("linkedin") if isinstance(social_links, dict) else None
        if linkedin_url:
            st.link_button("LinkedIn", linkedin_url, width="stretch")
        st.info("Email is the preferred channel for professional enquiries.")

# ---------------------------------------------------------------------------
# VIEW 6: SETTINGS
# ---------------------------------------------------------------------------

elif st.session_state.active_view == "Settings":
    st.markdown('<div class="section-header">Settings</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Customize chat display preferences and manage local conversation history</div>', unsafe_allow_html=True)

    st.session_state.show_confidence = st.toggle(
        "Show retrieval confidence score on AI responses",
        value=st.session_state.show_confidence,
    )
    st.session_state.show_source = st.toggle(
        "Show matching record source and category",
        value=st.session_state.show_source,
    )
    st.session_state.compact_mode = st.toggle(
        "Compact card spacing",
        value=st.session_state.compact_mode,
    )

    st.divider()
    if st.button("Clear all conversation history", type="primary"):
        st.session_state.conversations = [
            {"id": 1, "title": "New Conversation", "messages": []}
        ]
        st.session_state.active_conv_id = 1
        st.session_state.next_conv_id = 2
        st.success("All conversation history cleared.")


# ---------------------------------------------------------------------------
# VIEW 7: HELP & UPDATES (MODEL DETAILS + EVALUATION + GUIDE)
# ---------------------------------------------------------------------------

elif st.session_state.active_view == "AI Lab":
    st.markdown('<div class="section-header">AI Lab — Model Details</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Local TF-IDF retrieval architecture, training status, and evaluation metrics</div>', unsafe_allow_html=True)

    st.info(
        "NIRESH Personal AI uses a deterministic identity-intent resolver paired with a "
        "local Scikit-learn TF-IDF retrieval model. It does not use Qwen, pretrained LLMs, "
        "or external paid APIs."
    )

    metadata = read_json_safe(METADATA_PATH)
    eval_report = read_json_safe(EVAL_PATH)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Dataset Records", str(len(records)))
    with m2:
        model_questions = model.get("training_questions", "N/A") if isinstance(model, dict) else "N/A"
        st.metric("Question Examples", str(metadata.get("question_examples", model_questions)))
    with m3:
        heldout = metadata.get("heldout_question_accuracy")
        st.metric("Held-out Phrasing", f"{heldout * 100:.1f}%" if isinstance(heldout, (int, float)) else "N/A")
    with m4:
        threshold_value = model.get("threshold", DEFAULT_THRESHOLD) if isinstance(model, dict) else None
        st.metric("Threshold", f"{threshold_value:.2f}" if isinstance(threshold_value, (int, float)) else "Unavailable")

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(
            """
            <div class="nebula-card">
                <div class="nebula-card-title">Model Architecture &amp; Training</div>
                <div class="nebula-card-body">
                    <strong>Engine:</strong> Custom TF-IDF text retrieval + deterministic identity resolver<br/>
                    <strong>Vectorization:</strong> Word 1&ndash;2 n-grams (0.80) + Char 3&ndash;5 n-grams (0.20)<br/>
                    <strong>Scoring:</strong> Cosine similarity with abstention below threshold<br/>
                    <strong>Pretrained LLM / Qwen:</strong> None
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_r:
        model_kb = (MODEL_PATH.stat().st_size / 1024) if MODEL_PATH.is_file() else 0.0
        st.markdown(
            f"""
            <div class="nebula-card">
                <div class="nebula-card-title">Saved Model &amp; Dataset Status</div>
                <div class="nebula-card-body">
                    <strong>Model File:</strong> {"Loaded (" + format(model_kb, ".2f") + " KB)" if model is not None else "Not installed"}<br/>
                    <strong>Dataset File:</strong> {"Loaded (" + str(len(records)) + " records)" if records else "Not installed"}<br/>
                    <strong>Dataset Warnings:</strong> {len(dataset_warnings)}<br/>
                    <strong>Privacy:</strong> Local-only inference; no external network calls.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if eval_report:
        st.markdown('<div class="section-header" style="font-size:1.15rem; margin-top:0.75rem;">Evaluation Performance (Unseen Set)</div>', unsafe_allow_html=True)
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            st.metric("Overall Accuracy", f"{eval_report.get('overall_accuracy', 0.0) * 100:.1f}%")
        with e2:
            st.metric("Precision", f"{eval_report.get('precision', 0.0) * 100:.1f}%")
        with e3:
            st.metric("Recall", f"{eval_report.get('recall', 0.0) * 100:.1f}%")
        with e4:
            st.metric("Abstention Accuracy", f"{eval_report.get('abstention_accuracy', 0.0) * 100:.1f}%")
