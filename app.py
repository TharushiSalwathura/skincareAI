"""
app.py — Streamlit Frontend for Beauty AI
==========================================
Clean, chat-first UI with accessible sidebar contrast and readable chat bubbles.

Secrets (`.streamlit/secrets.toml`):
    GROQ_API_KEY = "..."
    OPENROUTER_API_KEY = "..."
"""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any, Optional

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Beauty AI · Skincare Advisor",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------
def _secret(name: str) -> Optional[str]:
    try:
        val = st.secrets.get(name)  # type: ignore[attr-defined]
        if val:
            return str(val)
    except Exception:  # noqa: BLE001
        pass
    return os.getenv(name)


GROQ_API_KEY = _secret("GROQ_API_KEY")
OPENROUTER_API_KEY = _secret("OPENROUTER_API_KEY")

SKIN_TYPES = [
    "not specified",
    "normal",
    "dry",
    "oily",
    "combination",
    "sensitive",
    "acne-prone",
    "mature",
]

EXAMPLE_PROMPTS = [
    "Can I use retinol with salicylic acid?",
    "Gentle routine for sensitive dry skin",
    "What does niacinamide do?",
]

CHROMA_DIR = Path("./chroma_db")

# ---------------------------------------------------------------------------
# CSS — contrast + chat bubble layout (Tailwind-equivalent tokens)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,560;9..144,650&family=Manrope:wght@400;500;600;700&display=swap');

    :root {
        --ink: #0f172a;          /* slate-900 */
        --leaf: #059669;         /* emerald-600 */
        --leaf-deep: #047857;    /* emerald-700 */
        --leaf-soft: #d1fae5;    /* emerald-100 */
        --emerald-200: #a7f3d0;
        --sand: #f3ebe3;
        --line: #d5e3dc;
        --muted: #5a7268;
        --danger: #b42318;
    }

    .stApp {
        background:
            radial-gradient(ellipse 90% 55% at 0% -5%, #d9ebe3 0%, transparent 55%),
            radial-gradient(ellipse 70% 45% at 100% 0%, #f0e4db 0%, transparent 50%),
            #f7faf8;
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
    }

    #MainMenu, footer, header { visibility: hidden; }
    div[data-testid="stToolbar"] { display: none; }

    /* max-w-3xl + pb-24 for bottom chat input */
    .block-container {
        max-width: 48rem !important;
        padding-top: 1.25rem !important;
        padding-bottom: 6rem !important;
    }

    .hero-brand {
        font-family: 'Fraunces', Georgia, serif;
        font-size: clamp(2rem, 4vw, 2.75rem);
        font-weight: 650;
        color: var(--ink);
        margin: 0.4rem 0 0.2rem;
        letter-spacing: -0.02em;
        line-height: 1.1;
    }
    .hero-sub {
        color: var(--muted);
        font-size: 1.02rem;
        margin: 0 0 1.1rem;
        max-width: 34rem;
        line-height: 1.45;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        background: var(--leaf-soft);
        color: var(--leaf-deep);
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    .status-pill .dot {
        width: 7px; height: 7px; border-radius: 50%;
        background: var(--leaf);
    }
    .status-pill.bad { background: #fdecea; color: var(--danger); }
    .status-pill.bad .dot { background: var(--danger); }

    .welcome-card {
        background: rgba(255,255,255,0.88);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.25rem 1.35rem;
        margin: 0.5rem 0 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .welcome-card h3 {
        font-family: 'Fraunces', Georgia, serif !important;
        font-size: 1.25rem !important;
        margin: 0 0 0.4rem !important;
        color: var(--ink) !important;
    }
    .welcome-card p { color: var(--muted); margin: 0; line-height: 1.5; }

    /* Tags: mt-4 flex gap-2 flex-wrap */
    .meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 1rem;
        padding-top: 0.1rem;
    }
    .chip {
        display: inline-block;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        background: var(--sand);
        color: #6a4e3a;
        font-size: 0.75rem;
        font-weight: 600;
        line-height: 1.25;
    }
    .chip.safe {
        background: var(--leaf-soft);
        color: var(--leaf-deep);
    }

    /* ----- Chat bubbles ----- */
    div[data-testid="stChatMessage"] {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 1rem;
        padding: 1.25rem 1.5rem !important; /* p-5 */
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        line-height: 1.625; /* leading-relaxed */
        gap: 0.85rem !important;
        align-items: flex-start !important;
    }
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
        line-height: 1.625 !important;
        color: var(--ink) !important;
    }
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] .skin-warning {
        margin: 0.85rem 0 0 !important;
        padding: 0.55rem 0.75rem !important;
        border-radius: 0.65rem !important;
        border: 1px solid #f5c2c0 !important;
        background: #fef3f2 !important;
        color: var(--danger) !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
        line-height: 1.4 !important;
    }

    /* User bubble — light slate + subtle shadow */
    div[data-testid="stChatMessage"]:has(img[alt="🧑"]) {
        background: #f8fafc !important;
        border-color: #e2e8f0 !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05) !important;
    }

    /* AI card — more padding */
    div[data-testid="stChatMessage"]:has(img[alt="🌿"]) {
        background: #ffffff !important;
        border-color: #cce3d8 !important;
        padding: 1.5rem !important; /* p-6 */
    }

    div[data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        background: rgba(255,255,255,0.5);
        margin-top: 0.75rem;
    }

    /* ----- Sidebar ----- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(185deg, #16352c 0%, #1f463a 55%, #243f36 100%);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
        max-width: none !important;
        padding-bottom: 2rem !important;
    }

    .sidebar-brand {
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.45rem;
        font-weight: 650;
        color: #f3faf7 !important;
        margin-bottom: 0.15rem;
    }

    section[data-testid="stSidebar"] label {
        color: #d1fae5 !important;
        font-weight: 600 !important;
    }

    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: var(--emerald-200) !important;
    }

    /* Select: light surface + dark selected value (slate-900) */
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background: #f8fafc !important;
        border: 1px solid #6ee7b7 !important;
        border-radius: 0.65rem !important;
        min-height: 2.6rem;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] * {
        color: #0f172a !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] svg {
        fill: #0f172a !important;
    }
    div[data-baseweb="popover"] li,
    div[data-baseweb="menu"] li,
    ul[role="listbox"] li {
        color: #0f172a !important;
    }

    /* Clear conversation — border-emerald-600 secondary */
    section[data-testid="stSidebar"] button {
        background: transparent !important;
        border: 1.5px solid #059669 !important;
        color: #a7f3d0 !important;
        font-weight: 600 !important;
        border-radius: 0.7rem !important;
    }
    section[data-testid="stSidebar"] button:hover {
        background: rgba(5, 150, 105, 0.22) !important;
        color: #ecfdf5 !important;
        border-color: #10b981 !important;
    }
    section[data-testid="stSidebar"] button p,
    section[data-testid="stSidebar"] button span {
        color: inherit !important;
    }

    .sidebar-disclaimer {
        color: #a7f3d0 !important; /* text-emerald-200 */
        font-size: 0.8rem !important;
        line-height: 1.45 !important;
        margin-top: 0.35rem;
    }

    section[data-testid="stSidebar"] hr {
        border-color: rgba(167, 243, 208, 0.25) !important;
    }

    .agent-card {
        border-left: 3px solid var(--leaf);
        padding: 0.55rem 0.75rem;
        margin: 0.4rem 0;
        background: rgba(255,255,255,0.55);
        border-radius: 0 8px 8px 0;
    }
    .pattern-tag {
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #9a6b45;
        margin-bottom: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Preparing your skincare library…")
def warm_vectorstore():
    from agents import get_vectorstore

    return get_vectorstore()


def chroma_ready() -> bool:
    return CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir())


def run_query(
    query: str, skin_type: str, model_id: str, use_full_react: bool
) -> dict[str, Any]:
    from agents import run_beauty_pipeline

    return run_beauty_pipeline(
        query=query,
        skin_type=skin_type,
        groq_api_key=GROQ_API_KEY,
        openrouter_api_key=OPENROUTER_API_KEY,
        openrouter_model=model_id,
        use_full_react=use_full_react,
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
model_id = "openai/gpt-4o-mini"
show_traces = False
show_draft = False
use_full_react = False

with st.sidebar:
    st.markdown('<p class="sidebar-brand">Beauty AI</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sidebar-disclaimer" style="margin-bottom:1rem">Your personal skincare guide</p>',
        unsafe_allow_html=True,
    )

    skin_type = st.selectbox(
        "My skin type",
        SKIN_TYPES,
        index=0,
        help="Used to tailor recommendations and safety checks.",
    )

    st.markdown("")
    if st.button("Clear conversation", use_container_width=True, type="secondary"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown(
        '<p class="sidebar-disclaimer">Not medical advice · For learning &amp; demos</p>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
kb_ok = chroma_ready()
groq_ok = bool(GROQ_API_KEY)
or_ok = bool(OPENROUTER_API_KEY)
system_ok = kb_ok and groq_ok and or_ok

st.markdown('<p class="hero-brand">Beauty AI</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">Ask about products, ingredients, and routines. '
    "Answers are grounded in skincare docs and checked for safety conflicts.</p>",
    unsafe_allow_html=True,
)

if system_ok:
    st.markdown(
        '<span class="status-pill"><span class="dot"></span> Ready to chat</span>',
        unsafe_allow_html=True,
    )
    try:
        warm_vectorstore()
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not load the product library: {exc}")
else:
    st.markdown(
        '<span class="status-pill bad"><span class="dot"></span> Setup needed</span>',
        unsafe_allow_html=True,
    )
    if not kb_ok:
        st.info(
            "Product library missing. In the terminal run:\n\n"
            "`python generate_sample_data.py` then `python ingest.py --reset`"
        )
    if not groq_ok or not or_ok:
        st.error(
            "Add `GROQ_API_KEY` and `OPENROUTER_API_KEY` in `.streamlit/secrets.toml`."
        )


# ---------------------------------------------------------------------------
# Chat helpers
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


def render_trace(traces: list[dict[str, Any]]) -> None:
    if not traces:
        return
    with st.expander("How this answer was built", expanded=False):
        st.caption("Design patterns: Router → Tool-Use → Reflection")
        for step in traces:
            agent = html.escape(str(step.get("agent", "Agent")))
            pattern = html.escape(str(step.get("pattern", "")))
            model = html.escape(str(step.get("model", "")))
            status = html.escape(str(step.get("status", "ok")))
            thought = step.get("thought", "")
            tools = step.get("tools_used") or []
            risk = step.get("risk_level")
            issues = step.get("issues_found") or []

            st.markdown(
                f"""
                <div class="agent-card">
                  <div class="pattern-tag">{pattern}</div>
                  <strong>{agent}</strong>
                  <div style="font-size:0.82rem;color:#5a7268;margin-top:0.15rem">
                    {model} · {status}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if thought:
                st.write(thought)
            if tools:
                for t in tools:
                    st.code(f"{t.get('name')}({t.get('args')})", language="text")
            if risk:
                st.write(f"Risk level: **{risk}**")
            if issues:
                for issue in issues:
                    st.write(f"• {issue}")
            preview = step.get("retrieval_preview")
            if preview:
                with st.popover("Sources preview"):
                    st.text(preview)


def render_assistant_message(content: str, meta: dict[str, Any]) -> None:
    st.markdown(content)

    risk = str(meta.get("risk_level") or "low").lower()
    if risk in ("medium", "high"):
        st.markdown(
            '<p class="skin-warning">Warning: This may be harsh for your skin type.</p>',
            unsafe_allow_html=True,
        )

    chips: list[str] = []
    if meta.get("category"):
        chips.append(
            f'<span class="chip">{html.escape(str(meta["category"]))}</span>'
        )
    if meta.get("critique"):
        chips.append('<span class="chip safe">Safety checked</span>')
    if chips:
        st.markdown(
            f'<div class="meta-row">{"".join(chips)}</div>',
            unsafe_allow_html=True,
        )

    if show_draft and meta.get("rag_draft"):
        with st.expander("Draft before safety check", expanded=False):
            st.markdown(meta["rag_draft"])

    if show_traces and meta.get("trace"):
        render_trace(meta["trace"])


# ---------------------------------------------------------------------------
# Empty state
# ---------------------------------------------------------------------------
if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-card">
          <h3>Hi — what should we look at today?</h3>
          <p>Pick a skin type on the left, then ask a question or try a suggestion below.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(len(EXAMPLE_PROMPTS))
    for col, example in zip(cols, EXAMPLE_PROMPTS):
        if col.button(example, use_container_width=True, key=f"ex_{example}"):
            st.session_state._pending_prompt = example
            st.rerun()


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🌿"):
        if msg["role"] == "assistant":
            render_assistant_message(msg["content"], msg.get("meta") or {})
        else:
            st.markdown(msg["content"])


# ---------------------------------------------------------------------------
# Input (Streamlit pins this to the bottom)
# ---------------------------------------------------------------------------
pending = st.session_state.pop("_pending_prompt", None)
prompt = pending or st.chat_input("Ask about products, ingredients, or routines…")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🌿"):
        if not system_ok:
            st.error("Please finish setup (API keys + product library), then try again.")
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "I need API keys and the product library before I can help.",
                    "meta": {},
                }
            )
        else:
            with st.spinner("Checking your question…"):
                try:
                    result = run_query(prompt, skin_type, model_id, use_full_react)
                    answer = result.get("final_answer") or (
                        "I couldn't generate an answer. Please try again."
                    )
                    meta = {
                        "category": result.get("category", ""),
                        "rag_draft": result.get("rag_response", ""),
                        "critique": result.get("safety_critique", ""),
                        "risk_level": result.get("risk_level", "low"),
                        "trace": result.get("agent_trace") or [],
                    }
                    render_assistant_message(answer, meta)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "meta": meta}
                    )
                except Exception as exc:  # noqa: BLE001
                    err_msg = (
                        "Something went wrong while answering. "
                        "Please try again in a moment."
                    )
                    st.error(err_msg)
                    with st.expander("Error details", expanded=False):
                        st.exception(exc)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": err_msg, "meta": {}}
                    )

# Added quick suggestion chips

# Enhanced trace expanders UI

# Fixed session state initialization
