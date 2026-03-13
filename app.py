"""
app.py — NeoStats AI Assistant
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A Streamlit chatbot featuring:
  1. Groq LLM backend (llama-3.3-70b-versatile by default)
  2. RAG — upload PDF/TXT/DOCX, ask questions against your documents
  3. Live Web Search via Tavily (auto-triggered or manual)
  4. Response Mode toggle: Concise ↔ Detailed
"""

import streamlit as st
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from config.config import (
    GROQ_MODELS,
    DEFAULT_GROQ_MODEL,
    RESPONSE_MODES,
    DEFAULT_RESPONSE_MODE,
    APP_TITLE,
    APP_ICON,
    MAX_CHAT_HISTORY,
)
from models.llm import get_chatgroq_model
from models.embeddings import retrieve_context, process_uploaded_file
from utils.web_search import get_web_context, should_search_web


# ─────────────────────────────────────────────────────────────────────────────
#  Page configuration
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  Custom CSS — premium dark theme
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        min-height: 100vh;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(255,255,255,0.04);
        border-right: 1px solid rgba(255,255,255,0.1);
    }
    section[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }

    /* Chat messages */
    .stChatMessage {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        border-radius: 12px !important;
        margin-bottom: 8px !important;
        backdrop-filter: blur(10px);
    }

    /* Chat input */
    .stChatInputContainer textarea {
        background: rgba(255,255,255,0.07) !important;
        border: 1px solid rgba(99,102,241,0.5) !important;
        border-radius: 12px !important;
        color: #f0f4ff !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(99,102,241,0.4) !important;
    }

    /* Headers */
    h1, h2, h3 {
        color: #a5b4fc !important;
    }

    /* Info / success boxes */
    .stInfo, .stSuccess, .stWarning, .stError {
        border-radius: 10px !important;
    }

    /* Badge pills */
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 600;
        margin-right: 4px;
    }
    .badge-rag  { background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid #34d399; }
    .badge-web  { background: rgba(59,130,246,0.2); color: #60a5fa; border: 1px solid #60a5fa; }
    .badge-groq { background: rgba(168,85,247,0.2); color: #c084fc; border: 1px solid #c084fc; }

    /* Divider */
    hr { border-color: rgba(255,255,255,0.1) !important; }

    /* Source expander */
    details summary {
        color: #94a3b8 !important;
        font-size: 13px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────

def init_session():
    defaults = {
        "messages": [],
        "vectorstore": None,
        "uploaded_files": [],
        "groq_api_key": "",
        "tavily_api_key": "",
        "selected_model": DEFAULT_GROQ_MODEL,
        "response_mode": DEFAULT_RESPONSE_MODE,
        "web_search_enabled": True,
        "rag_enabled": True,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session()


# ─────────────────────────────────────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(f"## {APP_ICON} {APP_TITLE}")
    st.markdown("---")

    # ── API Keys ──────────────────────────────────────────────────────────────
    st.markdown("### 🔑 API Keys")

    groq_key_input = st.text_input(
        "Groq API Key",
        value=st.session_state.groq_api_key,
        type="password",
        placeholder="gsk_...",
        help="Get your key at https://console.groq.com/keys",
    )
    if groq_key_input:
        st.session_state.groq_api_key = groq_key_input

    tavily_key_input = st.text_input(
        "Tavily API Key (Web Search)",
        value=st.session_state.tavily_api_key,
        type="password",
        placeholder="tvly-...",
        help="Get your key at https://app.tavily.com — optional",
    )
    if tavily_key_input:
        st.session_state.tavily_api_key = tavily_key_input

    st.markdown("---")

    # ── Model selection ───────────────────────────────────────────────────────
    st.markdown("### 🤖 Model")
    selected_model = st.selectbox(
        "Groq Model",
        options=GROQ_MODELS,
        index=GROQ_MODELS.index(st.session_state.selected_model)
        if st.session_state.selected_model in GROQ_MODELS
        else 0,
    )
    st.session_state.selected_model = selected_model

    st.markdown("---")

    # ── Response mode ─────────────────────────────────────────────────────────
    st.markdown("### ⚡ Response Mode")
    mode_options = list(RESPONSE_MODES.keys())
    selected_mode = st.radio(
        "Choose style:",
        options=mode_options,
        index=mode_options.index(st.session_state.response_mode),
        horizontal=True,
    )
    st.session_state.response_mode = selected_mode

    mode_desc = {
        "Concise":  "📌 Short, direct answers — 2-4 sentences.",
        "Detailed": "📖 Comprehensive replies with examples & structure.",
    }
    st.caption(mode_desc.get(selected_mode, ""))

    st.markdown("---")

    # ── Features toggles ──────────────────────────────────────────────────────
    st.markdown("### ⚙️ Features")
    st.session_state.rag_enabled = st.toggle(
        "📄 RAG (Document Q&A)", value=st.session_state.rag_enabled
    )
    st.session_state.web_search_enabled = st.toggle(
        "🌐 Live Web Search", value=st.session_state.web_search_enabled
    )

    st.markdown("---")

    # ── Document upload ───────────────────────────────────────────────────────
    if st.session_state.rag_enabled:
        st.markdown("### 📂 Upload Documents")
        uploaded_files = st.file_uploader(
            "PDF, TXT, or DOCX",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            help="These documents will be embedded and used for RAG Q&A.",
        )

        if uploaded_files:
            new_files = [
                f for f in uploaded_files
                if f.name not in st.session_state.uploaded_files
            ]
            if new_files:
                with st.spinner("📥 Indexing documents…"):
                    for f in new_files:
                        try:
                            st.session_state.vectorstore = process_uploaded_file(
                                f.read(), f.name, st.session_state.vectorstore
                            )
                            st.session_state.uploaded_files.append(f.name)
                        except Exception as e:
                            st.error(f"❌ Error indexing {f.name}: {e}")

                st.success(
                    f"✅ {len(new_files)} file(s) indexed! "
                    f"Total: {len(st.session_state.uploaded_files)}"
                )

        if st.session_state.uploaded_files:
            st.markdown("**Indexed files:**")
            for fname in st.session_state.uploaded_files:
                st.markdown(f"- 📄 `{fname}`")

            if st.button("🗑️ Clear Documents", use_container_width=True):
                st.session_state.vectorstore = None
                st.session_state.uploaded_files = []
                st.rerun()

        st.markdown("---")

    # ── Clear chat ────────────────────────────────────────────────────────────
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    # ── Status indicators ─────────────────────────────────────────────────────
    st.markdown("### 📊 Status")
    groq_status = "🟢 Ready" if st.session_state.groq_api_key else "🔴 No key set"
    rag_status = (
        f"🟢 {len(st.session_state.uploaded_files)} file(s)"
        if st.session_state.vectorstore
        else "⚪ No documents"
    )
    web_status = "🟢 Ready" if st.session_state.tavily_api_key else "⚪ No key set"

    st.markdown(f"**Groq LLM:** {groq_status}")
    if st.session_state.rag_enabled:
        st.markdown(f"**RAG:** {rag_status}")
    if st.session_state.web_search_enabled:
        st.markdown(f"**Web Search:** {web_status}")


# ─────────────────────────────────────────────────────────────────────────────
#  Main chat area
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(f"# {APP_ICON} {APP_TITLE}")
st.markdown(
    "Powered by **Groq** · **RAG** · **Live Web Search** ·"
    f" Mode: **{st.session_state.response_mode}**"
)
st.markdown("---")

# ── Guard: require Groq key ───────────────────────────────────────────────────
if not st.session_state.groq_api_key:
    st.warning(
        "⚠️ **Groq API key required.** "
        "Enter your key in the sidebar to start chatting.\n\n"
        "Get a free key at https://console.groq.com/keys"
    )
    st.stop()

# ── Display chat history ──────────────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("📚 Sources used"):
                st.markdown(message["sources"])


# ─────────────────────────────────────────────────────────────────────────────
#  Chat response logic
# ─────────────────────────────────────────────────────────────────────────────

def build_system_prompt(response_mode: str, rag_context: str, web_context: str) -> str:
    """Compose the full system prompt combining mode, RAG, and web context."""
    mode_instruction = RESPONSE_MODES[response_mode]

    base_prompt = (
        "You are NeoStats AI Assistant — a helpful, knowledgeable, and friendly AI. "
        "You use retrieved document context and live web results when available "
        "to give accurate, grounded answers. Always be honest when you are unsure.\n\n"
        f"**Response Style:** {mode_instruction}"
    )

    if rag_context:
        base_prompt += (
            f"\n\n---\n"
            f"**Relevant Document Context (use this to answer):**\n{rag_context}"
        )

    if web_context:
        base_prompt += (
            f"\n\n---\n"
            f"**Live Web Search Results (use when document context is insufficient):**\n{web_context}"
        )

    return base_prompt


def get_chat_response(prompt: str) -> tuple[str, str]:
    """
    Build context → compose prompt → call Groq → return (response, sources_text).

    Returns:
        A tuple of (assistant_response: str, sources_summary: str).
    """
    try:
        chat_model = get_chatgroq_model(
            api_key=st.session_state.groq_api_key,
            model=st.session_state.selected_model,
        )
    except RuntimeError as e:
        return str(e), ""

    # Retrieve RAG context
    rag_context = ""
    sources_parts = []
    if st.session_state.rag_enabled and st.session_state.vectorstore:
        try:
            rag_context = retrieve_context(st.session_state.vectorstore, prompt)
            if rag_context:
                sources_parts.append("📄 **Document context retrieved via RAG**")
        except Exception as e:
            rag_context = ""

    # Retrieve web search context
    web_context = ""
    if st.session_state.web_search_enabled and st.session_state.tavily_api_key:
        try:
            if should_search_web(prompt) or not rag_context:
                web_context = get_web_context(
                    prompt, api_key=st.session_state.tavily_api_key
                )
                if web_context:
                    sources_parts.append("🌐 **Live web search results used**")
        except Exception:
            web_context = ""

    # Build system prompt
    system_prompt = build_system_prompt(
        st.session_state.response_mode, rag_context, web_context
    )

    # Build message history (trimmed to avoid context overrun)
    formatted_messages = [SystemMessage(content=system_prompt)]
    history = st.session_state.messages[-MAX_CHAT_HISTORY:]
    for msg in history:
        if msg["role"] == "user":
            formatted_messages.append(HumanMessage(content=msg["content"]))
        else:
            formatted_messages.append(AIMessage(content=msg["content"]))

    # Invoke model
    try:
        response = chat_model.invoke(formatted_messages)
        return response.content, "\n".join(sources_parts)
    except Exception as e:
        return f"❌ Error getting response: {str(e)}", ""


# ── Chat input & response ─────────────────────────────────────────────────────

if prompt := st.chat_input("Ask me anything…"):
    # Trim history if too long
    if len(st.session_state.messages) > MAX_CHAT_HISTORY * 2:
        st.session_state.messages = st.session_state.messages[-MAX_CHAT_HISTORY:]

    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate assistant response
    with st.chat_message("assistant"):
        # Show appropriate spinner based on features
        spinner_text = "🧠 Thinking…"
        if st.session_state.rag_enabled and st.session_state.vectorstore:
            spinner_text = "📄 Searching documents & generating response…"
        if st.session_state.web_search_enabled and st.session_state.tavily_api_key:
            spinner_text = "🌐 Searching the web & generating response…"

        with st.spinner(spinner_text):
            response, sources = get_chat_response(prompt)

        st.markdown(response)

        # Mode + source badges
        mode_badge = f'<span class="badge badge-groq">⚡ {st.session_state.response_mode}</span>'
        rag_badge = (
            '<span class="badge badge-rag">📄 RAG</span>'
            if st.session_state.rag_enabled and st.session_state.vectorstore
            else ""
        )
        web_badge = (
            '<span class="badge badge-web">🌐 Web</span>'
            if sources and "web search" in sources.lower()
            else ""
        )
        st.markdown(
            f'<div style="margin-top:6px">{mode_badge}{rag_badge}{web_badge}</div>',
            unsafe_allow_html=True,
        )

        if sources:
            with st.expander("📚 Sources used"):
                st.markdown(sources)

    # Persist in session state
    st.session_state.messages.append(
        {"role": "assistant", "content": response, "sources": sources}
    )