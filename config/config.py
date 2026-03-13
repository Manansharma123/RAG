import os
from dotenv import load_dotenv

# Load .env file automatically
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# ─────────────────────────────────────────────
#  API Keys  (set as env vars or fill in here)
# ─────────────────────────────────────────────

# Groq API Key — https://console.groq.com/keys
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()

# Tavily Web Search API Key — https://app.tavily.com/
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "").strip()

# ─────────────────────────────────────────────
#  Groq Model Settings
# ─────────────────────────────────────────────

GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

# ─────────────────────────────────────────────
#  RAG Settings
# ─────────────────────────────────────────────

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K_RESULTS = 4

# ─────────────────────────────────────────────
#  Response Mode Settings
# ─────────────────────────────────────────────

RESPONSE_MODES = {
    "Concise": "Keep your response SHORT and CONCISE — 2-4 sentences max. Be direct and to the point.",
    "Detailed": "Provide a COMPREHENSIVE and DETAILED response. Use bullet points, headers, and examples where helpful. Be thorough.",
}

DEFAULT_RESPONSE_MODE = "Concise"

# ─────────────────────────────────────────────
#  App Settings
# ─────────────────────────────────────────────

APP_TITLE = "NeoStats AI Assistant"
APP_ICON = "🧠"
MAX_CHAT_HISTORY = 20
