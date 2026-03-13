import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain_groq import ChatGroq
from config.config import GROQ_API_KEY, DEFAULT_GROQ_MODEL


def get_chatgroq_model(api_key: str = None, model: str = None) -> ChatGroq:
    """
    Initialize and return the Groq chat model.

    Args:
        api_key: Groq API key. Falls back to config/env variable if not provided.
        model:   Model name.  Falls back to DEFAULT_GROQ_MODEL if not provided.

    Returns:
        ChatGroq instance ready to invoke.

    Raises:
        RuntimeError: If the model cannot be initialised.
    """
    try:
        resolved_key = api_key or GROQ_API_KEY
        resolved_model = model or DEFAULT_GROQ_MODEL

        if not resolved_key:
            raise ValueError(
                "Groq API key is missing. "
                "Set GROQ_API_KEY env var or enter it in the sidebar."
            )

        groq_model = ChatGroq(
            api_key=resolved_key,
            model=resolved_model,
        )
        return groq_model

    except Exception as e:
        raise RuntimeError(f"Failed to initialise Groq model: {str(e)}")