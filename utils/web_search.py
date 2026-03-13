"""
utils/web_search.py
~~~~~~~~~~~~~~~~~~~~
Web search integration using Tavily API.

Public functions:
    - get_web_context(query, api_key) -> str
    - should_search_web(query) -> bool
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tavily import TavilyClient

# ─────────────────────────────────────────────
#  Keywords that signal a web search is needed
# ─────────────────────────────────────────────

_WEB_SEARCH_TRIGGERS = [
    "latest", "recent", "news", "today", "current", "now",
    "price", "stock", "weather", "live", "update", "2024", "2025", "2026",
    "who is", "what is", "when did", "how to", "where is",
    "trending", "breaking", "announcement", "release",
]


def should_search_web(query: str) -> bool:
    """
    Heuristic to decide if the query likely needs a live web search.

    Returns True if any trigger keyword is found in the query.
    """
    query_lower = query.lower()
    return any(trigger in query_lower for trigger in _WEB_SEARCH_TRIGGERS)


def get_web_context(query: str, api_key: str = "", max_results: int = 3) -> str:
    """
    Perform a Tavily web search and return a formatted context string.

    Args:
        query:       The user's query to search for.
        api_key:     Tavily API key. Falls back to TAVILY_API_KEY env var.
        max_results: Number of search results to retrieve.

    Returns:
        A formatted string of search results, or empty string on failure.
    """
    try:
        key = api_key or os.environ.get("TAVILY_API_KEY", "")
        if not key:
            return ""

        client = TavilyClient(api_key=key)
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
        )

        results = response.get("results", [])
        if not results:
            return ""

        parts = []
        for i, result in enumerate(results, 1):
            title = result.get("title", "Source")
            content = result.get("content", "").strip()
            url = result.get("url", "")
            if content:
                parts.append(f"**[{i}] {title}**\n{content}\nSource: {url}")

        return "\n\n".join(parts)

    except Exception as e:
        return f"[Web search error: {e}]"
