"""
tools/search_tool.py
DuckDuckGo web search tool — no API key required.
Wraps langchain_community.tools.DuckDuckGoSearchRun as a LangChain Tool
with structured output limited to top-3 results.
"""

from __future__ import annotations

from langchain.tools import Tool


def _ddg_search(query: str) -> str:
    """
    Run a DuckDuckGo search and return the top results as a single string.
    Falls back gracefully if the search fails.
    """
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

        # max_results=3 keeps context tight and avoids token bloat
        wrapper = DuckDuckGoSearchAPIWrapper(max_results=3)
        searcher = DuckDuckGoSearchRun(api_wrapper=wrapper)
        raw = searcher.run(query)

        if not raw or raw.strip() == "":
            return "No web search results found for this query."

        # Prefix for agent clarity
        return f"[Web Search Results for: '{query}']\n{raw}"

    except Exception as exc:  # noqa: BLE001
        return (
            f"Web search failed: {exc}. "
            "Try rephrasing the query or use the knowledge base instead."
        )


web_search_tool = Tool(
    name="web_search_tool",
    func=_ddg_search,
    description=(
        "Searches the web using DuckDuckGo for real-time, up-to-date information. "
        "Use this tool when the question requires current facts, recent events, "
        "or information unlikely to be in the local knowledge base — for example, "
        "identifying specific landmarks, current news, or verifying facts. "
        "Input: a concise web search query string. "
        "Output: top-3 web search result snippets as a single string."
    ),
)
