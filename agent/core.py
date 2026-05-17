"""
agent/core.py
LangChain ReAct agent orchestrating vision, retrieval, and web-search tools.
LLM: Llama 3.1 8B via Groq API (llama3-8b-8192).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List, Tuple

from langchain.agents import AgentType, initialize_agent
from langchain.callbacks.base import BaseCallbackHandler
from langchain_groq import ChatGroq
from langchain.schema import AgentAction, AgentFinish, LLMResult

from tools.vision_tool import vision_tool, set_current_image
from tools.retrieval_tool import retrieval_tool
from tools.search_tool import web_search_tool

from PIL import Image


# ─── Callback: track tool calls + capture reasoning trace ─────────────────────

class AgentTracer(BaseCallbackHandler):
    """Records every tool call and the full chain-of-thought for UI display."""

    def __init__(self):
        self.tools_called: List[str] = []
        self.reasoning_trace: List[str] = []

    def on_agent_action(self, action: AgentAction, **kwargs) -> None:
        entry = f"🔧 Tool: {action.tool}\n   Input: {action.tool_input}"
        self.tools_called.append(action.tool)
        self.reasoning_trace.append(entry)

    def on_tool_end(self, output: str, **kwargs) -> None:
        # Truncate long tool outputs in trace for readability
        preview = output[:400] + ("…" if len(output) > 400 else "")
        self.reasoning_trace.append(f"   ↳ Output: {preview}")

    def on_agent_finish(self, finish: AgentFinish, **kwargs) -> None:
        self.reasoning_trace.append(f"\n✅ Final Answer: {finish.return_values.get('output', '')}")

    def on_llm_start(self, serialized, prompts, **kwargs) -> None:
        pass  # suppress noise

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        pass


# ─── System / ReAct prompt ────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a Multimodal Scene Analysis Agent. You have access to three tools:

1. vision_caption_tool — generates a detailed caption of the current image using BLIP-2.
2. knowledge_retrieval_tool — searches a local FAISS knowledge base for relevant facts.
3. web_search_tool — searches the web in real time via DuckDuckGo.

STRICT RULES:
- You MUST call vision_caption_tool FIRST, before any other tool, on every request.
- After captioning, decide which other tool(s) to call based on the question:
    • If the question is about general facts, concepts, or domain knowledge → use knowledge_retrieval_tool.
    • If the question requires current/real-world data, identification, or recent info → use web_search_tool.
    • You may call both if the question warrants it.
- Synthesise a final answer that is GROUNDED in the tool outputs. Always cite evidence.
- Be concise but thorough. Respond in the same language as the user's question.
"""

# ─── Agent factory ────────────────────────────────────────────────────────────

@dataclass
class AgentResult:
    answer: str
    tools_called: List[str]
    reasoning_trace: str
    error: str | None = None


def build_agent(groq_api_key: str):
    """Construct a fresh ReAct agent instance (stateless, safe for concurrent use)."""
    llm = ChatGroq(
        api_key=groq_api_key,
        model_name="llama3-8b-8192",
        temperature=0.2,
        max_tokens=1024,
    )

    tools = [vision_tool, retrieval_tool, web_search_tool]

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True,
        agent_kwargs={
            "prefix": SYSTEM_PROMPT,
        },
        max_iterations=6,          # guard against infinite loops
        early_stopping_method="generate",
    )
    return agent


def run_agent(
    image: Image.Image,
    question: str,
    groq_api_key: str,
) -> AgentResult:
    """
    Main entry point called by app.py.

    1. Injects the PIL image into the vision tool's module-level slot.
    2. Builds the agent with the provided Groq key.
    3. Runs the agent and returns a structured AgentResult.
    """
    if not groq_api_key or not groq_api_key.strip():
        return AgentResult(
            answer="❌ No Groq API key provided. Please enter your key in the API Key field.",
            tools_called=[],
            reasoning_trace="",
            error="missing_api_key",
        )

    # Inject image for vision tool
    set_current_image(image)

    tracer = AgentTracer()

    try:
        agent = build_agent(groq_api_key.strip())
        result = agent.invoke(
            {"input": question},
            config={"callbacks": [tracer]},
        )
        answer = result.get("output", "No answer produced.")

    except Exception as exc:  # noqa: BLE001
        error_msg = str(exc)
        # Surface rate-limit hints
        if "rate_limit" in error_msg.lower() or "429" in error_msg:
            answer = (
                "⚠️ Groq rate limit hit. Wait ~30 s and try again, "
                "or check your quota at console.groq.com."
            )
        else:
            answer = f"❌ Agent error: {error_msg}"
        tracer.reasoning_trace.append(f"ERROR: {error_msg}")
        return AgentResult(
            answer=answer,
            tools_called=list(dict.fromkeys(tracer.tools_called)),
            reasoning_trace="\n".join(tracer.reasoning_trace),
            error=error_msg,
        )

    return AgentResult(
        answer=answer,
        tools_called=list(dict.fromkeys(tracer.tools_called)),  # deduplicated, ordered
        reasoning_trace="\n".join(tracer.reasoning_trace),
    )
