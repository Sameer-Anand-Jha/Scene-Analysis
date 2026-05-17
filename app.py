"""
app.py
Gradio front-end for the Multimodal Scene Analysis Agent.
Designed for HuggingFace Spaces CPU Basic (2 vCPU, 16 GB RAM).
"""

from __future__ import annotations

import os
from typing import Tuple

import gradio as gr
from PIL import Image

from agent.core import run_agent

# ─── Resolve Groq key from env (HF Spaces Secret) ────────────────────────────
_ENV_KEY = os.environ.get("GROQ_API_KEY", "")

TOOL_NAMES = {
    "vision_caption_tool": "🖼️ Vision Caption (BLIP-2)",
    "knowledge_retrieval_tool": "📚 Knowledge Retrieval (FAISS)",
    "web_search_tool": "🌐 Web Search (DuckDuckGo)",
}


# ─── Core handler ─────────────────────────────────────────────────────────────

def analyse(
    image: Image.Image | None,
    question: str,
    api_key_input: str,
) -> Tuple[str, str, str]:
    """
    Returns (final_answer, tools_used_md, reasoning_trace).
    """
    if image is None:
        return (
            "⚠️ Please upload an image first.",
            "",
            "",
        )
    if not question.strip():
        return (
            "⚠️ Please enter a question about the image.",
            "",
            "",
        )

    # Key precedence: UI input > env variable
    groq_key = api_key_input.strip() or _ENV_KEY

    result = run_agent(
        image=image,
        question=question.strip(),
        groq_api_key=groq_key,
    )

    # Build tools-used checklist
    all_tools = list(TOOL_NAMES.keys())
    tool_lines = []
    for t in all_tools:
        tick = "✅" if t in result.tools_called else "⬜"
        tool_lines.append(f"{tick}  {TOOL_NAMES[t]}")
    tools_md = "\n".join(tool_lines)

    return result.answer, tools_md, result.reasoning_trace


# ─── Gradio UI ────────────────────────────────────────────────────────────────

with gr.Blocks(
    title="Multimodal Scene Analysis Agent",
    theme=gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="sky",
        font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    ),
    css="""
    .answer-box textarea { font-size: 1.05rem; line-height: 1.6; }
    .tool-box textarea  { font-family: monospace; font-size: 0.9rem; }
    """,
) as demo:

    # ── Header ──────────────────────────────────────────────────────────────
    gr.Markdown(
        """
        # 🤖 Multimodal Scene Analysis Agent
        **Upload an image → ask any question → watch the agent reason autonomously**

        The agent uses **BLIP-2** (vision), **FAISS RAG** (local knowledge),
        and **DuckDuckGo** (web search) — orchestrated by **LangChain ReAct** on
        **Llama 3.1 8B** via **Groq**.
        """
    )

    # ── API Key (hidden if already set via env) ──────────────────────────────
    with gr.Row(visible=(_ENV_KEY == "")):
        api_key_box = gr.Textbox(
            label="🔑 Groq API Key",
            placeholder="gsk_…  (get a free key at console.groq.com)",
            type="password",
            scale=2,
        )

    # If key is in env, create hidden box still bound to the handler
    if _ENV_KEY != "":
        api_key_box = gr.Textbox(value="", visible=False)

    # ── Main input row ───────────────────────────────────────────────────────
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                label="📷 Upload Image",
                type="pil",
                height=320,
            )
        with gr.Column(scale=1):
            question_input = gr.Textbox(
                label="❓ Your Question",
                placeholder="e.g. What landmark is this? What activity is happening?",
                lines=3,
            )
            gr.Examples(
                examples=[
                    ["What objects are visible in this image?"],
                    ["What is the historical significance of this place?"],
                    ["What activity is taking place and what equipment is being used?"],
                    ["Describe the mood and atmosphere of this scene."],
                    ["What country or region does this scene likely depict?"],
                ],
                inputs=question_input,
                label="💡 Example Questions",
            )
            submit_btn = gr.Button("🚀 Analyse", variant="primary", size="lg")

    # ── Output section ───────────────────────────────────────────────────────
    with gr.Row():
        with gr.Column(scale=2):
            answer_output = gr.Textbox(
                label="📝 Final Answer",
                lines=8,
                elem_classes=["answer-box"],
                interactive=False,
            )
        with gr.Column(scale=1):
            tools_output = gr.Textbox(
                label="🛠️ Tools Used",
                lines=6,
                elem_classes=["tool-box"],
                interactive=False,
            )

    with gr.Accordion("🧠 Agent Reasoning Trace", open=False):
        trace_output = gr.Textbox(
            label="Chain-of-Thought",
            lines=20,
            interactive=False,
            show_copy_button=True,
        )

    # ── Bind events ──────────────────────────────────────────────────────────
    submit_btn.click(
        fn=analyse,
        inputs=[image_input, question_input, api_key_box],
        outputs=[answer_output, tools_output, trace_output],
        show_progress="full",
    )
    question_input.submit(
        fn=analyse,
        inputs=[image_input, question_input, api_key_box],
        outputs=[answer_output, tools_output, trace_output],
    )

    # ── Footer ───────────────────────────────────────────────────────────────
    gr.Markdown(
        """
        ---
        Built with ❤️ | BLIP-2 · FAISS · LangChain ReAct · Groq · Gradio
        | [GitHub](https://github.com) | [HuggingFace](https://huggingface.co)
        """
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
