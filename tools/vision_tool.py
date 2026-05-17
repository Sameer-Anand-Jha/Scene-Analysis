"""
tools/vision_tool.py
BLIP-2 image captioning tool — CPU-only, lazy-loaded, LangChain-compatible.
"""

from __future__ import annotations

import io
import base64
from functools import lru_cache
from typing import Union

from langchain.tools import Tool
from PIL import Image


# ─── Lazy model loader ────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_blip2():
    """Load BLIP-2 once and cache. Float32, CPU only."""
    from transformers import Blip2Processor, Blip2ForConditionalGeneration
    import torch

    print("[VisionTool] Loading BLIP-2 (first call — ~1–2 min on cold start)…")
    processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    model = Blip2ForConditionalGeneration.from_pretrained(
        "Salesforce/blip2-opt-2.7b",
        torch_dtype=torch.float32,   # CPU-safe; no bfloat16
        device_map="cpu",
    )
    model.eval()
    print("[VisionTool] BLIP-2 ready.")
    return processor, model


# ─── Core inference ───────────────────────────────────────────────────────────

def caption_image(image: Union[Image.Image, str, bytes]) -> str:
    """
    Generate a detailed caption for the given image.

    Parameters
    ----------
    image : PIL.Image.Image | str (base64) | bytes
        The image to caption.

    Returns
    -------
    str
        A detailed natural-language caption.
    """
    import torch

    # Normalise input to PIL
    if isinstance(image, str):
        # Assume base64-encoded string
        image_bytes = base64.b64decode(image)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    elif isinstance(image, bytes):
        image = Image.open(io.BytesIO(image)).convert("RGB")
    elif isinstance(image, Image.Image):
        image = image.convert("RGB")
    else:
        return "Error: unsupported image type passed to vision tool."

    processor, model = _load_blip2()

    # Unconditional captioning
    inputs = processor(images=image, return_tensors="pt").to("cpu")
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=100,
            num_beams=4,
            early_stopping=True,
        )
    caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

    # Conditional pass for richer detail
    prompt = "Question: Describe this image in detail including objects, colors, scene, and context. Answer:"
    inputs_cond = processor(images=image, text=prompt, return_tensors="pt").to("cpu")
    with torch.no_grad():
        gen_ids_cond = model.generate(
            **inputs_cond,
            max_new_tokens=150,
            num_beams=4,
            early_stopping=True,
        )
    detailed = processor.batch_decode(gen_ids_cond, skip_special_tokens=True)[0].strip()

    return f"Caption: {caption}\nDetailed description: {detailed}"


# ─── LangChain Tool wrapper ───────────────────────────────────────────────────

def _vision_tool_func(input_str: str) -> str:
    """
    LangChain tool entry point.
    The agent passes a base64 image string or a 'USE_CURRENT_IMAGE' sentinel.
    The actual PIL image is injected via the module-level _CURRENT_IMAGE variable.
    """
    global _CURRENT_IMAGE  # noqa: PLW0603
    if _CURRENT_IMAGE is None:
        return "Error: No image has been loaded. Please provide an image first."
    return caption_image(_CURRENT_IMAGE)


# Module-level image slot — set by app.py before agent invocation
_CURRENT_IMAGE: Union[Image.Image, None] = None


def set_current_image(img: Image.Image) -> None:
    """Called by app.py to inject the current image before agent runs."""
    global _CURRENT_IMAGE  # noqa: PLW0603
    _CURRENT_IMAGE = img


vision_tool = Tool(
    name="vision_caption_tool",
    func=_vision_tool_func,
    description=(
        "Generates a detailed caption and description of the current image using BLIP-2. "
        "Always call this tool FIRST to understand what is in the image before answering "
        "any question. Input: any string (ignored — uses the already-loaded image). "
        "Output: a detailed text description of the image."
    ),
)
