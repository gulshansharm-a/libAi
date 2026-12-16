import os
import json
import uuid
import asyncio
import threading
from typing import Any, Dict, List, Optional, Union, Literal

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoProcessor,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

# -----------------------
# Config
# -----------------------
MODEL_ID = os.getenv("MODEL_ID", "google/gemma-3n-E4B-it")
MODEL_DIR = os.getenv("MODEL_DIR", os.path.join("models", MODEL_ID.replace("/", "--")))
QUANT_MODE = os.getenv("QUANT_MODE", "4bit").lower()  # 4bit | 8bit | none
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "512"))
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "4"))  # max parallel generations
DEVICE_MAP = os.getenv("DEVICE_MAP", "auto")  # uses GPU when available

# Semaphore to cap concurrent generations (multi-user support)
_generation_semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

_model = None
_tokenizer = None
_processor = None
_model_lock = threading.Lock()


def _get_quant_config():
    if QUANT_MODE == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    if QUANT_MODE == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


def _load_source():
    # Prefer local directory if it exists, else fall back to HF model id
    if os.path.isdir(MODEL_DIR) and os.listdir(MODEL_DIR):
        return MODEL_DIR
    return MODEL_ID


def load_model():
    """Load model/tokenizer once (thread-safe)."""
    global _model, _tokenizer, _processor
    if _model is not None:
        return _model, _tokenizer, _processor

    with _model_lock:
        if _model is not None:
            return _model, _tokenizer, _processor

        source = _load_source()
        quant_config = _get_quant_config()

        print(f"[model] Loading from: {source}")
        print(f"[model] Quantization: {QUANT_MODE}")
        print(f"[model] CUDA available: {torch.cuda.is_available()}")

        tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
        # some models expose a processor; fall back to tokenizer-only
        processor = None
        try:
            processor = AutoProcessor.from_pretrained(source, trust_remote_code=True)
        except Exception:
            processor = None

        model_kwargs: Dict[str, Any] = {
            "device_map": DEVICE_MAP,
            "trust_remote_code": True,
        }
        if quant_config is not None:
            model_kwargs["quantization_config"] = quant_config
        else:
            # no quantization: prefer bf16/fp16 on GPU
            if torch.cuda.is_available():
                model_kwargs["torch_dtype"] = torch.bfloat16
            else:
                model_kwargs["torch_dtype"] = torch.float32

        # Gemma 3n may be multimodal; AutoModelForCausalLM works for text-only use.
        # If your checkpoint requires AutoModelForImageTextToText, swap here.
        try:
            model = AutoModelForCausalLM.from_pretrained(source, **model_kwargs)
        except Exception:
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(source, **model_kwargs)

        model.eval()
        _model, _tokenizer, _processor = model, tokenizer, processor
        print("[model] Loaded.")
        return _model, _tokenizer, _processor


# -----------------------
# Tool / function-call helpers
# -----------------------

def _format_tools_for_prompt(tools: Optional[List[Dict[str, Any]]]) -> str:
    """Render OpenAI-style tools as instructions for the model.
    Gemma models don't have a native tool-call token format across all versions,
    so we use a structured prompt contract the model can follow reliably.
    """
    if not tools:
        return ""
    tool_desc = []
    for t in tools:
        fn = t.get("function", t)
        tool_desc.append({
            "name": fn.get("name"),
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
        })
    return (
        "\nYou have access to the following tools. "
        "When you need to call a tool, respond with ONLY a JSON object (no markdown) in this exact format:\n"
        '{"tool_calls":[{"id":"call_<id>","type":"function","function":{"name":"<name>","arguments":"<json-string-of-args>"}}]}\n'
        "If no tool is needed, respond normally with text.\n"
        f"TOOLS:\n{json.dumps(tool_desc, ensure_ascii=False)}\n"
    )


def _build_messages(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    """Normalize incoming messages into chat template format."""
    out: List[Dict[str, str]] = []
    tool_instructions = _format_tools_for_prompt(tools)
    injected = False
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        # flatten list content (OpenAI multimodal style) to text for this text-only server
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(p.get("text", ""))
                elif isinstance(p, str):
                    parts.append(p)
            content = "\n".join(parts)
        # handle tool result messages
        if role == "tool":
            name = m.get("name", "tool")
            content = f"[Tool result for {name}]: {content}"
            role = "user"
        if role == "function":
            name = m.get("name", "function")
            content = f"[Function result for {name}]: {content}"
            role = "user"

        if tool_instructions and not injected and role in ("system", "user"):
            if role == "system":
                content = content + "\n" + tool_instructions
                injected = True
            else:
                # no system message: prepend a system message
                out.append({"role": "system", "content": tool_instructions.strip()})
                injected = True
        out.append({"role": role, "content": str(content)})

    if tool_instructions and not injected:
        out.insert(0, {"role": "system", "content": tool_instructions.strip()})
    return out


def _try_parse_tool_calls(text: str) -> Optional[List[Dict[str, Any]]]:
    """Detect if model output is a tool call JSON."""
    text = text.strip()
    # strip code fences if model wrapped them
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        obj = json.loads(text)
    except Exception:
        # try to locate a JSON object in the text
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start:end+1])
            except Exception:
                return None
        else:
            return None
    if not isinstance(obj, dict) or "tool_calls" not in obj:
        return None
    calls = obj["tool_calls"]
    if not isinstance(calls, list):
        return None
    # normalize
    norm = []
    for i, c in enumerate(calls):
        fn = c.get("function", {})
        name = fn.get("name")
        if not name:
            continue
        args = fn.get("arguments", "{}")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        norm.append({
            "id": c.get("id", f"call_{uuid.uuid4().hex[:8]}_{i}"),
            "type": "function",
            "function": {"name": name, "arguments": args},
        })
    return norm or None


# -----------------------
# Generation
# -----------------------

def _generate_sync(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> Dict[str, Any]:
    model, tokenizer, _ = load_model()
    chat = _build_messages(messages, tools)

    # use chat template when available
    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )
    else:
        # fallback: simple concat
        prompt = ""
        for m in chat:
            prompt += f"<{m['role']}>\n{m['content']}\n"
        prompt += "<assistant>\n"

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    do_sample = temperature is not None and temperature > 0
    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.inference_mode():
        output = model.generate(**gen_kwargs)

    generated = output[0][inputs["input_ids"].shape[-1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True)

    tool_calls = _try_parse_tool_calls(text)
    prompt_tokens = inputs["input_ids"].shape[-1]
    completion_tokens = generated.shape[-1]

    return {
        "text": text,
        "tool_calls": tool_calls,
        "usage": {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens + completion_tokens),
        },
    }


async def generate(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> Dict[str, Any]:
    """Async wrapper with concurrency cap for multi-user support."""
    async with _generation_semaphore:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, _generate_sync, messages, tools, max_new_tokens, temperature, top_p
        )
