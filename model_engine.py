"""libAi API adapter for a private vLLM continuous-batching server."""
import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional
import httpx

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen3.5-4B")
QUANT_MODE = os.getenv("QUANT_MODE", "4bit")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "512"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "4096"))
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "20"))
MAX_PENDING_REQUESTS = int(os.getenv("MAX_PENDING_REQUESTS", "64"))
ENGINE_URL = "http://127.0.0.1:" + os.getenv("VLLM_PORT", "8001")
_active = 0
if not 1 <= MAX_CONCURRENCY <= MAX_PENDING_REQUESTS or not 1 <= MAX_NEW_TOKENS < MAX_CONTEXT_TOKENS:
    raise ValueError("Invalid inference limits")

def load_model():
    """Wait for the dedicated engine to become ready, without loading a second model."""
    deadline = time.monotonic() + float(os.getenv("MODEL_STARTUP_TIMEOUT", "900"))
    with httpx.Client(timeout=3.0, trust_env=False) as client:
        while time.monotonic() < deadline:
            try:
                r = client.get(ENGINE_URL + "/health")
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(2)
    raise RuntimeError("vLLM engine did not become ready")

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
        content = m.get("content") or ""
        if role == "assistant" and m.get("tool_calls"):
            content = json.dumps({"tool_calls": m["tool_calls"]}, ensure_ascii=False)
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



@asynccontextmanager
async def _request_slot():
    global _active
    # No lock held for generation. Bound outstanding requests, not the decode loop.
    if _active >= MAX_PENDING_REQUESTS:
        raise ValueError("Inference queue is full; retry later.")
    _active += 1
    try:
        yield
    finally:
        _active -= 1

def _payload(messages, tools, max_new_tokens, temperature, top_p, stream):
    return {
        "model": MODEL_ID,
        "messages": _build_messages(messages, tools),
        "max_tokens": min(max_new_tokens, MAX_NEW_TOKENS),
        "temperature": 0.0 if top_p <= 0 else temperature,
        "top_p": top_p if top_p > 0 else 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": stream,
    }

def _check_response(response, body=None):
    if response.status_code == 400:
        raise ValueError("Request rejected by inference engine; check context and generation settings.")
    if response.status_code != 200:
        raise RuntimeError(f"Inference engine HTTP {response.status_code}")

def _client():
    return httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=5.0), trust_env=False)

async def generate(messages, tools=None, max_new_tokens=MAX_NEW_TOKENS, temperature=0.7, top_p=0.9):
    async with _request_slot(), _client() as client:
        response = await client.post(ENGINE_URL + "/v1/chat/completions",
            json=_payload(messages, tools, max_new_tokens, temperature, top_p, False))
        _check_response(response)
        data = response.json()
        content = data["choices"][0]["message"].get("content") or ""
        usage = data["usage"]
        return {"text": content, "tool_calls": _try_parse_tool_calls(content),
                "usage": {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")}}

async def generate_stream(messages, tools=None, max_new_tokens=MAX_NEW_TOKENS, temperature=0.7, top_p=0.9):
    async with _request_slot(), _client() as client:
        async with client.stream("POST", ENGINE_URL + "/v1/chat/completions",
                json=_payload(messages, tools, max_new_tokens, temperature, top_p, True)) as response:
            _check_response(response)
            completed = False
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    completed = True
                    break
                event = json.loads(raw)
                if "error" in event:
                    raise RuntimeError("Inference stream failed")
                for choice in event.get("choices", []):
                    content = choice.get("delta", {}).get("content")
                    if content:
                        yield content
            if not completed:
                raise RuntimeError("Inference stream terminated prematurely")

