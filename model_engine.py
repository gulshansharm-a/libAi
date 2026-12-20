import os
import json
import time
import uuid
import asyncio
import urllib.error
import urllib.request
from typing import Any, AsyncIterator, Dict, List, Optional

# -----------------------
# Config
# -----------------------
MODEL_ID = os.getenv("MODEL_ID", "Qwen3.5-4B-Q4_K_M")
QUANT_MODE = os.getenv("QUANT_MODE", "Q4_K_M")
LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:18001")


class ModelContextError(RuntimeError):
    """The prompt did not fit a llama-server slot."""

# 0/empty means no fixed cap: the model stops on its own (prompt decides length).
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "0") or 0) or None
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "10"))  # reported to /health

_model_ready = False


def load_model():
    """llama-server loads the GGUF into VRAM at boot; just verify it is reachable."""
    global _model_ready
    if _model_ready:
        return True
    req = urllib.request.Request(LLAMA_SERVER_URL + "/health")
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.load(resp)
    if data.get("status") != "ok":
        raise RuntimeError(f"llama-server unhealthy: {data}")
    _model_ready = True
    return True


# -----------------------
# Prompt/tool helpers (same contract as before)
# -----------------------

def _build_messages(messages: List[Dict[str, Any]], *, native_tools: bool = False) -> List[Dict[str, Any]]:
    """Normalize incoming messages into chat template format."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if native_tools and (
            (role == "assistant" and m.get("tool_calls"))
            or (role == "tool" and m.get("tool_call_id"))
        ):
            out.append(m)
            continue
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
            name = m.get("name") or m.get("tool_call_id", "tool")
            content = f"[Tool result for {name}]: {content}"
            role = "user"
        if role == "function":
            name = m.get("name", "function")
            content = f"[Function result for {name}]: {content}"
            role = "user"

        out.append({"role": role, "content": str(content)})
    return out


def _normalize_tool_calls(calls: Any) -> List[Dict[str, Any]]:
    """Validate native calls before returning them for client execution."""
    if not isinstance(calls, list):
        return []
    norm = []
    for i, c in enumerate(calls):
        if not isinstance(c, dict) or not isinstance(c.get("function"), dict):
            return []
        fn = c.get("function", {})
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            return []
        args = fn.get("arguments", "{}")
        if isinstance(args, str):
            try:
                args = json.loads(args.strip() or "{}")
            except json.JSONDecodeError:
                return []
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return []
        norm.append({
            "id": c.get("id") or f"call_{uuid.uuid4().hex[:8]}_{i}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    return norm


# -----------------------
# llama-server HTTP call (runs in a worker thread)
# -----------------------

def _call_server(job: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "messages": job["messages"],
        "temperature": job["temperature"],
        "top_p": job["top_p"],
    }
    if job["max_new_tokens"] is not None:
        payload["max_tokens"] = job["max_new_tokens"]
    payload.update(job["extra_params"])
    if job["tools"]:
        payload.update(tools=job["tools"], tool_choice=job["tool_choice"])
    req = urllib.request.Request(
        LLAMA_SERVER_URL + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as exc:
        if exc.code == 400:
            try:
                error = json.load(exc).get("error", {})
            except (ValueError, AttributeError):
                error = {}
            if error.get("type") == "exceed_context_size_error":
                raise ModelContextError("The prompt exceeds Qwen's context window.") from exc
        raise

    choice = data["choices"][0]
    message = choice.get("message", {})
    finish_reason = choice.get("finish_reason")
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    completion_tokens = int(usage.get("completion_tokens", 0))
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    # First token arrives right after prompt evaluation; add the local queue wait.
    queue_wait_ms = (started - job["arrived_at"]) * 1000.0
    first_token_ms = round(queue_wait_ms + float(timings.get("prompt_ms", 0.0)), 2)

    return {
        "text": message.get("content") or "",
        "tool_calls": _normalize_tool_calls(message.get("tool_calls")) if finish_reason == "tool_calls" else [],
        "finish_reason": finish_reason,
        "incomplete_tool_call": finish_reason == "length" and bool(message.get("tool_calls")),
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": int(usage.get("total_tokens", prompt_tokens + completion_tokens)),
            "first_token_ms": first_token_ms,
        },
    }


async def generate(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_new_tokens: Optional[int] = MAX_NEW_TOKENS,
    temperature: float = 0.7,
    top_p: float = 0.9,
    extra_params: Optional[Dict[str, Any]] = None,
    tool_choice: Any = "auto",
) -> Dict[str, Any]:
    """Submit immediately; llama-server continuously batches across its slots."""
    await asyncio.to_thread(load_model)
    arrived_at = time.perf_counter()
    do_sample = temperature is not None and temperature > 0
    job = {
        "messages": _build_messages(messages, native_tools=bool(tools)),
        "tools": tools,
        "tool_choice": tool_choice,
        "max_new_tokens": max_new_tokens,
        "extra_params": extra_params or {},
        "temperature": temperature if do_sample else 0.0,
        "top_p": top_p if do_sample else 1.0,
        "arrived_at": arrived_at,
    }
    return await asyncio.to_thread(_call_server, job)


# -----------------------
# Streaming generation (real-time token chunks)
# -----------------------

async def generate_stream(
    messages: List[Dict[str, Any]],
    max_new_tokens: Optional[int] = MAX_NEW_TOKENS,
    temperature: float = 0.7,
    top_p: float = 0.9,
    extra_params: Optional[Dict[str, Any]] = None,
) -> AsyncIterator[Dict[str, Any]]:
    """Stream token chunks from llama-server as they are generated.

    Yields dicts with keys: ``content`` (str), ``first_token_ms`` (set on the
    first non-empty chunk), ``done`` (True for the final marker). llama.cpp
    handles concurrent SSE streams in its own continuous batch.
    """
    import aiohttp

    await asyncio.to_thread(load_model)
    do_sample = temperature is not None and temperature > 0
    payload: Dict[str, Any] = {
        **(extra_params or {}),
        "messages": _build_messages(messages),
        "temperature": temperature if do_sample else 0.0,
        "top_p": top_p if do_sample else 1.0,
        "stream": True,
    }
    if max_new_tokens is not None:
        payload["max_tokens"] = int(max_new_tokens)
    started = time.perf_counter()
    first_ms: Optional[float] = None
    timeout = aiohttp.ClientTimeout(total=600, sock_connect=10)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(
            LLAMA_SERVER_URL + "/v1/chat/completions", json=payload
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                if resp.status == 400:
                    try:
                        error = json.loads(body).get("error", {})
                    except (ValueError, AttributeError):
                        error = {}
                    if error.get("type") == "exceed_context_size_error":
                        raise ModelContextError("The prompt exceeds Qwen's context window.")
                raise RuntimeError(f"llama-server stream error {resp.status}: {body[:500]}")
            finish_reason = None
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    yield {"done": True, "first_token_ms": first_ms, "finish_reason": finish_reason or "stop"}
                    return
                obj = json.loads(data)
                if "error" in obj:
                    raise RuntimeError("Upstream generation failed")
                choices = obj.get("choices") or []
                if not choices:
                    continue
                finish_reason = choices[0].get("finish_reason") or finish_reason
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or ""
                if content:
                    if first_ms is None:
                        first_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    yield {"content": content, "first_token_ms": first_ms}
    raise RuntimeError("Upstream stream ended without a completion marker")
