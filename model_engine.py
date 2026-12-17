import os
import json
import time
import uuid
import asyncio
import urllib.request
from typing import Any, AsyncIterator, Dict, List, Optional

# -----------------------
# Config
# -----------------------
MODEL_ID = os.getenv("MODEL_ID", "gemma-3n-E4B-it-Q4_K_M (GGUF)")
GGUF_PATH = os.getenv("GGUF_PATH", "/workspace/libAi/models/gemma-3n-E4B-it-Q4_K_M.gguf")
QUANT_MODE = os.getenv("QUANT_MODE", "Q4_K_M")
LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:18001")

MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "512"))
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "10"))  # reported to /health
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "10"))
BATCH_WAIT_MS = int(os.getenv("BATCH_WAIT_MS", "60"))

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
        "When you need to call a tool, respond with ONLY a JSON object (no markdown) in this exact format. "
        "Arguments must be a JSON object encoded as a string; use \"{}\" when there are no arguments.\n"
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
            name = m.get("name") or m.get("tool_call_id", "tool")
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
                obj = json.loads(text[start:end + 1])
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
        if not isinstance(c, dict) or not isinstance(c.get("function"), dict):
            continue
        fn = c.get("function", {})
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        args = fn.get("arguments", "{}")
        if isinstance(args, str):
            try:
                args = json.loads(args.strip() or "{}")
            except json.JSONDecodeError:
                continue
        if args is None:
            args = {}
        if not isinstance(args, dict):
            continue
        norm.append({
            "id": c.get("id", f"call_{uuid.uuid4().hex[:8]}_{i}"),
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    return norm or None


# -----------------------
# llama-server HTTP call (runs in a worker thread)
# -----------------------

def _call_server(job: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "messages": job["messages"],
        "max_tokens": job["max_new_tokens"],
        "temperature": job["temperature"],
        "top_p": job["top_p"],
    }
    payload.update(job["extra_params"])
    req = urllib.request.Request(
        LLAMA_SERVER_URL + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.load(resp)

    choice = data["choices"][0]
    text = choice.get("message", {}).get("content", "") or ""
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    completion_tokens = int(usage.get("completion_tokens", 0))
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    # First token arrives right after prompt evaluation; add the local queue wait.
    queue_wait_ms = (started - job["arrived_at"]) * 1000.0
    first_token_ms = round(queue_wait_ms + float(timings.get("prompt_ms", 0.0)), 2)

    return {
        "text": text,
        "tool_calls": _try_parse_tool_calls(text),
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": int(usage.get("total_tokens", prompt_tokens + completion_tokens)),
            "first_token_ms": first_token_ms,
        },
    }


async def _run_batch_async(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Send all jobs concurrently; llama-server does continuous batching in C++."""
    return await asyncio.gather(*(asyncio.to_thread(_call_server, job) for job in batch))


_batch_queue: Optional[asyncio.Queue] = None
_batch_worker_task: Optional[asyncio.Task] = None


async def _batch_worker() -> None:
    """Collect requests for a few ms, then dispatch them together."""
    loop = asyncio.get_running_loop()
    while True:
        first = await _batch_queue.get()
        key = first["key"]
        batch = [first]
        deferred: List[Dict[str, Any]] = []
        deadline = loop.time() + BATCH_WAIT_MS / 1000.0

        while len(batch) < MAX_BATCH_SIZE:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                job = await asyncio.wait_for(_batch_queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            if job["key"] == key:
                batch.append(job)
            else:
                deferred.append(job)

        try:
            results = await _run_batch_async(batch)
            for job, result in zip(batch, results):
                if not job["future"].done():
                    job["future"].set_result(result)
        except Exception as exc:
            for job in batch:
                if not job["future"].done():
                    job["future"].set_exception(exc)

        # Different sampling params are handled in a later batch.
        for job in deferred:
            _batch_queue.put_nowait(job)


async def generate(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = 0.7,
    top_p: float = 0.9,
    extra_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Async API used by app.py. Concurrent callers are batched by llama-server."""
    global _batch_queue, _batch_worker_task

    if _batch_queue is None:
        _batch_queue = asyncio.Queue()
        _batch_worker_task = asyncio.create_task(_batch_worker())

    load_model()
    arrived_at = time.perf_counter()
    do_sample = temperature is not None and temperature > 0
    job = {
        "messages": _build_messages(messages, tools),
        "max_new_tokens": int(max_new_tokens),
        "extra_params": extra_params or {},
        "key": (do_sample, temperature, top_p),
        "temperature": temperature if do_sample else 0.0,
        "top_p": top_p if do_sample else 1.0,
        "arrived_at": arrived_at,
        "future": asyncio.get_running_loop().create_future(),
    }
    await _batch_queue.put(job)
    return await job["future"]


# -----------------------
# Streaming generation (real-time token chunks)
# -----------------------

async def generate_stream(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = 0.7,
    top_p: float = 0.9,
    extra_params: Optional[Dict[str, Any]] = None,
) -> AsyncIterator[Dict[str, Any]]:
    """Stream token chunks from llama-server as they are generated.

    Yields dicts with keys: ``content`` (str), ``first_token_ms`` (set on the
    first non-empty chunk), ``done`` (True for the final marker).  Unlike
    ``generate()`` this bypasses the batching queue: llama.cpp handles multiple
    concurrent SSE streams with its own continuous batching.
    """
    import aiohttp

    await asyncio.to_thread(load_model)
    do_sample = temperature is not None and temperature > 0
    payload: Dict[str, Any] = {
        **(extra_params or {}),
        "messages": _build_messages(messages, tools),
        "max_tokens": int(max_new_tokens),
        "temperature": temperature if do_sample else 0.0,
        "top_p": top_p if do_sample else 1.0,
        "stream": True,
    }
    started = time.perf_counter()
    first_ms: Optional[float] = None
    timeout = aiohttp.ClientTimeout(total=600, sock_connect=10)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(
            LLAMA_SERVER_URL + "/v1/chat/completions", json=payload
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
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
