import os
import asyncio
import json
import logging
from contextlib import asynccontextmanager, aclosing
import uuid
import time
from typing import Any, Dict, List, Optional, Union, Literal

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model_engine import generate, generate_stream, load_model, MODEL_ID, QUANT_MODE, MAX_CONCURRENCY, MAX_NEW_TOKENS, MAX_CONTEXT_TOKENS

_readiness = "loading"
logger = logging.getLogger(__name__)


async def _initialize():
    global _readiness
    try:
        await asyncio.to_thread(load_model)
    except Exception:
        _readiness = "failed"
        logger.exception("Model initialization failed")
    else:
        _readiness = "ready"


@asynccontextmanager
async def lifespan(app):
    global _readiness
    _readiness = "loading"
    task = asyncio.create_task(_initialize())
    try:
        yield
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def _require_ready():
    if _readiness != "ready":
        raise HTTPException(status_code=503, detail="Model is not ready")


app = FastAPI(
    title="libAi Inference API",
    description="Multi-user Qwen3.5 inference API.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------
# Schemas (OpenAI-compatible style)
# -----------------------

class FunctionDef(BaseModel):
    name: str
    description: Optional[str] = ""
    parameters: Dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class ToolDef(BaseModel):
    type: Literal["function"] = "function"
    function: FunctionDef


class FunctionCall(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: FunctionCall


class ChatMessage(BaseModel):
    role: str
    content: Optional[Union[str, List[Any]]] = None
    name: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    tools: Optional[List[ToolDef]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None  # "auto" | "none" | specific
    max_tokens: Optional[int] = Field(default=512, ge=1, le=4096)
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=0.9, ge=0.0, le=1.0)
    stream: Optional[bool] = False
    user: Optional[str] = None  # for tracking multi-user callers


class ChatCompletionChoice(BaseModel):
    index: int
    message: Dict[str, Any]
    finish_reason: str


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Usage


# Simple prompt endpoint
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = Field(default=512, ge=1, le=4096)
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=0.9, ge=0.0, le=1.0)


# -----------------------
# Routes
# -----------------------

@app.get("/ping")
async def ping():
    if _readiness == "loading":
        return Response(status_code=204)
    if _readiness == "failed":
        return Response(status_code=503)
    return {"status": "healthy"}


@app.get("/health")
async def health():
    gpu = False
    gpu_name = None
    try:
        import torch
        gpu = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if gpu else None
    except Exception:
        pass
    return {
        "status": "ok" if _readiness == "ready" else _readiness,
        "ready": _readiness == "ready",
        "model": MODEL_ID,
        "quantization": QUANT_MODE,
        "max_concurrency": MAX_CONCURRENCY,
        "gpu_available": gpu,
        "gpu_name": gpu_name,
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    if req.stream:
        raise HTTPException(status_code=400, detail="stream=true not implemented in this minimal server. Set stream=false.")

    _require_ready()
    messages = [m.model_dump(exclude_none=True) for m in req.messages]
    tools = [t.model_dump(exclude_none=True) for t in req.tools] if req.tools else None

    # honor tool_choice="none"
    if req.tool_choice == "none":
        tools = None

    try:
        result = await generate(
            messages=messages,
            tools=tools,
            max_new_tokens=req.max_tokens or 512,
            temperature=req.temperature if req.temperature is not None else 0.7,
            top_p=req.top_p if req.top_p is not None else 0.9,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail="Generation failed")

    tool_calls = result.get("tool_calls")
    if tool_calls:
        message = {"role": "assistant", "content": None, "tool_calls": tool_calls}
        finish_reason = "tool_calls"
    else:
        message = {"role": "assistant", "content": result["text"]}
        finish_reason = "stop"

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
        model=req.model or MODEL_ID,
        choices=[ChatCompletionChoice(index=0, message=message, finish_reason=finish_reason)],
        usage=Usage(**result["usage"]),
    )


@app.post("/v1/completions")
async def completions(req: GenerateRequest):
    _require_ready()
    messages = [{"role": "user", "content": req.prompt}]
    try:
        result = await generate(
            messages=messages,
            tools=None,
            max_new_tokens=req.max_tokens or 512,
            temperature=req.temperature if req.temperature is not None else 0.7,
            top_p=req.top_p if req.top_p is not None else 0.9,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail="Generation failed")
    return {
        "id": f"cmpl-{uuid.uuid4().hex}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{"index": 0, "text": result["text"], "finish_reason": "stop"}],
        "usage": result["usage"],
    }


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}],
    }


# -----------------------
# WebSocket: live streaming chat (multi-user)
# -----------------------

# Per-connection settings; no application-specific system prompt is imposed.
def _ws_settings(current: dict, patch: dict) -> dict:
    cfg = dict(current)
    for key in ("system_prompt", "max_tokens", "temperature", "top_p", "tools", "tool_choice"):
        if key in patch:
            cfg[key] = patch[key]
    if "prompt" in patch and "system_prompt" not in patch:
        cfg["system_prompt"] = patch["prompt"]
    if cfg["system_prompt"] is not None and not isinstance(cfg["system_prompt"], str):
        raise ValueError("system_prompt must be a string or null")
    if not isinstance(cfg["max_tokens"], int) or isinstance(cfg["max_tokens"], bool) or not 1 <= cfg["max_tokens"] <= MAX_NEW_TOKENS:
        raise ValueError(f"max_tokens must be an integer between 1 and {MAX_NEW_TOKENS}")
    for key, minimum, maximum in (("temperature", 0.0, 2.0), ("top_p", 0.0, 1.0)):
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not minimum <= value <= maximum:
            raise ValueError(f"{key} must be between {minimum} and {maximum}")
    if cfg["tools"] is not None and (not isinstance(cfg["tools"], list) or not all(isinstance(tool, dict) for tool in cfg["tools"])):
        raise ValueError("tools must be a list of objects or null")
    if cfg["tool_choice"] is not None and not isinstance(cfg["tool_choice"], (str, dict)):
        raise ValueError("tool_choice must be a string, object or null")
    return cfg


@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket):
    """
    Live WebSocket chat.
    Optional connection setup: {"type":"init","system_prompt":"...","max_tokens":128}
    Update settings with {"type":"configure", ...}. Server acknowledges effective settings.
    Chat: {"type":"chat","messages":[...]} or {"type":"chat","message":"..."}.
    Legacy per-request messages and generation settings remain supported.
    Server emits JSON events:
      {"type":"start","id":"...","model":"..."}
      {"type":"delta","content":"..."}          (live tokens while generating)
      {"type":"tool_calls","tool_calls":[...]}   (when model requests tool/function call)
      {"type":"done","finish_reason":"stop|tool_calls","usage":{...}}
      {"type":"error","detail":"..."}
    Supports multiple concurrent users (each connection independent; vLLM continuously batches requests).
    """
    await websocket.accept()
    config = {
        "system_prompt": None, "max_tokens": MAX_NEW_TOKENS,
        "temperature": 0.7, "top_p": 0.9, "tools": None, "tool_choice": None,
    }
    try:
        while True:
            raw = await websocket.receive_text()
            turn_started = time.perf_counter()
            try:
                req = json.loads(raw)
            except Exception:
                await websocket.send_json({"type": "error", "detail": "Invalid JSON"})
                continue

            if not isinstance(req, dict):
                await websocket.send_json({"type": "error", "detail": "Expected a JSON object"})
                continue
            if req.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
                continue

            if req.get("type") in ("init", "configure"):
                try:
                    config = _ws_settings(config, req)
                except ValueError as exc:
                    await websocket.send_json({"type": "error", "detail": str(exc)})
                    continue
                await websocket.send_json({"type": "initialized" if req.get("type") == "init" else "configured",
                                           "model": MODEL_ID, "settings": config,
                                           "limits": {"max_tokens": MAX_NEW_TOKENS, "max_context_tokens": MAX_CONTEXT_TOKENS}})
                continue

            messages = req.get("messages")
            if messages is None and isinstance(req.get("message"), str):
                messages = [{"role": "user", "content": req["message"]}]
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                await websocket.send_json({"type": "error", "detail": "messages must be a non-empty list"})
                continue

            # Per-turn overrides are optional and do not mutate the connection settings.
            try:
                overrides = dict(req)
                if isinstance(overrides.get("max_tokens"), int) and not isinstance(overrides["max_tokens"], bool):
                    overrides["max_tokens"] = min(overrides["max_tokens"], MAX_NEW_TOKENS)
                effective = _ws_settings(config, overrides)
            except ValueError as exc:
                await websocket.send_json({"type": "error", "detail": str(exc)})
                continue
            if effective["system_prompt"] and not any(m.get("role") == "system" for m in messages):
                messages = [{"role": "system", "content": effective["system_prompt"]}, *messages]
            tools = effective["tools"] if effective["tool_choice"] != "none" else None
            max_tokens = effective["max_tokens"]
            temperature = effective["temperature"]
            top_p = effective["top_p"]
            req_id = f"chatcmpl-{uuid.uuid4().hex}"

            if _readiness != "ready":
                await websocket.send_json({"type": "error", "detail": "Model is not ready"})
                continue

            await websocket.send_json({"type": "start", "id": req_id, "model": req.get("model") or MODEL_ID})

            try:
                if tools:
                    # Tool-call mode: generate full response then parse tool calls reliably.
                    result = await generate(
                        messages=messages,
                        tools=tools,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                    )
                    tool_calls = result.get("tool_calls")
                    if tool_calls:
                        await websocket.send_json({"type": "tool_calls", "tool_calls": tool_calls})
                        await websocket.send_json({"type": "done", "finish_reason": "tool_calls", "usage": result["usage"]})
                    else:
                        text = result.get("text", "")
                        if text:
                            await websocket.send_json({"type": "delta", "content": text})
                        await websocket.send_json({"type": "done", "finish_reason": "stop", "usage": result["usage"]})
                else:
                    # Live streaming mode: emit tokens as they are generated.
                    chunks: List[str] = []
                    first_delta_ms = None
                    async with aclosing(generate_stream(
                        messages=messages,
                        tools=None,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                    )) as stream:
                        async for chunk in stream:
                            chunks.append(chunk)
                            event = {"type": "delta", "content": chunk}
                            if first_delta_ms is None:
                                first_delta_ms = round((time.perf_counter() - turn_started) * 1000, 2)
                                event["first_delta_ms"] = first_delta_ms
                            await websocket.send_json(event)
                    full_text = "".join(chunks)
                    # Best-effort usage estimate (streaming path doesn't return token counts)
                    usage = {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}
                    await websocket.send_json({"type": "done", "finish_reason": "stop", "usage": usage, "text": full_text,
                                               "first_delta_ms": first_delta_ms,
                                               "total_ms": round((time.perf_counter() - turn_started) * 1000, 2)})
            except ValueError as e:
                await websocket.send_json({"type": "error", "detail": str(e)})
            except Exception:
                logger.exception("WebSocket generation failed")
                await websocket.send_json({"type": "error", "detail": "Generation failed"})
    except WebSocketDisconnect:
        return
    except Exception:
        logger.exception("WebSocket error")
        try:
            await websocket.close()
        except Exception:
            pass


_ws_benchmark_lock = asyncio.Lock()


@app.post("/v1/diagnostics/ws")
async def ws_benchmark():
    """Bounded real WebSocket loopback benchmark on this worker (not public ingress)."""
    _require_ready()
    if _ws_benchmark_lock.locked():
        raise HTTPException(status_code=429, detail="Benchmark already running")
    import websockets
    url = f"ws://127.0.0.1:{int(os.getenv('PORT', '8000'))}/ws/chat"
    samples = []
    async with _ws_benchmark_lock:
        try:
            async with asyncio.timeout(90):
                started = time.perf_counter()
                async with websockets.connect(url, open_timeout=5, close_timeout=2) as socket:
                    connect_ms = round((time.perf_counter() - started) * 1000, 2)
                    await socket.send(json.dumps({"type": "ping"}))
                    if json.loads(await socket.recv()).get("type") != "pong":
                        raise RuntimeError("Heartbeat failed")
                    for _ in range(2):
                        t = time.perf_counter()
                        await socket.send(json.dumps({"messages": [{"role": "user", "content": "Explain photosynthesis in one sentence."}], "max_tokens": 32, "temperature": 0}))
                        first = None
                        chunks = []
                        while True:
                            event = json.loads(await socket.recv())
                            if event.get("type") == "error":
                                raise RuntimeError("Benchmark generation failed")
                            if event.get("type") == "delta" and event.get("content"):
                                if first is None:
                                    first = round((time.perf_counter() - t) * 1000, 2)
                                chunks.append(event["content"])
                            elif event.get("type") == "done":
                                break
                        if first is None:
                            raise RuntimeError("No visible delta")
                        samples.append({"first_delta_ms": first, "total_ms": round((time.perf_counter() - t) * 1000, 2), "chunks": len(chunks), "text": "".join(chunks)})
        except TimeoutError:
            raise HTTPException(status_code=504, detail="WebSocket benchmark timed out")
        except Exception:
            logger.exception("WebSocket benchmark failed")
            raise HTTPException(status_code=502, detail="WebSocket benchmark failed")
    return {"scope": "worker_loopback_ws", "connect_ms": connect_ms, "heartbeat": "pong", "samples": samples}


@app.post("/v1/diagnostics/ws-load")
async def ws_load_benchmark():
    """Fixed 10-user worker-side WebSocket load test; one bounded run at a time."""
    _require_ready()
    if _ws_benchmark_lock.locked():
        raise HTTPException(status_code=429, detail="Benchmark already running")
    import websockets
    from contextlib import AsyncExitStack
    url = f"ws://127.0.0.1:{int(os.getenv('PORT', '8000'))}/ws/chat"
    payload = json.dumps({"type": "chat", "messages": [{"role": "user", "content": "Explain photosynthesis in one sentence."}]})
    async with _ws_benchmark_lock:
        try:
            async with asyncio.timeout(90):
                async with AsyncExitStack() as stack:
                    sockets = [await stack.enter_async_context(websockets.connect(url, open_timeout=5, close_timeout=2)) for _ in range(10)]
                    for socket in sockets:
                        await socket.send(json.dumps({"type": "init", "max_tokens": min(32, MAX_NEW_TOKENS), "temperature": 0}))
                        if json.loads(await socket.recv()).get("type") != "initialized":
                            raise RuntimeError("Session initialization failed")
                    started = time.perf_counter()
                    async def sample(user_id, socket):
                        sent = time.perf_counter()
                        await socket.send(payload)
                        first = None
                        chunks = 0
                        while True:
                            event = json.loads(await socket.recv())
                            if event.get("type") == "error":
                                return {"user": user_id, "error": event.get("detail", "Generation failed")}
                            if event.get("type") == "delta" and event.get("content"):
                                if first is None:
                                    first = round((time.perf_counter() - sent) * 1000, 2)
                                chunks += 1
                            elif event.get("type") == "done":
                                return {"user": user_id, "first_delta_ms": first, "total_ms": round((time.perf_counter() - sent) * 1000, 2), "chunks": chunks, "dispatch_offset_ms": round((sent - started) * 1000, 2)}
                    async with asyncio.TaskGroup() as group:
                        tasks = [group.create_task(sample(i + 1, socket)) for i, socket in enumerate(sockets)]
                    samples = [task.result() for task in tasks]
                    return {"scope": "worker_loopback_ws", "concurrent_users": 10, "max_tokens_per_user": min(32, MAX_NEW_TOKENS), "duration_ms": round((time.perf_counter() - started) * 1000, 2), "samples": samples}
        except TimeoutError:
            raise HTTPException(status_code=504, detail="WebSocket load benchmark timed out")
        except Exception:
            logger.exception("WebSocket load benchmark failed")
            raise HTTPException(status_code=502, detail="WebSocket load benchmark failed")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        workers=1,  # IMPORTANT: keep 1 worker so model is loaded once and semaphore works
    )

