import os
import asyncio
import logging
from contextlib import asynccontextmanager
import uuid
import time
from typing import Any, Dict, List, Optional, Union, Literal

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model_engine import generate, load_model, MODEL_ID, QUANT_MODE, MAX_CONCURRENCY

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
    title="Gemma 4B Inference API",
    description="Multi-user API for Gemma E4B (4-bit quantized) with function/tool calling support.",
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        workers=1,  # IMPORTANT: keep 1 worker so model is loaded once and semaphore works
    )
