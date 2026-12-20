import os
import json
import uuid
import time
import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from model_engine import generate, generate_stream, load_model, ModelContextError, MODEL_ID, QUANT_MODE, MAX_CONCURRENCY

logger = logging.getLogger("uvicorn.error")

app = FastAPI(
    title=f"{MODEL_ID} Inference API",
    description=f"Multi-user text chat API for {MODEL_ID} (GGUF via llama.cpp).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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


class SamplingOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: Optional[float] = Field(default=0.7, ge=0, le=2)
    top_p: Optional[float] = Field(default=0.9, ge=0, le=1)
    top_k: Optional[int] = Field(default=None, ge=0)
    min_p: Optional[float] = Field(default=None, ge=0, le=1)
    typical_p: Optional[float] = Field(default=None, ge=0, le=1)
    seed: Optional[int] = Field(default=None, ge=-1, le=4294967295)
    stop: Optional[Union[str, List[str]]] = None
    repeat_penalty: Optional[float] = Field(default=None, gt=0)
    repeat_last_n: Optional[int] = Field(default=None, ge=-1)
    presence_penalty: Optional[float] = Field(default=None, ge=-2, le=2)
    frequency_penalty: Optional[float] = Field(default=None, ge=-2, le=2)
    dynatemp_range: Optional[float] = Field(default=None, ge=0)
    dynatemp_exponent: Optional[float] = Field(default=None, gt=0)
    xtc_probability: Optional[float] = Field(default=None, ge=0, le=1)
    xtc_threshold: Optional[float] = Field(default=None, ge=0, le=1)
    dry_multiplier: Optional[float] = Field(default=None, ge=0)
    dry_base: Optional[float] = Field(default=None, ge=1)
    dry_allowed_length: Optional[int] = Field(default=None, ge=0)
    dry_penalty_last_n: Optional[int] = Field(default=None, ge=-1)
    dry_sequence_breakers: Optional[List[str]] = None
    mirostat: Optional[Literal[0, 1, 2]] = None
    mirostat_tau: Optional[float] = Field(default=None, gt=0)
    mirostat_eta: Optional[float] = Field(default=None, gt=0)
    samplers: Optional[List[str]] = None
    logit_bias: Optional[Dict[str, float]] = None

    def generation_options(self):
        extra = self.model_dump(include=set(SamplingOptions.model_fields), exclude_none=True)
        return {
            "temperature": extra.pop("temperature", 0.7),
            "top_p": extra.pop("top_p", 0.9),
            "extra_params": extra,
        }


class ToolSelection(BaseModel):
    type: Literal["function"] = "function"
    function: FunctionDef


class ConversationOptions(SamplingOptions):
    messages: List[ChatMessage] = Field(default_factory=list)
    tools: Optional[List[ToolDef]] = None
    tool_choice: Optional[Union[Literal["auto", "none", "required"], ToolSelection]] = None
    system: Optional[str] = None
    prompt: Optional[str] = None

    @model_validator(mode="after")
    def validate_tool_choice(self):
        if self.tool_choice == "required" and not self.tools:
            raise ValueError("tool_choice=required needs at least one tool")
        if isinstance(self.tool_choice, ToolSelection):
            if not any(t.function.name == self.tool_choice.function.name for t in self.tools or []):
                raise ValueError("tool_choice names a function missing from tools")
        return self

    def selected_tools(self):
        if self.tool_choice == "none":
            return None
        return [
            t.model_dump() for t in self.tools or []
            if not isinstance(self.tool_choice, ToolSelection)
            or t.function.name == self.tool_choice.function.name
        ] or None


class ChatCompletionRequest(ConversationOptions):
    model: Optional[str] = None
    max_tokens: Optional[int] = Field(default=512, ge=1, le=4096)
    stream: Optional[bool] = False
    user: Optional[str] = None

    @model_validator(mode="after")
    def require_input(self):
        if not self.messages and not self.prompt:
            raise ValueError("Supply messages or prompt")
        return self


class ChatCompletionChoice(BaseModel):
    index: int
    message: Dict[str, Any]
    finish_reason: str


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    first_token_ms: Optional[float] = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Usage


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = Field(default=512, ge=1, le=4096)
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=0.9, ge=0.0, le=1.0)


@app.on_event("startup")
async def _startup():
    try:
        load_model()
    except Exception as e:
        print(f"[startup] Model load failed (will retry on first request): {e}")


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
        "status": "ok",
        "model": MODEL_ID,
        "quantization": QUANT_MODE,
        "max_concurrency": MAX_CONCURRENCY,
        "gpu_available": gpu,
        "gpu_name": gpu_name,
    }


def conversation_messages(options: ConversationOptions, prompt: Optional[str], default_system=None):
    messages = [message.model_dump(exclude_none=True) for message in options.messages]
    system = options.system
    if system is None and not any(message["role"] == "system" for message in messages):
        system = default_system
    if system:
        messages.insert(0, {"role": "system", "content": system})
    if prompt is not None:
        messages.append({"role": "user", "content": prompt})
    return messages


async def generate_reply(options: ConversationOptions, messages):
    tools = options.selected_tools()
    required = options.tool_choice == "required" or isinstance(options.tool_choice, ToolSelection)
    max_tokens = options.max_tokens or 512
    choice = options.tool_choice or "auto"
    if isinstance(choice, ToolSelection):
        choice = {"type": "function", "function": {"name": choice.function.name}}
    generation = options.generation_options()
    allowed = {tool["function"]["name"] for tool in tools or []}
    result = await generate(
        messages=messages, tools=tools, tool_choice=choice,
        max_new_tokens=max_tokens, **generation,
    )
    result["tool_calls"] = [call for call in result["tool_calls"] if call["function"]["name"] in allowed]
    incomplete = result["incomplete_tool_call"] or result["finish_reason"] == "tool_calls"
    if result["tool_calls"] or not tools or not (required or incomplete):
        return result
    if result["finish_reason"] == "length":
        raise HTTPException(422, "Tool call reached max_tokens before its arguments were complete. Increase max_tokens.")
    raise HTTPException(502, "The model did not finish the tool call. Try a shorter or more specific request.")


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    if req.stream:
        return StreamingResponse(
            _chat_sse_stream(req),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    messages = conversation_messages(req, req.prompt)
    try:
        result = await generate_reply(req, messages)
    except HTTPException:
        raise
    except ModelContextError as exc:
        raise HTTPException(status_code=422, detail="Conversation or tool definitions exceed the model context.") from exc
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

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
        model=MODEL_ID,
        choices=[ChatCompletionChoice(index=0, message=message, finish_reason=finish_reason)],
        usage=Usage(**result["usage"]),
    )


async def _chat_sse_stream(req: ChatCompletionRequest):
    cid = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    messages = conversation_messages(req, req.prompt)

    def frame(delta: Dict[str, Any], finish: Optional[str] = None, usage=None) -> str:
        obj: Dict[str, Any] = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": MODEL_ID,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if usage is not None:
            obj["usage"] = usage
        return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"

    try:
        yield frame({"role": "assistant", "content": ""})
        if req.selected_tools():
            result = await generate_reply(req, messages)
            if result["tool_calls"]:
                calls = [{"index": i, **call} for i, call in enumerate(result["tool_calls"])]
                yield frame({"tool_calls": calls})
                yield frame({}, "tool_calls", result["usage"])
            else:
                yield frame({"content": result["text"]})
                yield frame({}, "stop", result["usage"])
        else:
            async for chunk in generate_stream(
                messages=messages,
                max_new_tokens=req.max_tokens or 512,
                **req.generation_options(),
            ):
                if chunk.get("done"):
                    yield frame({}, chunk["finish_reason"], {"first_token_ms": chunk["first_token_ms"]})
                else:
                    yield frame({"content": chunk["content"]})
    except Exception as exc:
        message = exc.detail if isinstance(exc, HTTPException) else "Chat generation failed"
        yield "data: " + json.dumps({"error": {"message": message}}) + "\n\n"
    yield "data: [DONE]\n\n"


@app.post("/v1/completions")
async def completions(req: GenerateRequest):
    messages = [{"role": "user", "content": req.prompt}]
    try:
        result = await generate(
            messages=messages,
            tools=None,
            max_new_tokens=req.max_tokens or 512,
            temperature=req.temperature if req.temperature is not None else 0.7,
            top_p=req.top_p if req.top_p is not None else 0.9,
        )
    except ModelContextError as exc:
        raise HTTPException(status_code=422, detail="Prompt exceeds the model context.") from exc
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")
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


@app.get("/demo", include_in_schema=False)
async def demo():
    return FileResponse(Path(__file__).with_name("web") / "index.html")


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "18000"))
    uvicorn.run(app, host=host, port=port)
