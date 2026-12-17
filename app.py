import os
import json
import uuid
import time
import asyncio
from contextlib import aclosing, suppress
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Literal
from urllib.parse import quote, unquote

from fastapi import FastAPI, HTTPException, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator
from dotenv import load_dotenv
from starlette.background import BackgroundTask

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from model_engine import generate, generate_stream, load_model, MODEL_ID, QUANT_MODE, MAX_CONCURRENCY

app = FastAPI(
    title="Qwen3.5-9B Inference API",
    description="Multi-user text and speech API for Qwen3.5-9B (Q4_K_M GGUF via llama.cpp).",
    version="1.0.0",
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
    user: Optional[str] = None  # for tracking multi-user callers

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


# Simple prompt endpoint
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = Field(default=512, ge=1, le=4096)
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=0.9, ge=0.0, le=1.0)


class SpeechOptions(ConversationOptions):
    """Base64-encoded audio in, streamed audio out."""
    lang: str = "hi"
    voice: str = "Ahana"
    max_tokens: int = Field(default=96, ge=1, le=512)
    response_format: Literal["pcm16", "pcm", "wav"] = "pcm16"


class SpeechJsonRequest(SpeechOptions):
    audio_b64: str


class LiveSpeechStart(BaseModel):
    type: Literal["start"]
    options: SpeechOptions = Field(default_factory=SpeechOptions)

    @model_validator(mode="before")
    @classmethod
    def collect_options(cls, value):
        if isinstance(value, dict) and isinstance(value.get("options", {}), dict):
            fields = {key: item for key, item in value.items() if key not in ("type", "options")}
            return {"type": value.get("type"), "options": {**fields, **value.get("options", {})}}
        return value


class LiveToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Optional[Literal["tool_result"]] = None
    role: Literal["tool"] = "tool"
    tool_call_id: str
    name: Optional[str] = None
    content: JsonValue
    tool_choice: Optional[Literal["auto", "none"]] = None

    @model_validator(mode="after")
    def require_result_marker(self):
        if self.type is None and "role" not in self.model_fields_set:
            raise ValueError("Send type=tool_result or role=tool")
        return self


# -----------------------
# Routes
# -----------------------

@app.on_event("startup")
async def _startup():
    # Load model at startup so first request is not slow/confusing.
    # Comment this out if you want lazy loading.
    try:
        load_model()
    except Exception as e:
        # Don't crash server on startup; /health will show error.
        print(f"[startup] Model load failed (will retry on first request): {e}")

    # Warm the speech stack in the background so the first caller is not slow.
    async def _warm_voice():
        try:
            from voice_engine import warmup_stt
            ms = await asyncio.to_thread(warmup_stt)
            print(f"[startup] IndicConformer warm in {ms} ms", flush=True)
        except Exception as e:
            print(f"[startup] STT warmup failed: {e}", flush=True)

    asyncio.create_task(_warm_voice())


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


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    if req.stream:
        # Real-time SSE stream: tokens reach the browser as they are generated.
        return StreamingResponse(
            _chat_sse_stream(req),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    messages = conversation_messages(req, req.prompt)
    try:
        result = await generate_reply(req, messages)
    except HTTPException:
        raise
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


async def generate_reply(options, messages):
    tools = options.selected_tools()
    required = options.tool_choice == "required" or isinstance(options.tool_choice, ToolSelection)
    if required:
        messages = list(messages)
        instruction = "For this turn you must respond by calling one of the supplied functions."
        if messages and messages[0]["role"] == "system":
            messages[0] = {**messages[0], "content": f'{messages[0].get("content", "")}\n{instruction}'}
        else:
            messages.insert(0, {"role": "system", "content": instruction})
    result = await generate(
        messages=messages,
        tools=tools,
        max_new_tokens=options.max_tokens or 512,
        **options.generation_options(),
    )
    allowed = {tool["function"]["name"] for tool in tools or []}
    result["tool_calls"] = [
        call for call in result.get("tool_calls") or []
        if call["function"]["name"] in allowed
    ]
    if required and not result["tool_calls"]:
        raise HTTPException(status_code=502, detail="Model did not produce a valid required tool call")
    return result


async def _chat_sse_stream(req: ChatCompletionRequest):
    """OpenAI-style SSE generator for `stream=true` chat requests."""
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
            # A complete JSON object is needed to distinguish function calls from text.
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


async def _speech_to_speech_response(
    data: bytes,
    options: SpeechOptions,
):
    """Full audio in -> STT -> LLM -> streaming TTS out."""
    from voice_engine import transcribe_sync

    if not data:
        raise HTTPException(status_code=400, detail="Empty audio payload")

    t0 = time.perf_counter()
    try:
        transcript = await asyncio.to_thread(transcribe_sync, data, options.lang, "ctc")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"STT failed: {exc}")
    stt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return await _speech_from_transcript(transcript, stt_ms, options)


def _speech_messages(transcript: str, options: SpeechOptions):
    from voice_engine import DEFAULT_SYSTEM
    if not transcript.strip():
        raise HTTPException(status_code=422, detail="No speech detected in audio")

    prompt = options.prompt
    if prompt is not None:
        prompt = prompt.replace("{transcript}", transcript) if "{transcript}" in prompt else f"{prompt}\n\n{transcript}"
    elif not options.messages or options.messages[-1].role != "tool":
        prompt = transcript
        if options.system is None and not options.messages and not options.selected_tools():
            prompt += "\n\nAnswer in at most 2 short sentences, plain text only, no markdown, no lists, no citations."
    return conversation_messages(options, prompt, DEFAULT_SYSTEM)


async def _speech_from_transcript(transcript: str, stt_ms: float, options: SpeechOptions, *, messages=None):
    from voice_engine import TTS_SR, clean_speech_text, speech_sentences, stream_sentence_audio, tts_stream

    if messages is None:
        messages = _speech_messages(transcript, options)
    started = time.perf_counter()
    response_format = options.response_format
    sentence_mode = not options.selected_tools()
    cleanup = None
    try:
        if sentence_mode:
            sentences = speech_sentences(generate_stream(
                messages=messages,
                max_new_tokens=options.max_tokens,
                **options.generation_options(),
            ))
            first = await anext(sentences, None)
            if first is None:
                raise HTTPException(status_code=502, detail="Model returned no speakable text")
            text, first_token_ms = first
            cleanup = BackgroundTask(sentences.aclose)
            audio = stream_sentence_audio(first, sentences, options.lang, options.voice, response_format)
        else:
            # Tool-enabled turns need a complete reply to distinguish JSON calls from speech.
            result = await generate_reply(options, messages)
            if result["tool_calls"]:
                return JSONResponse({
                    "finish_reason": "tool_calls",
                    "transcript": transcript,
                    "message": {"role": "assistant", "content": None, "tool_calls": result["tool_calls"]},
                    "usage": result["usage"],
                })
            text = clean_speech_text(result["text"])
            if not text:
                raise HTTPException(status_code=502, detail="Model returned no speakable text")
            first_token_ms = result["usage"].get("first_token_ms", 0)
            audio = tts_stream(text, options.lang, options.voice, response_format)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM failed: {exc}") from exc
    llm_ms = round((time.perf_counter() - started) * 1000, 2)

    headers = {
        "X-Transcript": quote(transcript[:600], safe=""),
        "X-Assistant-Text": quote(text[:600], safe=""),
        "X-Assistant-Text-Partial": str(sentence_mode).lower(),
        "X-Stt-Ms": str(stt_ms),
        "X-Llm-Ms": str(llm_ms),
        "X-First-Token-Ms": str(first_token_ms),
        "X-Audio-Sample-Rate": str(TTS_SR),
        "X-Response-Format": response_format,
        "Access-Control-Expose-Headers": (
            "X-Transcript,X-Assistant-Text,X-Assistant-Text-Partial,X-Stt-Ms,X-Llm-Ms,X-First-Token-Ms,"
            "X-Audio-Sample-Rate,X-Response-Format"
        ),
    }
    media_type = "audio/wav" if response_format == "wav" else "audio/pcm"
    return StreamingResponse(
        audio,
        media_type=media_type,
        headers=headers,
        background=cleanup,
    )


@app.post("/v1/speech-to-speech")
async def speech_to_speech(
    audio: UploadFile = File(..., description="Complete audio clip (wav/mp3/flac/ogg)"),
    lang: str = Form("hi"),
    voice: str = Form("Ahana"),
    max_tokens: int = Form(96, ge=1, le=512),
    system: Optional[str] = Form(None),
    response_format: Literal["pcm16", "pcm", "wav"] = Form("pcm16"),
    llm_options: Optional[str] = Form(None, description="JSON object with SpeechOptions fields"),
):
    """Upload the full audio in one request; get streamed spoken audio back."""
    try:
        overrides = json.loads(llm_options) if llm_options is not None else {}
        if not isinstance(overrides, dict):
            raise ValueError("Expected a JSON object")
        options = SpeechOptions.model_validate({
            "lang": lang, "voice": voice, "max_tokens": max_tokens,
            "system": system, "response_format": response_format, **overrides,
        })
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return await _speech_to_speech_response(await audio.read(), options)


@app.post("/v1/speech-to-speech/json")
async def speech_to_speech_json(req: SpeechJsonRequest):
    """Base64 audio variant of /v1/speech-to-speech."""
    import base64
    try:
        data = base64.b64decode(req.audio_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}")
    return await _speech_to_speech_response(data, req)


async def read_live_tool_results(socket: WebSocket, message):
    pending = {call["id"] for call in message["tool_calls"]}
    received = {}
    next_choice = "auto"
    try:
        async with asyncio.timeout(60):
            while pending:
                event = await socket.receive()
                if event["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect()
                if event.get("text") is None:
                    raise HTTPException(400, "Send JSON tool results after a tool call")
                result = LiveToolResult.model_validate_json(event["text"])
                if result.tool_call_id not in pending:
                    raise HTTPException(400, "Unknown or duplicate tool_call_id")
                pending.remove(result.tool_call_id)
                content = result.content
                received[result.tool_call_id] = content if isinstance(content, str) else json.dumps(
                    content, ensure_ascii=False
                )
                if result.tool_choice is not None:
                    next_choice = result.tool_choice
    except TimeoutError as exc:
        raise HTTPException(408, "Timed out waiting for tool results") from exc
    return [
        {"role": "tool", "tool_call_id": call["id"], "content": received[call["id"]]}
        for call in message["tool_calls"]
    ], next_choice


@app.websocket("/v1/speech-to-speech/live")
async def speech_to_speech_live(socket: WebSocket):
    """Accept live 16 kHz mono PCM16 and return transcript events plus streamed audio."""
    from voice_engine import TARGET_SR, pcm16_to_wav, transcribe_sync

    audio = bytearray()
    bytes_per_second = TARGET_SR * 2
    max_audio_bytes = 30 * bytes_per_second
    last_partial_at = 0
    partial = None
    await socket.accept()

    async def recognize(pcm: bytes):
        started = time.perf_counter()
        transcript = await asyncio.to_thread(
            transcribe_sync, pcm16_to_wav(pcm, TARGET_SR), config.options.lang, "ctc"
        )
        return transcript, round((time.perf_counter() - started) * 1000, 2)

    async def send_partial(pcm: bytes):
        transcript, ms = await recognize(pcm)
        await socket.send_json({"type": "partial_transcript", "text": transcript})
        return transcript, ms

    try:
        event = await asyncio.wait_for(socket.receive(), timeout=30)
        if event["type"] == "websocket.disconnect":
            return
        if event.get("text") is None:
            raise HTTPException(400, "Send a JSON start message before audio")
        config = LiveSpeechStart.model_validate_json(event["text"])
        await socket.send_json({"type": "ready", "input_format": "pcm16", "sample_rate": TARGET_SR})
        while True:
            try:
                event = await asyncio.wait_for(socket.receive(), timeout=1.5 if audio else 30)
            except TimeoutError:
                if audio:
                    break
                raise HTTPException(408, "No audio received")
            if event["type"] == "websocket.disconnect":
                return
            if event.get("bytes") is None:
                command = json.loads(event.get("text") or "{}")
                if command == {"type": "stop"}:
                    break
                raise HTTPException(400, "Send binary PCM16 chunks or a stop message")
            chunk = event["bytes"]
            if not chunk or len(chunk) % 2:
                raise HTTPException(400, "Audio chunks must contain whole PCM16 samples")
            if len(audio) + len(chunk) > max_audio_bytes:
                raise HTTPException(413, "Live audio is limited to 30 seconds")
            audio.extend(chunk)
            if len(audio) - last_partial_at >= bytes_per_second and (partial is None or partial.done()):
                if partial is not None:
                    await partial
                last_partial_at = len(audio)
                partial = asyncio.create_task(send_partial(bytes(audio)))

        if not audio:
            raise HTTPException(400, "Empty audio payload")
        if partial is not None:
            transcript, stt_ms = await partial
        if partial is None or last_partial_at != len(audio):
            transcript, stt_ms = await recognize(bytes(audio))
        await socket.send_json({"type": "final_transcript", "text": transcript, "stt_ms": stt_ms})

        options = config.options
        messages = _speech_messages(transcript, options)
        used_ids = {
            call["id"] for message in messages for call in message.get("tool_calls", [])
        }
        for tool_round in range(9):
            response = await _speech_from_transcript(transcript, stt_ms, options, messages=messages)
            if not isinstance(response, JSONResponse):
                break
            if tool_round == 8:
                raise HTTPException(422, "Live speech exceeded 8 tool-call rounds")
            payload = json.loads(response.body)
            message = payload["message"]
            for call in message["tool_calls"]:
                if not isinstance(call["id"], str) or not call["id"] or call["id"] in used_ids:
                    call["id"] = f"call_{uuid.uuid4().hex}"
                used_ids.add(call["id"])
            await socket.send_json({
                "type": "tool_calls",
                **payload,
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
            })
            results, next_choice = await read_live_tool_results(socket, message)
            messages.extend([message, *results])
            options = options.model_copy(update={"tool_choice": next_choice})

        try:
            async with aclosing(response.body_iterator) as stream:
                await socket.send_json({
                    "type": "audio_start",
                    "format": options.response_format,
                    "sample_rate": int(response.headers["X-Audio-Sample-Rate"]),
                    "assistant_text": unquote(response.headers["X-Assistant-Text"]),
                    "assistant_text_partial": response.headers["X-Assistant-Text-Partial"] == "true",
                    "first_token_ms": float(response.headers["X-First-Token-Ms"]),
                    "llm_ms": float(response.headers["X-Llm-Ms"]),
                })
                async for chunk in stream:
                    await socket.send_bytes(chunk)
        finally:
            if response.background is not None:
                await response.background()
        await socket.send_json({"type": "done"})
        await socket.close()
    except (WebSocketDisconnect, OSError):
        pass
    except (ValidationError, ValueError, HTTPException, TimeoutError) as exc:
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc) or "Start message timed out"
        with suppress(WebSocketDisconnect, OSError):
            await socket.send_json({"type": "error", "detail": detail})
            await socket.close(code=1008)
    except Exception:
        with suppress(WebSocketDisconnect, OSError):
            await socket.send_json({"type": "error", "detail": "Live speech processing failed"})
            await socket.close(code=1011)
    finally:
        if partial is not None:
            partial.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await partial


@app.get("/v1/voice/status")
async def voice_status():
    from voice_engine import stt_ready, STT_MODEL_DIR, TTS_SERVER_URL, TTS_SR
    return {
        "stt": "indic-conformer-600m-multilingual",
        "stt_loaded": stt_ready(),
        "stt_dir": STT_MODEL_DIR,
        "tts": "Maya2-Native Q8_0 GGUF",
        "tts_server": TTS_SERVER_URL,
        "tts_sample_rate": TTS_SR,
        "max_concurrency": MAX_CONCURRENCY,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        workers=1,  # IMPORTANT: keep 1 worker so the model stays loaded once and batching works
    )
