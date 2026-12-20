"""Local Mithi v2 Flash backend compatible with libAi's /tts client."""

import asyncio
import importlib.util
import os
import re
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from voice_engine import streaming_wav_header

MODEL_NAME = "Mithi v2 Flash"
VOICE_PREFIX = re.compile(r"^\{([^{}]+)\}:\s*")


def load_model():
    default_dir = Path(__file__).parent / "models/mithi-v2-flash"
    model_dir = Path(os.getenv("MITHI_MODEL_DIR", default_dir)).resolve()
    spec = importlib.util.spec_from_file_location("libai_mithi", model_dir / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.set_num_threads(int(os.getenv("MITHI_CPU_THREADS", "2")))
    model = module.Mithi(model_dir=str(model_dir), device=os.getenv("MITHI_DEVICE", "cuda"))
    model.synthesize("नमस्ते, आप कैसे हैं?", lang="hi", voice="ahana")
    return model, module.SR


@torch.inference_mode()
def render(model, piece, lang, voice, seed):
    return model.synth_sentence(piece, lang, voice, seed)


def smooth_silence(audio: np.ndarray, rate: int) -> np.ndarray:
    """Trim quiet edges and shorten long internal pauses without cutting speech."""
    frame_size = rate // 100
    frames = audio[:audio.size // frame_size * frame_size].reshape(-1, frame_size)
    quiet = np.max(np.abs(frames), axis=1) < 0.006
    voiced = np.flatnonzero(~quiet)
    if not voiced.size:
        return audio
    first, last = int(voiced[0]), int(voiced[-1])
    start = max(0, first - 5) * frame_size
    end = min(audio.size, (last + 8) * frame_size)
    pauses = np.flatnonzero(np.diff(quiet[first:last + 1])).reshape(-1, 2) + first + 1
    pieces = []
    for left, right in pauses:
        if right - left >= 30:
            pieces.append(audio[start:(left + 9) * frame_size])
            start = (right - 9) * frame_size
    if not pieces:
        return audio[start:end]
    pieces.append(audio[start:end])
    return np.concatenate(pieces)


@asynccontextmanager
async def lifespan(app):
    # Keep the process-global eSpeak and Torch RNG state on one worker, even
    # when a client cancels an in-flight synthesis.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mithi") as executor:
        app.state.executor = executor
        app.state.model, app.state.sample_rate = await asyncio.get_running_loop().run_in_executor(
            executor, load_model
        )
        yield


app = FastAPI(lifespan=lifespan)


class TTSRequest(BaseModel):
    input: str = Field(min_length=1, max_length=4000)
    lang: str = "hi"
    voice: str = "ahana"
    response_format: Literal["pcm", "pcm16", "wav"] = "wav"
    n_predict: int = Field(default=512, ge=1, le=4096)
    seed: int = Field(default=-1, ge=-1, le=4294967295)


@app.get("/health")
async def health(request: Request):
    return {"status": "ok", "model": MODEL_NAME, "device": str(request.app.state.model.dev)}


@app.post("/tts")
async def speech(req: TTSRequest, request: Request):
    model = request.app.state.model
    rate = request.app.state.sample_rate
    executor = request.app.state.executor
    text = req.input.strip()
    prefix = VOICE_PREFIX.match(text)
    voice = (prefix.group(1) if prefix else req.voice).strip().lower()
    if prefix:
        text = text[prefix.end():].strip()
    lang = req.lang.lower()
    if not any(char.isalnum() for char in text) or voice not in model.voices or lang not in model.LANGS:
        raise HTTPException(422, detail="Empty text or unsupported Mithi voice/language")
    seed = secrets.randbits(32) if req.seed == -1 else req.seed

    async def chunks():
        loop = asyncio.get_running_loop()
        pieces = [
            piece for piece in await loop.run_in_executor(executor, model.split, text, lang)
            if any(char.isalnum() for char in piece)
        ]
        remaining = req.n_predict * rate * 80 // 1000
        for index, piece in enumerate(pieces):
            data = await loop.run_in_executor(executor, render, model, piece, lang, voice, seed)
            data = smooth_silence(data, rate)
            if index:
                data = np.concatenate((np.zeros(int(rate * 0.15), dtype=np.float32), data))
            data = np.clip(data[:remaining], -1.0, 1.0)
            remaining -= data.size
            if req.response_format == "pcm":
                yield data.astype("<f4", copy=False).tobytes()
            else:
                yield (data * 32767).astype("<i2").tobytes()
            if remaining <= 0:
                break

    async def audio():
        wav_header_pending = req.response_format == "wav"
        async with aclosing(chunks()) as output:
            async for chunk in output:
                if wav_header_pending:
                    yield streaming_wav_header(rate)
                    wav_header_pending = False
                yield chunk

    if req.response_format == "wav":
        media_type = "audio/wav"
    elif req.response_format == "pcm":
        media_type = f"audio/pcm;rate={rate};encoding=float;bits=32"
    else:
        media_type = f"audio/pcm;rate={rate};encoding=signed-int;bits=16"
    return StreamingResponse(audio(), media_type=media_type)
