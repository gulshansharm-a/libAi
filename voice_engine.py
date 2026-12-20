"""Speech-to-speech audio and sentence streaming for IndicConformer and TTS."""

from contextlib import aclosing
import io
import os
import re
import struct
import time
import math
import asyncio
import importlib.util
import threading
from typing import AsyncIterator

import anyio
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from urllib.parse import quote


# -----------------------
# Config
# -----------------------
STT_MODEL_DIR = os.getenv("STT_MODEL_DIR", "/workspace/libAi/models/indic-conformer-600m")
TTS_SERVER_URL = os.getenv("TTS_SERVER_URL", "http://127.0.0.1:18002")
TTS_MODEL_NAME = os.getenv("TTS_MODEL_NAME", "Mithi v2 Flash")
DEFAULT_LANG = os.getenv("VOICE_LANG", "hi")
DEFAULT_VOICE = os.getenv("VOICE_NAME", "Ahana")
TARGET_SR = 16000
TTS_SR = int(os.getenv("TTS_SAMPLE_RATE", "16000"))  # 16k keeps voice clear but lighter on network/GPU
STT_THREADS = int(os.getenv("STT_INTRA_THREADS", "4"))
STT_DEVICE = os.getenv("STT_DEVICE", "cpu").lower()
SPEECH_TEXT_LIMIT = 500
SENTENCE_END = re.compile(r"""(?:[।॥!?！？。]+|\.{2,}|[.](?=\s|["'”’»)\]]+\s))["'”’»)\]]*""")
CLAUSE_END = re.compile(r"[,;:，、](?=\s)")
SPEECH_PIECE_CHARS = 60
FIRST_SPEECH_PIECE_CHARS = 32
MIN_SPEECH_PIECE_CHARS = 16

DEFAULT_SYSTEM = (
    "You are a helpful voice assistant. For spoken replies, use the same language as the user, "
    "in at most 2 short natural spoken sentences. Plain text only: no markdown, "
    "no bullet points, no headings, no links, no citations."
)

_stt_model = None
_stt_init_lock = threading.Lock()


# -----------------------
# Audio helpers
# -----------------------
def decode_audio(data: bytes) -> np.ndarray:
    """Decode any soundfile-supported format to 16 kHz mono float32."""
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    audio = np.asarray(audio, dtype=np.float32).mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(int(sr), TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(audio)


def _to_text(out) -> str:
    """Normalize the various return shapes of IndicConformer into a string."""
    if isinstance(out, str):
        return out.strip()
    if isinstance(out, (tuple, list)):
        return _to_text(out[0]) if out else ""
    if isinstance(out, dict):
        for k in ("text", "transcript", "output", "ctc"):
            if k in out:
                return _to_text(out[k])
    return str(out).strip()


# -----------------------
# STT (thread-safe, called via asyncio.to_thread)
# -----------------------
def _load_stt():
    global _stt_model
    if _stt_model is not None:
        return _stt_model
    with _stt_init_lock:
        if _stt_model is not None:
            return _stt_model
        import torch
        torch.set_num_threads(STT_THREADS)

        if STT_DEVICE == "cuda":
            from indic_cuda import IndicCuda
            _stt_model = IndicCuda(STT_MODEL_DIR)
            print("[stt] IndicConformer-600M CTC loaded on CUDA", flush=True)
            return _stt_model
        if STT_DEVICE != "cpu":
            raise ValueError("STT_DEVICE must be cpu or cuda")

        # Load the remote-code module by path: avoids HF's dynamic module cache
        # entirely and honours our CPU / thread-count patch in model_onnx.py.
        import types
        import onnxruntime as ort

        path = os.path.join(STT_MODEL_DIR, "model_onnx.py")
        spec = importlib.util.spec_from_file_location("libai_indic_model", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Keep the CPU mode available on hosts without CUDA.
        original_session = ort.InferenceSession

        def _cpu_session(onnx_path, **_kwargs):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = STT_THREADS
            opts.inter_op_num_threads = 1
            return original_session(
                onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )

        mod.ort = types.SimpleNamespace(
            InferenceSession=_cpu_session,
            SessionOptions=ort.SessionOptions,
            get_available_providers=ort.get_available_providers,
        )
        config = mod.IndicASRConfig(ts_folder=STT_MODEL_DIR)
        model = mod.IndicASRModel(config)
        if hasattr(model, "eval"):
            model.eval()
        _stt_model = model
        print("[stt] IndicConformer-600M loaded on CPU", flush=True)
        return _stt_model


def transcribe_sync(data: bytes, lang: str = DEFAULT_LANG, decoder: str = "ctc") -> str:
    import torch
    model = _load_stt()
    wav = decode_audio(data)
    tensor = torch.from_numpy(wav).unsqueeze(0)
    with torch.inference_mode():
        out = model(tensor, lang, decoder)
    return _to_text(out)


def stt_ready() -> bool:
    return _stt_model is not None


def warmup_stt() -> float:
    """Load + run one short utterance at startup so first request is not slow."""
    import torch
    t = time.perf_counter()
    model = _load_stt()
    with torch.inference_mode():
        model(torch.zeros(1, 38400), DEFAULT_LANG, "ctc")
    return round((time.perf_counter() - t) * 1000.0, 1)


# -----------------------
# LLM
# -----------------------
def clean_speech_text(text: str) -> str:
    """Strip markdown/noise that should never be spoken aloud."""
    lines = []
    for line in text.strip().splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(("*", "#", "- ", "•", "1.", "2.", "3.")):
            continue
        lines.append(s)
    out = " ".join(lines)
    out = out.replace("**", "").replace("__", "").replace("`", "")
    text = " ".join(out.split())[:SPEECH_TEXT_LIMIT]
    return text if any(char.isalnum() for char in text) else ""


def _speech_boundary(text: str, limit: int):
    # A piece like "हाँ।" ends before Mithi can render the next one. Keep
    # short interjections with the following phrase unless the turn is done.
    sentence = next(
        (match for match in SENTENCE_END.finditer(text) if match.end() >= MIN_SPEECH_PIECE_CHARS),
        None,
    )
    if sentence and sentence.end() <= limit:
        return sentence.end()
    if len(text) > limit:
        clause = next(CLAUSE_END.finditer(text, 24, limit), None)
        if clause:
            return clause.end()
        space = text.rfind(" ", 24, limit + 1)
        if space != -1:
            return space
    return sentence.end() if sentence else None


async def speech_sentences(chunks) -> AsyncIterator[tuple[str, float]]:
    """Turn Qwen deltas into sentences or shorter phrases for long lines."""
    pending = ""
    remaining = SPEECH_TEXT_LIMIT
    limit = FIRST_SPEECH_PIECE_CHARS
    first_token_ms = 0.0
    async with aclosing(chunks):
        async for chunk in chunks:
            if chunk.get("done"):
                break
            first_token_ms = chunk["first_token_ms"]
            pending = (pending + chunk["content"]).lstrip()
            while end := _speech_boundary(pending, limit):
                sentence = clean_speech_text(pending[:end])[:remaining]
                pending = pending[end:].lstrip()
                if sentence:
                    yield sentence, first_token_ms
                    limit = SPEECH_PIECE_CHARS
                    remaining -= len(sentence) + 1
                    if remaining <= 0:
                        return
        tail = clean_speech_text(pending)[:remaining]
        if tail:
            yield tail, first_token_ms


# -----------------------
# TTS streaming
# -----------------------
async def tts_stream(
    text: str,
    lang: str = DEFAULT_LANG,
    voice: str = DEFAULT_VOICE,
    response_format: str = "pcm16",
    max_frames: int = 512,
) -> AsyncIterator[bytes]:
    import aiohttp

    # Both local TTS backends accept "{Voice}: text" for a built-in voice.
    if voice and not text.lstrip().startswith("{"):
        text = f"{{{voice}}}: {text}"

    payload = {
        "input": text,
        "lang": lang,
        "stream": True,
        "response_format": response_format,
        "n_predict": max_frames,
    }
    timeout = aiohttp.ClientTimeout(total=300, sock_connect=10)

    alignment = {"pcm": 4, "pcm16": 2}.get(response_format, 1)
    carry = b""
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(TTS_SERVER_URL + "/tts", json=payload) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(f"TTS server error {resp.status}: {body[:500]}")
            async for chunk in resp.content.iter_chunked(8192):
                data = carry + chunk
                end = len(data) - len(data) % alignment
                carry = data[end:]
                if end:
                    yield data[:end]
            if carry:
                raise RuntimeError("Incomplete TTS sample")


# Give each of the four Mithi workers a chance to start a turn's second
# phrase before a burst of new turns can fill the entire synthesis queue.
_tts_starts = asyncio.Semaphore(int(os.getenv("TTS_START_CONCURRENCY", "4")))


async def stream_sentence_audio(first, sentences, lang, voice, response_format, spoken_parts=None):
    """Synthesize up to two pieces ahead and deliver their audio in order."""
    pcm_format = "pcm16" if response_format == "wav" else response_format
    wav_header_pending = response_format == "wav"
    slots = asyncio.Semaphore(2)
    pending = asyncio.Queue()
    active = set()

    async def synthesize(text, queue):
        try:
            async with aclosing(tts_stream(text, lang, voice, pcm_format)) as audio:
                async for chunk in audio:
                    await queue.put(chunk)
        except Exception as exc:
            await queue.put(exc)
        else:
            await queue.put(None)

    async def prepare():
        try:
            sentence = first
            async with aclosing(sentences):
                while sentence is not None:
                    await slots.acquire()
                    text = sentence[0]
                    queue = asyncio.Queue(maxsize=8)
                    task = asyncio.create_task(synthesize(text, queue))
                    active.add(task)
                    pending.put_nowait((text, task, queue))
                    sentence = await anext(sentences, None)
        finally:
            pending.put_nowait(None)

    await _tts_starts.acquire()
    starting = True
    producer = asyncio.create_task(prepare())
    try:
        while (item := await pending.get()) is not None:
            text, task, queue = item
            started = False
            while (audio := await queue.get()) is not None:
                if isinstance(audio, Exception):
                    raise audio
                if starting:
                    starting = False
                    _tts_starts.release()
                if wav_header_pending:
                    yield streaming_wav_header(TTS_SR)
                    wav_header_pending = False
                if not started and spoken_parts is not None:
                    spoken_parts.append(text)
                started = True
                yield audio
            await task
            active.remove(task)
            slots.release()
        await producer
    finally:
        if starting:
            _tts_starts.release()
        with anyio.CancelScope(shield=True):
            producer.cancel()
            for task in active:
                task.cancel()
            await asyncio.gather(producer, *active, return_exceptions=True)


def streaming_wav_header(sample_rate: int) -> bytes:
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 0xFFFFFFFF, b"WAVE", b"fmt ", 16,
        1, 1, sample_rate, sample_rate * 2, 2, 16, b"data", 0xFFFFFFFF,
    )


def pcm16_to_wav(pcm: bytes, sample_rate: int = TTS_SR) -> bytes:
    """Wrap raw s16le mono PCM in a WAV header (for the non-streaming helper)."""
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def header_text(value: str, limit: int = 600) -> str:
    """ASCII-safe HTTP header value for transcript / assistant text."""
    return quote(value[:limit], safe="")
