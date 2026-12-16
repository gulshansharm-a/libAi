"""Optional voice gateway. Existing libAi chat worker is an upstream service."""
import asyncio
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Response
from pydantic import BaseModel, Field, ValidationError

log = logging.getLogger("libai.voice")
ASR_ID = "ai4bharat/indic-conformer-600m-multilingual"
CHAT_URL = os.getenv("LIBAI_CHAT_WS", "wss://zdithtzu4nxfg5.api.runpod.ai/ws/chat")
CHAT_KEY = os.getenv("LIBAI_CHAT_API_KEY", "")
ASR_CODES = set("as bn brx doi gu hi kn ks kok mai ml mni mr ne or pa sa sat sd ta te ur".split())
TTS_CODES = set("ar da de el en es fi fr he hi it ja ko ms nl no pl pt ru sv sw tr zh".split())
MAX_AUDIO_BYTES = 16000 * 2 * 15
MAX_SESSIONS = int(os.getenv("VOICE_MAX_SESSIONS", "10"))
MAX_TURN_SECONDS = 180
admission = asyncio.Semaphore(MAX_SESSIONS)
asr_gate = asyncio.Lock()
tts_gate = asyncio.Lock()
asr = tts = None
status = "loading"

class Settings(BaseModel):
    system_prompt: str | None = Field(default=None, max_length=12000)
    max_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.5, ge=0, le=2)
    top_p: float = Field(default=0.9, ge=0, le=1)
    stt_language: str = "hi"
    tts_language: str = "hi"
    exaggeration: float = Field(default=0.5, ge=0, le=1)

    def check(self):
        if self.stt_language not in ASR_CODES:
            raise ValueError("Unsupported IndicConformer speech input language")
        if self.tts_language not in TTS_CODES:
            raise ValueError("Unsupported Chatterbox V3 output language")
        return self

def load_models():
    global asr, tts
    from transformers import AutoModel
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    asr = AutoModel.from_pretrained(ASR_ID, trust_remote_code=True,
        revision=os.environ["INDIC_ASR_REVISION"]).eval()
    asr.to(os.getenv("ASR_DEVICE", "cpu"))
    tts = ChatterboxMultilingualTTS.from_pretrained(
        device=os.getenv("TTS_DEVICE", "cuda"), t3_model="v3")

async def initialize():
    global status
    try:
        if not CHAT_KEY and CHAT_URL.startswith("wss://"):
            raise ValueError("Set LIBAI_CHAT_API_KEY privately")
        await asyncio.to_thread(load_models)
        status = "ready"
    except Exception:
        log.exception("Voice initialization failed")
        status = "failed"

@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(initialize())
    try:
        yield
    finally:
        if not task.done():
            await task

app = FastAPI(title="libAi voice gateway", lifespan=lifespan)

@app.get("/ping")
async def ping():
    return Response(status_code={"loading":204,"failed":503,"ready":200}[status])

@app.get("/health")
async def health():
    return {"ready":status == "ready","status":status,"asr":ASR_ID,
            "tts":"ResembleAI/chatterbox V3","max_sessions":MAX_SESSIONS,
            "tts_parallel_generations":1}

async def blocking(gate, fn, *args):
    # A cancelled coroutine must not release a model while its thread is still running.
    async with gate:
        task = asyncio.create_task(asyncio.to_thread(fn, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            try:
                await task
            finally:
                raise

def transcribe(audio, lang):
    import numpy as np
    import torch
    samples = np.frombuffer(audio, dtype="<i2").astype("float32") / 32768
    wav = torch.from_numpy(samples).unsqueeze(0)
    with torch.inference_mode():
        result = asr(wav, lang, "ctc")
    if not isinstance(result, str) or not result.strip():
        raise ValueError("No speech recognized")
    return result.strip()

def synthesize(text, cfg):
    import numpy as np
    import torch
    with torch.inference_mode():
        wav = tts.generate(text, language_id=cfg.tts_language,
                           exaggeration=cfg.exaggeration)
    arr = wav.detach().cpu().float().numpy().reshape(-1)
    return (np.clip(arr, -1, 1) * 32767).astype("<i2").tobytes(), int(tts.sr)

class PhraseBuffer:
    """Emit complete sentences, or bounded word-aligned phrases for long sentences."""
    def __init__(self):
        self.pending = ""
    def feed(self, text, final=False):
        self.pending += text
        out = []
        while self.pending:
            m = re.search(r"[.!?।！？](?:\s|$)", self.pending)
            if m and m.end() <= 240:
                n = m.end()
            elif len(self.pending) >= 120:
                n = self.pending.rfind(" ", 0, 120)
                if n < 1:
                    if not final and len(self.pending) < 240:
                        break
                    n = min(240, len(self.pending))
            elif final:
                n = len(self.pending)
            else:
                break
            if self.pending[:n].strip():
                out.append(self.pending[:n].strip())
            self.pending = self.pending[n:].lstrip()
        return out

async def voice_turn(ws, upstream, cfg, history, audio):
    t0 = time.perf_counter()
    transcript = await blocking(asr_gate, transcribe, audio, cfg.stt_language)
    stt_ms = round((time.perf_counter()-t0)*1000,2)
    await ws.send_json({"type":"transcript","text":transcript,"stt_ms":stt_ms})
    messages = history[-12:] + [{"role":"user","content":transcript}]
    phrases = asyncio.Queue(maxsize=8)
    chunks = []
    first_llm = first_audio = None
    send_lock = asyncio.Lock()
    async def emit(event):
        async with send_lock:
            await ws.send_json(event)
    async def producer():
        nonlocal first_llm
        buf = PhraseBuffer()
        await upstream.send(json.dumps({"type":"chat","messages":messages}))
        while True:
            event = json.loads(await upstream.recv())
            typ = event.get("type")
            if typ == "error":
                raise ValueError("Upstream chat error: " + str(event.get("detail","unknown"))[:300])
            if typ == "delta" and event.get("content"):
                content = event["content"]
                chunks.append(content)
                if first_llm is None:
                    first_llm = round((time.perf_counter()-t0)*1000,2)
                await emit({"type":"text_delta","content":content})
                for phrase in buf.feed(content):
                    await phrases.put(phrase)
            if typ == "done":
                for phrase in buf.feed("", final=True):
                    await phrases.put(phrase)
                await phrases.put(None)
                return
    async def consumer():
        nonlocal first_audio
        index = 0
        while (phrase := await phrases.get()) is not None:
            pcm, sr = await blocking(tts_gate, synthesize, phrase, cfg)
            if not pcm:
                raise RuntimeError("TTS returned no audio")
            index += 1
            if first_audio is None:
                first_audio = round((time.perf_counter()-t0)*1000,2)
            async with send_lock:
                await ws.send_json({"type":"audio_start","index":index,
                    "sample_rate":sr,"format":"pcm_s16le","channels":1})
                # Network chunking of a completed phrase, not native token-level TTS.
                frame_bytes = max(2, sr // 10 * 2)
                for i in range(0,len(pcm),frame_bytes):
                    await ws.send_bytes(pcm[i:i+frame_bytes])
                await ws.send_json({"type":"audio_end","index":index})
    async with asyncio.TaskGroup() as tg:
        tg.create_task(producer())
        tg.create_task(consumer())
    text = "".join(chunks)
    history.extend([{"role":"user","content":transcript},{"role":"assistant","content":text}])
    del history[:-12]
    await emit({"type":"done","text":text,"stt_ms":stt_ms,
                "first_text_ms":first_llm,"first_audio_ms":first_audio,
                "total_ms":round((time.perf_counter()-t0)*1000,2)})

@app.websocket("/ws/voice")
async def voice(ws: WebSocket):
    import websockets
    await ws.accept()
    if status != "ready":
        await ws.send_json({"type":"error","detail":"Voice models not ready"})
        await ws.close(code=1013)
        return
    if admission.locked():
        await ws.send_json({"type":"error","detail":"Voice session capacity reached"})
        await ws.close(code=1013)
        return
    async with admission:
        cfg = Settings()
        history = []
        try:
            async with websockets.connect(CHAT_URL, additional_headers=(
                    {"Authorization":"Bearer "+CHAT_KEY} if CHAT_KEY else None),
                    open_timeout=120, close_timeout=5, ping_interval=20) as upstream:
                initialized = False
                while True:
                    incoming = await ws.receive()
                    if incoming["type"] == "websocket.disconnect":
                        return
                    if incoming.get("text") is not None:
                        try:
                            msg = json.loads(incoming["text"])
                            if not isinstance(msg,dict):
                                raise ValueError("Expected a JSON object")
                            if msg.get("type") == "ping":
                                await ws.send_json({"type":"pong"})
                                continue
                            if msg.get("type") not in ("init","configure"):
                                raise ValueError("Send init/configure, or one binary audio frame")
                            candidate = Settings(**{**cfg.model_dump(), **{
                                k:v for k,v in msg.items() if k in Settings.model_fields}}).check()
                            await upstream.send(json.dumps({"type":"init" if not initialized else "configure",
                                **candidate.model_dump(include={"system_prompt","max_tokens","temperature","top_p"})}))
                            async with asyncio.timeout(120):
                                ack = json.loads(await upstream.recv())
                            if ack.get("type") not in ("initialized","configured"):
                                raise ValueError(str(ack.get("detail","Chat initialization failed")))
                            cfg = candidate
                            initialized = True
                            await ws.send_json({"type":"initialized" if msg["type"]=="init" else "configured",
                                "settings":cfg.model_dump(),"limits":ack.get("limits"),
                                "input":{"sample_rate":16000,"channels":1,"format":"pcm_s16le",
                                         "max_seconds":15}})
                        except (ValueError, ValidationError) as e:
                            await ws.send_json({"type":"error","detail":str(e)[:300]})
                    elif incoming.get("bytes") is not None:
                        audio = incoming["bytes"]
                        if not initialized or not audio or len(audio)%2 or len(audio)>MAX_AUDIO_BYTES:
                            await ws.send_json({"type":"error","detail":"Initialize first; send one valid mono PCM16 16kHz frame, max 15s"})
                            continue
                        async with asyncio.timeout(MAX_TURN_SECONDS):
                            await voice_turn(ws, upstream, cfg, history, audio)
        except WebSocketDisconnect:
            return
        except Exception:
            log.exception("Voice session failed")
            try:
                await ws.send_json({"type":"error","detail":"Voice turn failed; reconnect and initialize again"})
                await ws.close(code=1011)
            except Exception:
                pass
