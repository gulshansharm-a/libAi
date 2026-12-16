# libAi voice gateway (Chatterbox V3)

This is an optional separate voice worker. Existing chat API, deployment and optimized
Gemma streaming batch engine are unchanged. The voice worker invokes that same chat
endpoint using a server-side API key. Separate dependencies avoid the Chatterbox V3
Torch 2.6 / Transformers 5.2 vs Gemma worker Torch 2.7 / Transformers 4.55 conflict.

## Pipeline

One full 16 kHz mono signed little-endian PCM16 recording per turn (maximum 15 seconds)
→ IndicConformer 600M CTC (CPU by default) → existing Gemma WebSocket (streaming text)
→ phrase buffer → ResembleAI Chatterbox Multilingual V3 (GPU) → binary PCM audio.

Chatterbox's documented Python generate() returns a completed waveform. This gateway
streams separate completed phrases while later LLM text is still generated; it does NOT
claim native incremental audio synthesis within one phrase. TTS and STT have separate
single-model locks and can overlap with the remote LLM. Up to 10 voice sessions may
connect, but audio generation is serialized per voice worker for model safety.
No real 10-user voice load benchmark has been performed. Scale only after testing.
Hindi speech recognition and Hindi/English TTS are supported; English is not an official
input language of this IndicConformer model and Marathi is not a supported TTS language.

## Build and test

Use a separate RunPod Load Balancer endpoint selecting this feature branch,
Dockerfile.voice (repository root), and port 8000 for service and health.
Use a reviewed upstream Chatterbox commit containing t3_model="v3" (the published
older PyPI build may default to V2). The Dockerfile defaults to upstream master for
development; pin CHATTERBOX_REF to a reviewed immutable SHA before production builds.
The upstream ASR repository is gated: accept its access conditions at
https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual then obtain a
read-only HF token and review the remote code. Set INDIC_ASR_REVISION to that
reviewed immutable Hugging Face commit SHA. This is required.

Set these environment variables privately:
- LIBAI_CHAT_WS=wss://zdithtzu4nxfg5.api.runpod.ai/ws/chat
- LIBAI_CHAT_API_KEY=your RunPod upstream key (secret)
- HF_TOKEN=your authorized read-only HF token (secret)
- INDIC_ASR_REVISION=reviewed ASR commit SHA
- HF_HOME=/runpod-volume/huggingface (mount persistent volume; change if mount differs)
- ASR_DEVICE=cpu (default; GPU ONNX support not verified)
- TTS_DEVICE=cuda
- VOICE_MAX_SESSIONS=10 (connection admission, NOT concurrent TTS)
- PORT=8000 and PORT_HEALTH=8000
- Start with min workers 0, max workers 1, idle timeout 180s for cost control.

The voice endpoint uses another GPU and can incur additional compute/storage charges.
No new cloud worker or deployment has been enabled by this change.
The existing chat worker must be reachable via the authenticated public WebSocket.
Verify actual egress and auth, GPU readiness, 12GB fit, Hindi pronunciation, then test
10 and 20 simultaneous sessions before production. Do not expose the local worker
without authentication: RunPod edge auth or a trusted backend proxy is required.

Local build (from repo root):
    docker build -f Dockerfile.voice --build-arg CHATTERBOX_REF=<reviewed-sha> -t libai-voice .
    docker run --rm --gpus all -p 8000:8000 --env-file voice.env -v voice-cache:/runpod-volume/huggingface libai-voice

Health: GET /ping reports 204 loading, 200 ready, 503 initialization failed.
GET /health reports model readiness and connection limits. Build and real GPU
model loading have not been tested here.

## WebSocket protocol

URL after deployment: wss://<new-voice-endpoint>.api.runpod.ai/ws/voice
Use the voice endpoint's authorized RunPod API key in the upgrade header.
Send JSON initialization:
    {"type":"init","system_prompt":"Answer in spoken Hindi.","max_tokens":128,"temperature":0.5,"top_p":0.9,"stt_language":"hi","tts_language":"hi","exaggeration":0.5}

Wait for initialized. Send a single binary frame of raw PCM16 (not WAV container or
base64), 16kHz mono, maximum 15 seconds. Client records complete turn first.
Receive:
- transcript (text, stt_ms)
- text_delta (content)
- audio_start (index, sample_rate, format, channels)
- binary frames, in order, PCM16 audio for that phrase
- audio_end (index)
- done (text, stt_ms, first_text_ms, first_audio_ms, total_ms)
- error (detail); reconnect after a failed voice turn.

Text and audio events can interleave, but each audio segment's binary frames are ordered.
Play audio as it arrives; use the sample rate in audio_start. All reported times are
gateway-side elapsed from full recording receipt (not end-to-end microphone latency).
Send configure to update session settings between turns; ping returns pong when idle.
Wait for done before sending another turn. History is maintained per live voice socket,
limited to 12 messages; reconnect resets history. The upstream context limit still applies.
No interruption, voice cloning API, PDF retrieval, or native TTS batching yet.

## CPU-only checks
    python -m unittest test_voice_gateway.py -v

These mock the LLM and audio model calls; they do not measure real GPU performance.
