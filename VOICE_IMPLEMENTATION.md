# Live Voice (Speech-to-Speech) Implementation

This server runs:
- **LLM:** Qwen 3.5 4B Q4_K_M (same chat model, GPU)
- **STT:** AI4Bharat IndicConformer 600M on **CUDA** (`STT_DEVICE=cuda`)
- **TTS:** Mithi v2 Flash on **CUDA**, **2 workers only** (`--workers 2`)

Low/medium network profile (to avoid choke):
- Mic intake: raw PCM16 mono **8 kHz or 16 kHz** (default 16 kHz), max 20s.
- TTS output: **16 kHz** audio.
- WS default output: **Opus 16 kbps**, 20 ms mono frames (small packets).
- Small audio frames (`audio_frame_bytes` default 960 bytes for PCM mode).

## Endpoints

| Endpoint | Use |
|---|---|
| `WS /v1/speech-to-speech/live` | Live mic chunks -> partial/final transcript -> streamed spoken reply |
| `POST /v1/speech-to-speech` | Full audio file upload (multipart) -> streamed audio reply (or JSON tool call) |
| `POST /v1/speech-to-speech/json` | Base64 audio JSON -> same as above |
| `POST /v1/audio/transcriptions` | STT only |
| `GET /v1/voice/status` | STT/TTS loaded/config status |
| `GET /health` | App/model health |

Auth (public route): same portal token auth as chat (`Authorization: Bearer <token>` on WS upgrade / HTTP, or portal auth as configured).

## WebSocket: `/v1/speech-to-speech/live`

Use **one WebSocket per spoken turn**. Same socket handles transcription, optional book/tool context, LLM reply, and audio streaming.

### 1) Connect
- Browser/relay: `wss://<public-host>/v1/speech-to-speech/live` (same-origin/proxied; keep AI token on relay).
- Local: `ws://127.0.0.1:18000/v1/speech-to-speech/live`

### 2) Send `start` (text JSON)
```json
{
  "type": "start",
  "lang": "hi",
  "voice": "Ahana",
  "output_codec": "opus",
  "input_sample_rate": 16000,
  "audio_frame_bytes": 960,
  "delivery_ack": false,
  "idle_timeout_ms": 700,
  "context_from_client": false,
  "context_timeout_ms": 1200,
  "max_tokens": 96,
  "temperature": 0.3
}
```

Notes:
- `input_sample_rate`: `8000` (low) or `16000` (medium/default). Use 8000 on bad networks.
- `output_codec`: `"opus"` (default, recommended) or omit/`null` for raw PCM16.
- For raw PCM16 output, keep `response_format:"pcm16"` (default) and `audio_frame_bytes: 960`.
- `idle_timeout_ms` (300-5000, default 700): fallback end-of-turn if mic chunks stop.
- `context_from_client`: set `true` only when relay will provide book excerpts/tool context.

Server replies:
```json
{"type":"ready","input_format":"pcm16","sample_rate":16000,"turn_id":"...","idle_timeout_ms":700,"context_timeout_ms":1200,"output_codec":"opus","output_sample_rate":16000}
```

### 3) Stream microphone audio (binary)
- Send **raw signed PCM16 little-endian, mono** at the selected `input_sample_rate`.
- **Do not** send WAV/WebM/Ogg headers or compressed mic audio.
- Recommended chunk: 20-100 ms (16 kHz 20ms = 640 bytes; 8 kHz 20ms = 320 bytes).
- Send chunks as they are captured (do not buffer whole recording).
- Max recording: 20 seconds.

### 4) Stop turn
When user releases mic / VAD end:
```json
{"type":"stop"}
```
Flush the last mic chunk before `stop`. Keep socket open for response. Silent PCM counts as input; JSON ping does not extend idle timer.

### 5) Receive events
Events arrive as text JSON; audio arrives as binary messages.

Typical sequence:
- `partial_transcript` (replace previous text on UI)
- `final_transcript` (`text`, `stt_ms`, `turn_id`, `context_requested`)
- optional `tool_calls` (same socket; send `tool_result` back)
- `audio_start` (`format`, `sample_rate`, `frame_ms/channels/bitrate` for opus, `assistant_text`, timing)
- binary audio chunks (stream immediately)
- `done` (timing stats, final `assistant_text`)

Special:
- `no_speech` + `done` (`reason:no_speech`) when audio is silent/empty.
- `error` with `detail` on failure.

Example `audio_start` (opus):
```json
{"type":"audio_start","turn_id":"...","format":"opus","sample_rate":16000,"frame_ms":20,"channels":1,"bitrate":16000,"assistant_text":"...","assistant_text_partial":true,"first_token_ms":193.2,"llm_ms":415.4}
```

## Playback

### Opus (default, recommended)
- Each binary WS message = **one raw Opus packet** (20 ms, mono, 16 kHz, ~16 kbps target).
- No Ogg/WebM container. Do **not** pass packets to `decodeAudioData()`.
- Decode with one persistent Opus decoder per turn (libopus/WebCodecs/wasm opus decoder).
- Queue decoded PCM on a continuous audio timeline. Start playback on first packet.

### PCM16 fallback
- Set `output_codec` to `null` (or omit) and use `response_format:"pcm16"`.
- Binary messages are raw signed PCM16 LE mono at `audio_start.sample_rate` (16 kHz).
- Messages may be partial frames; preserve leftover bytes.
- Schedule on a continuous WebAudio timeline (small initial jitter buffer, e.g. 60-120 ms).

## Browser/client rules (important)
- Unlock/resume `AudioContext` on user gesture.
- Resample mic to 8k/16k mono PCM16 before sending.
- Use `AudioWorklet` for capture; batch 20-100 ms.
- Do not use `MediaRecorder` WebM/Opus blobs for input (server expects raw PCM16).
- Replace `partial_transcript` in place; commit on `final_transcript`.
- On `audio_start`, start decoder/player immediately; do not wait for `done`.
- On `done`, let queued audio finish then close player.
- On `error/no_speech/disconnect/cancel`, stop mic, close decoder, close socket/context.
- Never reuse a closed socket.

## Book/context / tool flow
If `context_from_client=true` and server asks (`final_transcript.context_requested=true`), send on same socket:
```json
{"type":"context","content":"Relevant excerpt or empty string"}
```
Send empty content immediately if no excerpt applies (default wait 1200 ms).

For tool-selected search, handle `tool_calls` on same socket and reply:
```json
{"role":"tool","tool_call_id":"...","content":"...","tool_choice":"none"}
```

## Quick local test
```bash
# health
curl -sS http://127.0.0.1:18000/health
curl -sS http://127.0.0.1:18000/v1/voice/status

# stt only (wav)
curl -sS -F "file=@sample.wav" -F "language=hi" http://127.0.0.1:18000/v1/audio/transcriptions
```

## Tuning knobs (server env)
- `STT_DEVICE=cuda` (recommended on this server)
- `MITHI_DEVICE=cuda`, Mithi workers = 2 (PM2/ecosystem)
- `TTS_OUTPUT_SR=16000`
- `OPUS_BITRATE=16000`
- `MAX_CONCURRENCY=10` (chat/LLM)

If network is very weak: use `input_sample_rate=8000` and keep Opus output. If quality needs a bit up: use 16k input (default) and keep Opus 16k.
