# Deployment reference

See [README.md](README.md) for installation and [IMPLEMENTATION.md](IMPLEMENTATION.md) for the request contract and browser integration.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Application status and GPU information |
| `GET /v1/models` | Configured chat model |
| `POST /v1/chat/completions` | Chat JSON or SSE; supports function tools |
| `POST /v1/completions` | Single `prompt`, with `max_tokens`, `temperature` and `top_p`; returns JSON |
| `POST /v1/speech-to-speech` | Multipart recording to streamed audio, or a JSON tool call |
| `POST /v1/speech-to-speech/json` | Same speech API with base64 input |
| `WS /v1/speech-to-speech/live` | Live PCM16 input, partial transcripts, and streamed audio output |
| `GET /v1/voice/status` | Configured voice backends and whether STT is loaded |
| `GET /docs` | Interactive OpenAPI docs |
| `GET /demo` | Browser streaming demo |

`/health` does not probe the inference backends. `/v1/voice/status` reports TTS configuration, not readiness. Check `/health` directly on each llama-server when debugging deployment.

## Vast.ai setup

The app binds to `127.0.0.1:18000`, Qwen to `127.0.0.1:18001`, and Maya2 to `127.0.0.1:18002`. The Vast Caddy edge exposes the app via the portal's authenticated route. For external calls, use the instance's current portal URL and its bearer token. The Cloudflare quick-tunnel entry is optional and can be unavailable while provisioning is rate-limited.

| Supervisor program | Configuration | Log |
|---|---|---|
| `libai` | `/opt/supervisor-scripts/libai.sh` | `/var/log/portal/libai.log` |
| `libai-llama` | `/opt/supervisor-scripts/libai-llama.sh` | `/var/log/portal/libai-llama.log` |
| `libai-tts` | `/opt/supervisor-scripts/libai-tts.sh` | `/var/log/portal/libai-tts.log` |

Qwen uses `--parallel 10`; Maya2 uses `--parallel 4`. Keep one FastAPI worker so there is one resident STT model. `STT_INTRA_THREADS` controls the CPU thread count for each ONNX session; the default is 4.

## Qwen on RTX 3060

With 10 simultaneous short text requests, all 10 completed in 1.48 s at 151 completion tokens/s aggregate, with 574 ms average estimated LLM TTFT. A separate 10-request speech run with 4 TTS slots completed all 10 in 23.0 s; first audio arrived in 5.6–19.3 s (13.3 s average). Total GPU memory peaked at 10,386 MiB during that speech run.

## Historical Gemma measurements

These historical tests used Gemma before the switch to Qwen. Timing varies with the length of the prompt, recording and generated response.

| Workload | Result |
|---|---|
| 10 concurrent text requests | 1.16 s batch wall time, 203 completion tokens/s aggregate, 80 ms average estimated LLM TTFT |
| One speech-to-speech request | 3.39 s total; 239 ms STT; 553 ms LLM |
| 10 concurrent speech requests, 4 TTS slots | 10/10 succeeded; first audio 3.1–18.1 s; batch completed in 20.8 s; 15.8 s average request time |
| GPU memory during 10-request speech test | 7,722–7,758 MiB sampled |

The API sends TTS chunks as they become available. A queued request can still wait for an active slot, and generation can fall behind playback speed under load. Use end-to-end time to first audio, rather than LLM first-token time, to measure voice responsiveness.
