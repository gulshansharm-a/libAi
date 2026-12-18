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

`/health` does not probe the inference backends. `/v1/voice/status` reports TTS configuration, not readiness. Check `/health` directly on the Qwen and Mithi backends when debugging deployment.

## Vast.ai setup

The app binds to `127.0.0.1:18000`, Qwen to `127.0.0.1:18001`, and Mithi to `127.0.0.1:18002`. The Vast Caddy edge exposes the app via the portal's authenticated direct IP and mapped port. Use that address with its bearer token. The libAi Cloudflare quick tunnel and retry service are disabled on this deployment.

| Supervisor program | Configuration | Log |
|---|---|---|
| `libai` | `/opt/supervisor-scripts/libai.sh` | `/var/log/portal/libai.log` |
| `libai-llama` | `/opt/supervisor-scripts/libai-llama.sh` | `/var/log/portal/libai-llama.log` |
| `libai-tts` | `/opt/supervisor-scripts/libai-tts.sh` | `/var/log/portal/libai-tts.log` |

Qwen uses `--parallel 10`; Mithi uses four Uvicorn workers with one resident model copy and one synthesis at a time per worker. Keep one public FastAPI worker so there is one resident STT model. On the deployed RTX 3060, IndicConformer CTC uses the CUDA execution provider (`STT_DEVICE=cuda`); lightweight ONNX shape operations can still run on CPU. The speech engine runs a startup inference before accepting requests. `/v1/voice/status` reports the configured `stt_device` and loaded state.

## Mithi vs Maya2 TTS on RTX 3060

Same Hindi text, Ahana voice, and four active workers or slots. Times below are measured at the TTS HTTP backend, without STT or the LLM.

| Requests | Metric | Maya2 | Mithi |
|---|---|---:|---:|
| 10, short sentence | Average first audio | 3.04 s | 1.17 s |
| 10, short sentence | All requests complete | 5.20 s | 1.85 s |
| 10, longer sentence | Average first audio | 5.78 s | 3.37 s |
| 10, longer sentence | All requests complete | 13.24 s | 5.23 s |
| 1, longer sentence | First audio | 0.39 s | 1.04 s |
| 1, longer sentence | Complete audio | 1.53 s | 1.04 s |

Maya2 emits audio during sentence synthesis; Mithi emits the complete synthesized piece, so Mithi can finish sooner while starting later on a single long sentence. The generated audio lengths differed between models.

In a separate end-to-end test, all 10 Hindi speech-to-speech requests completed. First audio averaged 5.37 s (range 3.74–7.71 s), the batch completed in 12.21 s, and total GPU memory peaked at 8,849 MiB. This includes STT and Qwen.

The later audio continuity test used one user and a Hindi response beginning with a brief greeting followed by a long sentence. Simulated playback from HTTP chunk arrival previously ran out for about 2.2 s. With short openers grouped, long phrases split, and one piece prefetched, none of the four repeat runs ran out of incoming audio. First audio arrived in 1.75–2.06 s on that long response; a separate short-reply smoke test reached first audio in 0.90 s.

In a short-reply test on the same clip, moving IndicConformer to CUDA and removing the Python LLM batching queue reduced average STT time from 230 to 41–51 ms on single-user HTTP requests, and from 1.31 s to 241 ms with 10 concurrent requests. With the final Q8 KV-cache configuration, first audio was 0.82–1.05 s for one HTTP request and averaged 3.47 s for 10 requests (previously 4.39 s). Direct WebSocket first audio took 0.93 s after explicit stop, or 1.60 s from the last input frame with idle stop. A tool-call test took 1.98 s including 352 ms waiting for the client tool result. A 28.8 s recording also completed transcription and streamed a reply with all workers resident.

## Qwen on RTX 3060

With 10 simultaneous short text requests, all 10 completed in 1.48 s at 151 completion tokens/s aggregate, with 574 ms average estimated LLM TTFT. Before Mithi, a separate 10-request speech run with 4 Maya2 slots completed all 10 in 23.0 s; first audio arrived in 5.6–19.3 s (13.3 s average). Total GPU memory peaked at 10,386 MiB during that speech run.

## Historical Gemma measurements

These historical tests used Gemma before the switch to Qwen. Timing varies with the length of the prompt, recording and generated response.

| Workload | Result |
|---|---|
| 10 concurrent text requests | 1.16 s batch wall time, 203 completion tokens/s aggregate, 80 ms average estimated LLM TTFT |
| One speech-to-speech request | 3.39 s total; 239 ms STT; 553 ms LLM |
| 10 concurrent speech requests, 4 TTS slots | 10/10 succeeded; first audio 3.1–18.1 s; batch completed in 20.8 s; 15.8 s average request time |
| GPU memory during 10-request speech test | 7,722–7,758 MiB sampled |

The API sends TTS chunks as they become available. A queued request can still wait for an active slot, and generation can fall behind playback speed under load. Use end-to-end time to first audio, rather than LLM first-token time, to measure voice responsiveness.
