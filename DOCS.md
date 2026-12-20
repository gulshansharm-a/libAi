# Reference

## Public routes

The instance's public portal is protected by an auth token. Caddy also forwards `/openapi.json`, `/docs`, and `/redoc` to the API.

Example:

```bash
curl -fsS 'https://HOST/health?token=...'
curl -N -X POST 'https://HOST/v1/chat/completions?token=...' \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"stream":true}'
```

## Endpoints

| Method and path | Notes |
|---|---|
| `GET /health` | Model/config status; does not probe llama.cpp |
| `POST /v1/chat/completions` | `stream: true` returns SSE |
| `POST /v1/completions` | Plain prompt completion |
| `GET /v1/models` | Advertised model ID |
| `GET /demo` | Browser demo |

`/health` does not probe the inference backend. Check `/health` directly on the llama.cpp backend when debugging deployment.

## Services

| Program | Startup script | Log |
|---|---|---|
| `libai-llama` | `/opt/supervisor-scripts/libai-llama.sh` | `/var/log/portal/libai-llama.log` |
| `libai` | `/opt/supervisor-scripts/libai.sh` | `/var/log/portal/libai.log` |

Qwen uses `--parallel 10`. Keep one public FastAPI worker.

## RTX 3060 measurements

| Test | Result |
|---|---|
| Model load (Qwen 3.5 4B Q4, Q8 KV cache) | 3,898 MiB VRAM |
| One short chat request | ~0.9s first-token class latency under light load |
| 10 concurrent short text requests | All completed successfully; aggregate throughput depends on prompt/output size |

Use end-to-end latency and `/var/log/portal/libai.log` when measuring production behavior.
