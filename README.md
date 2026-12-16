# Gemma 3n E4B (4-bit) inference API

Multi-user FastAPI server that loads a Gemma E4B model in **4-bit quantization** (bitsandbytes NF4) on GPU and exposes an OpenAI-style API with **function/tool calling** support.

The default checkpoint is `google/gemma-3n-E4B-it` (Gemma 3n E4B). This is a text-only HTTP API, even though the underlying checkpoint can support multimodal inputs. See [RunPod deployment](RUNPOD.md) for GPU container setup.

## What this includes
- `app.py` — FastAPI server (`/v1/chat/completions`, `/v1/completions`, `/health`)
- `model_engine.py` — model loading (4-bit), prompt building, tool-call parsing, concurrency guard
- `download_model.py` — pre-download model to local `models/` folder
- `.env.example` — config

## 1) Setup

```powershell
cd D:\libai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` as needed. If the model is gated on Hugging Face, set `HF_TOKEN`.

## 2) Download the model (code provided; run manually)

```powershell
.\.venv\Scripts\Activate.ps1
python download_model.py
```

This downloads to `models/<model-id>/` (or `MODEL_DIR` from `.env`).

## 3) Run the API (uses GPU via `device_map=auto`)

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
# or: uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
```

**Important:** run with `--workers 1`. The model is loaded once per process; the server handles multiple users via an async concurrency semaphore (`MAX_CONCURRENCY`).

## 4) Test

Health:
```powershell
curl http://localhost:8000/health
```

Simple prompt:
```powershell
curl http://localhost:8000/v1/completions -H "Content-Type: application/json" -d "{\"prompt\":\"Hello, who are you?\",\"max_tokens\":128}"
```

## 5) Function / tool calling example

The API accepts OpenAI-style `tools` (name, description, parameters schema). When the model decides to call a tool, the response returns `finish_reason: "tool_calls"` with `tool_calls[]`.

```powershell
curl http://localhost:8000/v1/chat/completions ^
  -H "Content-Type: application/json" ^
  -d '{
    "model": "gemma-e4b",
    "messages": [{"role":"user","content":"What is the weather in Paris?"}],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get current weather for a city",
          "parameters": {
            "type": "object",
            "properties": {
              "city": {"type": "string", "description": "City name"},
              "unit": {"type": "string", "enum": ["celsius","fahrenheit"]}
            },
            "required": ["city"]
          }
        }
      }
    ],
    "tool_choice": "auto"
  }'
```

Example tool-call response (shape):
```json
{
  "choices": [{
    "finish_reason": "tool_calls",
    "message": {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call_xxx",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\",\"unit\":\"celsius\"}"}
      }]
    }
  }]
}
```

Then send the tool result back (OpenAI-style) to get the final answer:
```json
{
  "messages": [
    {"role":"user","content":"What is the weather in Paris?"},
    {"role":"assistant","content":null,"tool_calls":[{"id":"call_xxx","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
    {"role":"tool","tool_call_id":"call_xxx","name":"get_weather","content":"{\"temp_c\":18,\"condition\":\"cloudy\"}"}
  ],
  "tools": [ ...same tools... ]
}
```

## Multi-user notes
- Single process, single loaded model (GPU memory efficient).
- Concurrent requests are handled async; `MAX_CONCURRENCY` limits parallel in-flight generations to avoid GPU OOM.
- For real production, put behind a reverse proxy (nginx) and add auth/rate-limiting.

## Config knobs (`.env`)
- `MODEL_ID` / `MODEL_DIR` — which model to load (local dir preferred if present)
- `QUANT_MODE=4bit` — 4-bit NF4 quantization (set `8bit` or `none` to change)
- `MAX_CONCURRENCY` — parallel generations allowed
- `DEVICE_MAP=auto` — automatically places model on GPU


## Readiness and resource limits

- `GET /ping`: 204 while loading, 200 when loaded, 503 on initialization failure.
- `GET /health`: existing diagnostics plus a readiness boolean.
- Generation returns 503 until loading completes. Check worker logs on startup failure and restart after fixing configuration.
- Requests exceeding `MAX_CONTEXT_TOKENS` (input plus requested output, after the output cap) return HTTP 400. Output is capped by `MAX_NEW_TOKENS`. For long books use external retrieval and send the relevant excerpts.
- Default `MAX_CONCURRENCY=1` is intentionally conservative. This is not continuous batching. Streaming remains unsupported; `stream=true` returns HTTP 400.
- Environment variables supplied by the platform take priority over local .env. Keep tokens out of source control.
- See [RUNPOD.md](RUNPOD.md) for deployment and verification.
## WebSocket live chat (multi-user)

Endpoint: `ws://<host>:8000/ws/chat` (or `wss://...` behind TLS/proxy)

Client -> server (JSON per message):
```json
{
  "messages": [{"role":"user","content":"Hello"}],
  "tools": [],
  "max_tokens": 256,
  "temperature": 0.7,
  "top_p": 0.9
}
```

Server -> client events:
- `{"type":"start","id":"...","model":"..."}` 
- `{"type":"delta","content":"..."}` (live token chunks as generated)
- `{"type":"tool_calls","tool_calls":[...]}` (when tool call is requested)
- `{"type":"done","finish_reason":"stop|tool_calls","usage":{...}}`
- `{"type":"error","detail":"..."}`

Notes:
- Multiple users can connect at once (one WebSocket per user). GPU generation is serialized safely under a lock to avoid CUDA contention; requests are handled live per connection.
- When `tools` are provided, server uses the tool-call-safe path and returns a `tool_calls` event (with full args/params) so the client can execute the tool and send the tool result back as next `messages`.
- Existing HTTP `/v1/chat/completions` remains unchanged.
