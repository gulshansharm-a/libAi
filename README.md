# Gemma 4B (4-bit) local API

Multi-user FastAPI server that loads a Gemma E4B model in **4-bit quantization** (bitsandbytes NF4) on GPU and exposes an OpenAI-style API with **function/tool calling** support.

> Note: "Gemma 4 E4B" is not an official public model name. This project defaults to `google/gemma-3n-E4B-it` (Gemma 3n E4B). You can switch to another Gemma 4B variant (e.g. `google/gemma-3-4b-it`) via `MODEL_ID`.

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
