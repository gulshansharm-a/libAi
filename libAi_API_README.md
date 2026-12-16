# libAi — API Integration Guide

**Deployment:** RunPod Serverless Load Balancer  
**Model:** google/gemma-3n-E4B-it (4-bit)  
**API version documented:** Git commit `4db16904a15597b943926ab067c345052a247890`  
**Verified benchmark date:** 16 December 2026

## 1. URLs

| Method | URL |
|---|---|
| WebSocket (recommended for streaming) | wss://zdithtzu4nxfg5.api.runpod.ai/ws/chat |
| REST base | https://zdithtzu4nxfg5.api.runpod.ai |
| POST chat | https://zdithtzu4nxfg5.api.runpod.ai/v1/chat/completions |
| POST simple completion | https://zdithtzu4nxfg5.api.runpod.ai/v1/completions |
| GET models | https://zdithtzu4nxfg5.api.runpod.ai/v1/models |
| GET health | https://zdithtzu4nxfg5.api.runpod.ai/health |
| GET readiness | https://zdithtzu4nxfg5.api.runpod.ai/ping |
| GET Swagger UI | https://zdithtzu4nxfg5.api.runpod.ai/docs |
| GET OpenAPI schema | https://zdithtzu4nxfg5.api.runpod.ai/openapi.json |
| POST single-user benchmark | https://zdithtzu4nxfg5.api.runpod.ai/v1/diagnostics/ws |
| POST 10-user benchmark | https://zdithtzu4nxfg5.api.runpod.ai/v1/diagnostics/ws-load |

The endpoint is a Load Balancer, not a queue endpoint. Do not add /run or /runsync.
Swagger documents HTTP routes, not the WebSocket protocol; use this guide for WebSockets.

## 2. Authentication

Create/use a RunPod API key in the RunPod console:
https://console.runpod.io/user/credentials

Store it as an environment variable on your backend:
```bash
export RUNPOD_API_KEY="YOUR_RUNPOD_API_KEY"
```

Send `Authorization: Bearer YOUR_RUNPOD_API_KEY` on HTTP requests and the WebSocket upgrade.
An HF token is for model download, not API authentication. Never put either secret in the
frontend, a mobile app, a public repository or a URL. A browser's native WebSocket constructor
cannot set an Authorization header; connect through your authenticated backend relay instead.
The worker-loopback WebSocket was tested; public authenticated WSS ingress is not independently
verified by that test. Run the client below to verify your public connection.

## 3. WebSocket protocol

Use one connection per active user. Send JSON text frames; receive JSON text frames.
Keep the connection open across multiple turns. Each socket processes one turn at a time;
separate sockets can generate together. Do not send a second chat on the same socket until
the first has produced done or error.

### Initialize session (once after every new connection)

```json
{
  "type": "init",
  "system_prompt": "You are a helpful book assistant. Use the provided sources and say when evidence is insufficient.",
  "max_tokens": 128,
  "temperature": 0.3,
  "top_p": 0.9,
  "tools": [],
  "tool_choice": "auto"
}
```

Wait for `initialized`. Example acknowledgement shape (limits/settings reflect the live worker):
```json
{
  "type": "initialized",
  "model": "google/gemma-3n-E4B-it",
  "settings": {
    "system_prompt": "You are a helpful book assistant.",
    "max_tokens": 128,
    "temperature": 0.3,
    "top_p": 0.9,
    "tools": [],
    "tool_choice": "auto"
  },
  "limits": {"max_tokens": 512, "max_context_tokens": 4096}
}
```

The example limits are source defaults, not a guarantee of the deployed environment.
Use the actual limits returned by initialized/configured. The system prompt is supplied by your
application; there is no application-specific hardcoded prompt. `prompt` is an alias for
`system_prompt`. An explicit system message in the turn takes precedence over the session prompt.

### Send a chat

```json
{"type":"chat","message":"Explain photosynthesis in simple words."}
```

For follow-up questions or PDF retrieval, provide the relevant history yourself:
```json
{
  "type": "chat",
  "messages": [
    {"role": "user", "content": "Explain photosynthesis."},
    {"role": "assistant", "content": "Plants use light to make food."},
    {"role": "user", "content": "Where does this happen inside a plant cell?"}
  ]
}
```

The connection stores configuration, not conversation history. Save history in your backend.
Legacy requests with messages and no type are also supported. Optional generation settings
on a chat frame override that turn only and do not change session defaults.

### Receive events

Illustrative sequence:
```json
{"type":"start","id":"chatcmpl-example","model":"google/gemma-3n-E4B-it"}
{"type":"delta","content":"Plants ","first_delta_ms":576.0}
{"type":"delta","content":"use sunlight."}
{"type":"done","finish_reason":"stop","usage":{"prompt_tokens":null,"completion_tokens":null,"total_tokens":null},"text":"Plants use sunlight.","first_delta_ms":576.0,"total_ms":1800.0}
```

- start: request accepted for generation; not the first token.
- delta: append content immediately. Chunks may contain partial words or multiple tokens.
- done: generation finished; text is the full response for normal streaming. Do not append it twice.
- error: request failed; detail contains the reason. Do not wait for a done after error.
- tool_calls: execute authorized functions in your backend, then send results.
- Streaming usage counts are currently null; first_delta_ms and total_ms are worker-side timing.

### Change session settings without reconnecting

```json
{"type":"configure","max_tokens":256,"temperature":0.5}
```
Wait for `configured`. Omitted keys retain prior values. Set system_prompt to null to clear it.
Allowed temperature: 0–2; top_p: 0–1; max_tokens: positive integer up to the live server cap.

### Heartbeat

```json
{"type":"ping"}
```
Server: `{"type":"pong"}`.

Send application heartbeats while idle (for example every 30 seconds); this is not a
guarantee that the platform will keep an idle connection alive indefinitely. During generation
the socket handler may not process a new application heartbeat until the turn finishes.
Handle disconnects with exponential backoff, reconnect, reinitialize and restore history.
Close connections when no longer needed to avoid unnecessary GPU usage.
The previous deployment setting targeted a 180-second worker idle timeout.
Platform lifecycle and billing may differ from socket lifetime; a warm worker is not guaranteed.

## 4. Complete Node.js WebSocket client (backend)

Requires Node.js 18+.
```bash
npm install ws
export RUNPOD_API_KEY="YOUR_RUNPOD_API_KEY"
node libai-client.mjs
```

Save as libai-client.mjs:
```javascript
import WebSocket from "ws";

const key = process.env.RUNPOD_API_KEY;
if (!key) throw new Error("Set RUNPOD_API_KEY");

const ws = new WebSocket("wss://zdithtzu4nxfg5.api.runpod.ai/ws/chat", {
  headers: { Authorization: `Bearer ${key}` },
  handshakeTimeout: 120000
});

let sentAt;
let first = true;
const deadline = setTimeout(() => {
  console.error("Request timed out");
  ws.terminate();
}, 180000);

ws.on("open", () => {
  ws.send(JSON.stringify({
    type: "init",
    system_prompt: "You are a helpful educational assistant.",
    max_tokens: 128,
    temperature: 0.3,
    top_p: 0.9
  }));
});

ws.on("message", raw => {
  const event = JSON.parse(raw.toString());
  switch (event.type) {
    case "initialized":
      console.log("Session ready:", event.limits);
      sentAt = performance.now();
      ws.send(JSON.stringify({
        type: "chat",
        message: "Explain photosynthesis in simple words."
      }));
      break;
    case "delta":
      if (first && event.content) {
        first = false;
        console.log("Client first chunk (ms):", (performance.now() - sentAt).toFixed(2));
      }
      process.stdout.write(event.content ?? "");
      break;
    case "done":
      console.log("\nFinished:", {
        firstDeltaMs: event.first_delta_ms,
        totalMs: event.total_ms,
        clientTotalMs: performance.now() - sentAt
      });
      ws.close(1000, "finished");
      break;
    case "error":
      console.error("API error:", event.detail);
      ws.close();
      break;
    case "tool_calls":
      console.log("Tool calls:", event.tool_calls);
      break;
    case "start":
    case "pong":
      break;
  }
});
ws.on("unexpected-response", (_request, response) => {
  console.error("Upgrade rejected:", response.statusCode);
  response.resume();
  ws.terminate();
});
ws.on("error", error => { console.error(error.message); clearTimeout(deadline); });
ws.on("close", () => clearTimeout(deadline));
```

For a production relay, maintain one persistent upstream socket per active user, authenticate
your client, validate quotas, forward streaming events, and release the socket on disconnect.
This minimal example closes after one answer.

## 5. REST (non-streaming)

```bash
curl --max-time 180 https://zdithtzu4nxfg5.api.runpod.ai/v1/chat/completions \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model":"google/gemma-3n-E4B-it",
    "messages":[
      {"role":"system","content":"You are a helpful tutor."},
      {"role":"user","content":"Explain gravity in one paragraph."}
    ],
    "max_tokens":128,
    "temperature":0.3,
    "top_p":0.9,
    "stream":false
  }'
```

Read `choices[0].message.content`, `choices[0].finish_reason` and `usage`.
The model field is a label, not a runtime model selector.
REST stream=true is not implemented (HTTP 400); use the WebSocket for streaming.

### Python REST client

```python
import os
import requests

base = "https://zdithtzu4nxfg5.api.runpod.ai"
response = requests.post(
    base + "/v1/chat/completions",
    headers={"Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"]},
    json={
        "model": "google/gemma-3n-E4B-it",
        "messages": [{"role": "user", "content": "Explain gravity."}],
        "max_tokens": 128,
        "stream": False,
    },
    timeout=180,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

Install requests with `pip install requests`.

### Simple completion

```bash
curl https://zdithtzu4nxfg5.api.runpod.ai/v1/completions \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"What is a cell?","max_tokens":128,"temperature":0.3}'
```
Read `choices[0].text`.

## 6. Function / tool calling

Configure tools in init/configure or specify tools in a chat request or REST chat request:
```json
{
  "type":"configure",
  "tools":[
    {
      "type":"function",
      "function":{
        "name":"search_book",
        "description":"Find relevant passages in a book",
        "parameters":{
          "type":"object",
          "properties":{"query":{"type":"string"}},
          "required":["query"]
        }
      }
    }
  ],
  "tool_choice":"auto"
}
```

When a tool is requested, the socket emits tool_calls followed by done with
finish_reason "tool_calls". Each call has id, type "function", and function.name and
function.arguments (JSON-encoded string). REST returns calls in choices[0].message.tool_calls.
Validate arguments against the schema, authorize the action, execute the function yourself,
and send a new messages array containing the user message, assistant tool_calls, and tool
result (role "tool", matching tool_call_id, name and content). Tool calls are model-generated,
not guaranteed; the server does not execute them. Providing nonempty tools selects the
non-streaming tool-safe generation path, so true token streaming is not guaranteed there.
Use tools: [] or tool_choice: "none" for normal streaming.

## 7. PDF and book Q&A

The running API is text-only; there is no PDF upload route or built-in document parsing/search.
Recommended architecture: extract text/OCR upstream, split and index passages with page metadata,
retrieve relevant passages per question, then send the selected excerpts with page labels.
Instruct the model to use those excerpts and cite page numbers, and validate citations yourself.
Avoid sending the whole book as a single prompt. Track prompt + output tokens, including history
and system instructions, within the context cap returned by init.

## 8. Tested concurrency and performance

Actual warm RunPod GPU, one worker, 10 simultaneously dispatched worker-loopback WebSockets,
32 maximum output tokens per user, identical short prompt, temperature 0:
- First visible chunk: 575.43–576.26 ms (average approximately 576 ms).
- Difference between fastest and slowest: 0.83 ms.
- All 10 responses completed in 5.74 s; HTTP diagnostic elapsed 7.7 s.
- All 10 completed successfully and returned 27 chunks each.
- Previous serial engine: user 10 waited about 34.59 s for first chunk.
- Cold health check after rollout: 52.2 s.

The optimized engine collects requests into GPU microbatches; it is not continuous batching.
Source defaults: up to 10 streaming requests per batch, 40 ms collection window,
8192 aggregate padded token budget; actual environment can override these.
Long prompts and differing arrival times can split batches and increase queueing.
20 concurrent users, long PDF prompts, mixed-length prompts and public network WSS latency
have not been load tested. Do not treat these results as an SLA.

To repeat the bounded internal benchmark (consumes GPU time):
```bash
curl --max-time 180 -X POST https://zdithtzu4nxfg5.api.runpod.ai/v1/diagnostics/ws-load \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" -d '{}'
```
The returned scope is worker_loopback_ws. Test actual public clients separately.

## 9. Errors and readiness

- /ping: 204 while loading, 200 ready, 503 initialization failed.
- /health: inspect ready, model, gpu_available and gpu_name.
- 400: invalid generation request, context exceeded, or unsupported REST streaming.
- 401/403: check RunPod API key and endpoint access.
- 422: invalid REST request schema.
- 429: benchmark already running (or capacity/rate limiting at ingress).
- 503: worker not ready or unavailable.
- 500/502/504: generation/diagnostic/timeout failure; check RunPod logs.
- Socket error event: inspect detail, correct request, and retry only when safe.
- Use a generous startup/handshake timeout and bounded retry with backoff. In production,
  surface a loading state and avoid retrying an already successful request.

## 10. References

- API source: https://github.com/gulshansharm-a/libAi/blob/4db16904a15597b943926ab067c345052a247890/app.py
- Engine: https://github.com/gulshansharm-a/libAi/blob/4db16904a15597b943926ab067c345052a247890/model_engine.py
- Deployment PR: https://github.com/gulshansharm-a/libAi/pull/1
- RunPod WebSocket guidance: https://github.com/runpod/runpod-plugins-official/blob/main/plugins/runpod/skills/runpod/golden-paths/17-serverless-websocket.md

This guide is a standalone integration handoff. No deployment settings or Git branches were
modified to produce it.
