# Book-aware demo (`?ai_id=...`)

Open the demo with a book id:

```
https://spbooks.zunoproperties.com/demo?token=<token>&ai_id=10-maths-b3cc9b
```

Known working ids: `10-maths-b3cc9b`, `10-maths-71fef1`.

The demo reads `ai_id` from the URL (the fixed `token` is auth only and is ignored for AI config).

## APIs implemented by this service

Both endpoints are public and CORS-enabled. They are called same-origin from `/demo`,
so they work on whichever domain hosts the demo.

### `GET /api/ai/settings?ai_id=<ai_id>`
Returns:

```json
{
  "ok": true,
  "ai_id": "10-maths-71fef1",
  "title": "Class 10 Maths",
  "status": "ready",
  "files": ["jemh103.pdf"],
  "settings": {
    "promptMode": "auto",
    "prompt": "...",
    "knowledge": "book",
    "outsideKnowledge": "medium",
    "replyLength": "short",
    "elaboration": "medium",
    "length": "medium",
    "chunkSize": 800,
    "overlap": 100,
    "topK": 4,
    "embedModel": "local-keyword-v1",
    "reranker": "none",
    "ocr": true
  },
  "systemPrompt": "..."
}
```

- `promptMode=manual` → the demo uses `settings.prompt` as the base system message.
- Otherwise it uses `systemPrompt`.
- `topK` is passed to search.
- `outsideKnowledge` controls how much general knowledge is allowed. Accepted values:
  `none`/`0`, `low`/`1-33`, `medium`/`34-66` (default), `high`/`67-100`/`true`.
- `replyLength` controls answer size: `short` (1-2 sentences), `medium` (one paragraph),
  `long` (detailed steps). Numeric values are also accepted.
- The demo appends all of these as explicit rules to the system prompt.
- No fixed `max_tokens` cap is sent; the prompt decides when to stop. If a caller
  explicitly sends `max_tokens`, that value is respected.

### `GET /api/ai/search?ai_id=<ai_id>&q=<query>&topK=<1-8>`
Returns:

```json
{
  "ok": true,
  "ai_id": "10-maths-71fef1",
  "query": "triangle",
  "count": 1,
  "results": [
    {"rank": 1, "file": "jemh103.pdf", "page": 5, "text": "..."}
  ]
}
```

- Missing `ai_id` or `q` → `400`.
- Unknown `ai_id` → `404`.

## Data source

The browser first calls the canonical public API at `https://spbooks.myepg.info`
(CORS-enabled, no token needed). If that host is unreachable from the browser, it
falls back to the same-origin APIs implemented here.

Local fallback data:

- `data/ai_settings.json` — registry of AI ids and their settings.
- `data/ai_index.json` — PDF text excerpts used by search.

`AI_API_UPSTREAM` in `.env` controls the backend fallback proxy; default:

```
AI_API_UPSTREAM=https://spbooks.myepg.info
```

If the upstream cannot be reached from the server, the local JSON files are used,
so the demo still works with known ids.

## Demo behaviour

- On load: `fetch('/api/ai/settings?ai_id=...')`, show title/status.
- Text chat: search is called before generation; excerpts are appended to the user turn
  and `systemPrompt`/`settings.prompt` is passed as the system message.
- Voice: the same system prompt is sent with the WS `start` message. The server adds a
  **voice-only** style instruction: modern spoken Hindi in Devanagari, natural
  Gen-Z/professional tone, light mixing of English words, no markdown, and spoken-style
  citations. Text chat does not receive this instruction.
- After `final_transcript`, the UI calls search and sends the excerpts as a `context`
  message before the server's 4s context window closes.
- Small talk and identity questions (for example "tum kon ho?") skip book search.
- If search returns `count=0`, the context says `No matching excerpt was provided.`
  The system prompt then decides: with `outsideKnowledge=none` the model must reply
  exactly `book me iska jawab nahi hai`; with `low/medium/high` it answers from general
  knowledge instead.
