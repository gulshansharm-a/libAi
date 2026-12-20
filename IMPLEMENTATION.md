# Implement chat

Chat endpoints take LLM settings **per request**. Settings do not affect other callers. Chat accepts `model` for client compatibility; the response identifies the model actually serving the request.

Chat accepts `messages`, a `prompt`, or both. `prompt` adds a user turn after the history.

## Generation settings

| Fields | Use |
|---|---|
| `max_tokens` | Optional output token cap. Omit it to let the prompt/model decide the length. |
| `temperature`, `top_p`, `top_k`, `min_p`, `typical_p` | Sampling controls; temperature and top-p default to 0.7 and 0.9; temperature 0 selects greedy generation |
| `seed`, `stop`, `logit_bias` | Seed (`-1` for random), stop string/list, token ID → logit adjustment |
| `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty` | Repetition and frequency controls |
| `dynatemp_range`, `dynatemp_exponent`, `xtc_probability`, `xtc_threshold` | Dynamic temperature and XTC |
| `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers` | DRY repetition controls |
| `mirostat`, `mirostat_tau`, `mirostat_eta`, `samplers` | Mirostat mode and sampler ordering (backend-dependent; use names from the LLM backend's `/props`) |

Omitted optional sampler settings use the LLM backend defaults. Unsupported request fields or invalid values produce `422`.

## Streaming chat

```bash
curl -fsSN http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"system":"Speak simply.","prompt":"Explain rain.","max_tokens":80,"temperature":0.4,"top_k":30,"seed":42,"stream":true}'
```

Use `fetch` with `POST` in the browser. Incrementally decode UTF-8 and keep incomplete SSE events between reads. Append `choices[0].delta.content`; inspect `delta.tool_calls` if tools were supplied. Check `error` events and stop on `data: [DONE]`. With `stream: false`, read the regular JSON response instead. When using a proxy bearer token, send `Authorization: Bearer <token>`; never hard-code it into the frontend.

Open [`/demo`](http://127.0.0.1:18000/demo) to use the complete [browser implementation](web/index.html).

## Function / tool calls

Send OpenAI-compatible `tools` (`type: "function"`) and `tool_choice` (`"auto"`, `"none"`, `"required"`, or a named function). Qwen can return one or more `tool_calls`; replies that include tool calls do not include spoken answer text. When the model emits several calls in the same completion, they are returned together but are not necessarily independent or safely executable in parallel.

**Stateless pattern:** on each round, send the system message (if any), the current user question, and any tool-call/result messages from earlier rounds of that same question. Do not resend older already-answered user questions. Send all tool results from the previous round before asking Qwen to continue.

```json
{
  "max_tokens": 256,
  "tool_choice": "required",
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get weather for a city.",
        "parameters": {
          "type": "object",
          "properties": { "city": { "type": "string" } },
          "required": ["city"]
        }
      }
    }
  ],
  "messages": [
    { "role": "user", "content": "Weather in Delhi?" }
  ]
}
```

```js
const tools = [{
  type: "function",
  function: {
    name: "get_weather",
    description: "Get weather for a city.",
    parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
  },
}];

const messages = [{ role: "user", content: "Weather in Delhi?" }];
const first = await fetch("/v1/chat/completions", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ messages, tools, tool_choice: "auto", max_tokens: 256 }),
}).then((r) => r.json());

const call = first.choices[0].message.tool_calls?.[0];
if (call) {
  const result = JSON.stringify(await getWeather(JSON.parse(call.function.arguments)));
  messages.push(first.choices[0].message, { role: "tool", tool_call_id: call.id, content: result });
  const answer = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ messages, tools, max_tokens: 256 }),
  }).then((r) => r.json());
}
```
