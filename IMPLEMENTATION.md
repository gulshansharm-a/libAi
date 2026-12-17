# Implement chat and speech-to-speech

Both endpoints take LLM settings **per request**. Settings do not change the loaded Qwen model or affect other callers. Chat accepts `model` for client compatibility; the response identifies the model actually serving the request.

| Control | Chat JSON | Voice JSON | Voice multipart |
|---|---|---|---|
| System instruction, history, prompt | `system`, `messages`, `prompt` | Same fields | Inside JSON string `llm_options`; legacy `system` form field still accepted |
| Generation settings | Top-level fields below | Same fields | Inside `llm_options`; legacy `max_tokens` form field still accepted |
| Function tools | `tools`, `tool_choice` | Same fields | Inside `llm_options` |
| Audio input and format | — | `audio_b64`, `lang`, `voice`, `response_format` | `audio` file and form fields `lang`, `voice`, `response_format` |

Chat accepts `messages`, a `prompt`, or both. `prompt` adds a user turn after the history. Voice runs STT first. `{transcript}` in the voice prompt inserts the transcript in place; otherwise the transcript is appended to the prompt. With no voice prompt, the transcript becomes the user turn. When the history ends with a tool result and `prompt` is omitted, the model continues from that tool result instead. Supply the full recording again on that follow-up.

### Generation settings

| Fields | Use |
|---|---|
| `max_tokens` | Output token cap: chat 1–4096 (default 512); speech 1–512 (default 96) |
| `temperature`, `top_p`, `top_k`, `min_p`, `typical_p` | Sampling controls; temperature and top-p default to 0.7 and 0.9; temperature 0 selects greedy generation |
| `seed`, `stop`, `logit_bias` | Seed (`-1` for random), stop string/list, token ID → logit adjustment |
| `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty` | Repetition and frequency controls |
| `dynatemp_range`, `dynatemp_exponent`, `xtc_probability`, `xtc_threshold` | Dynamic temperature and XTC |
| `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers` | DRY repetition controls |
| `mirostat`, `mirostat_tau`, `mirostat_eta`, `samplers` | Mirostat mode and sampler ordering (backend-dependent; use names from the LLM backend's `/props`) |

Omitted optional sampler settings use the LLM backend defaults. Unsupported request fields or invalid values produce `422`. For multipart, `llm_options` must be a JSON object, and values in it take precedence over duplicate form fields. `response_format` on speech selects **audio** (`pcm16`, `pcm`, `wav`).

## Streaming chat

```bash
curl -fsSN http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"system":"Speak simply.","prompt":"Explain rain.","max_tokens":80,"temperature":0.4,"top_k":30,"seed":42,"stream":true}'
```

Use `fetch` with `POST` in the browser. Incrementally decode UTF-8 and keep incomplete SSE events between reads. Append `choices[0].delta.content`; inspect `delta.tool_calls` if tools were supplied. Check `error` events and stop on `data: [DONE]`. With `stream: false`, read the regular JSON response instead. When using a proxy bearer token, send `Authorization: Bearer <token>`; never hard-code it into the frontend.

## Streaming speech

```bash
curl -fsSN http://127.0.0.1:18000/v1/speech-to-speech \
  -F 'audio=@question.wav' -F 'lang=hi' -F 'voice=Ahana' \
  -F 'llm_options={"system":"Reply in one short Hindi sentence.","prompt":"Answer this: {transcript}","temperature":0.3,"max_tokens":64,"top_k":20,"seed":42}' \
  -o answer.pcm16
```

For JSON instead, `POST /v1/speech-to-speech/json` with `{"audio_b64":"<complete file as base64>","lang":"hi","temperature":0.3,"max_tokens":64}`.

Default output is signed 16-bit little-endian mono PCM, 24 kHz. A browser can read `response.body`, preserve partial samples between reads, and queue decoded buffers in an `AudioContext`. Check the response `Content-Type` first: a tool request returns JSON, not audio. `X-Transcript` and `X-Assistant-Text` on audio responses are percent-encoded. Open [`/demo`](http://127.0.0.1:18000/demo) to use the complete [browser implementation](web/index.html). It streams PCM playback, displays tool calls, and supports cancellation.

## Function and tool calling

Send the same tool definition to chat or speech:

```json
{
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Look up current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }
  ],
  "tool_choice": "auto"
}
```

`auto` lets the model decide; `none` disables tool calls; `required` requests a call; `{"type":"function","function":{"name":"get_weather"}}` requests one named function. Required/named calls can fail if the model does not return a valid call. In JSON mode that is HTTP 502; for an SSE request an error event is emitted.

1. **Chat JSON:** Read `choices[0].message.tool_calls`. **Chat SSE:** Read `choices[0].delta.tool_calls` and `finish_reason: "tool_calls"`. Tool-enabled chat buffers this model turn to distinguish tool JSON from text; plain chat streams generation incrementally.
2. **Speech:** A tool turn returns `application/json` with `finish_reason`, `transcript`, `message.tool_calls`, and `usage`. Maya2 streams audio on spoken turns.
3. Your application checks the tool name and validates its JSON-string `function.arguments`, then runs its registered implementation. libAi does not execute functions.
4. Send the original user message (the `transcript` for voice), the returned assistant `message`, and `{"role":"tool","tool_call_id":"<id from call>","content":"<tool result>"}` in `messages` of the follow-up. Use `tool_choice: "none"` to request a final answer instead of another call. For speech, submit the complete audio again with that history and omit `prompt`.
