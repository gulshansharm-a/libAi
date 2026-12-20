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
| `max_tokens` | Output token cap: chat 1–4096 (default 512); speech 1–512 (default 96) on turns with tools disabled |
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

Default output is signed 16-bit little-endian mono PCM, 24 kHz. Once STT completes, Qwen streams text to the application, which starts Mithi on the first speakable sentence or phrase. Long sentences are split at clauses or word boundaries, and very short openers are grouped with the next phrase so playback does not run out before the next audio arrives. Up to two pieces are synthesized ahead, then delivered in order in the same response. WAV uses a single header for the entire stream.

Mithi supports `hi`, `en`, `bn`, `gu`, `kn`, `ml`, `mr`, `or`, `pa`, `ta`, and `te`. Voices are Ahana (default), Satvik, Anirban, Nakul, Vasant, Siddhant, Charvi, Vaidehi, Malini, and Jahnavi; voice names are case-insensitive.

A browser can read `response.body`, preserve partial samples between reads, and queue decoded buffers in an `AudioContext`. Schedule buffers on one playback timeline; leave a small initial buffer (the demo uses 200 ms). Check the response `Content-Type` first: a tool request returns JSON, not audio. `X-Transcript` and `X-Assistant-Text` on audio responses are percent-encoded. When `X-Assistant-Text-Partial` is `true`, `X-Assistant-Text` contains the first spoken segment and `X-Llm-Ms` measures time to that segment. Open [`/demo`](http://127.0.0.1:18000/demo) to use the complete [browser implementation](web/index.html). It streams PCM playback, displays tool calls, and supports cancellation.

## Live audio input over WebSocket

See [Live voice integration: Ahana](VOICE_IMPLEMENTATION.md) for the relay flow, browser playback example and latency checks.

Connect to `ws://127.0.0.1:18000/v1/speech-to-speech/live`. For the external portal, use the public app host with `ws://` or `wss://` matching the portal scheme. Browser WebSockets can authenticate with the Vast portal's existing session cookie; clients such as Python can send the bearer header during the upgrade.

1. Send `{"type":"start","options":{"lang":"hi","voice":"Ahana","temperature":0.4,"max_tokens":96}}`. `options` uses the same fields as the voice JSON API, excluding `audio_b64`. Wait for `ready`.
2. Send **raw signed 16-bit little-endian PCM, 16 kHz mono**, as binary messages. Strip any WAV headers and resample first if needed. Use 20–100 ms of audio per message (640–3,200 bytes). The server accepts up to 30 seconds per connection.
3. Read `partial_transcript` text events while sending. IndicConformer re-decodes the accumulated audio as new audio arrives, approximately once per additional second of audio when the previous pass has finished. Each partial replaces the previous partial.
4. Flush the final microphone packet and immediately send `{"type":"stop"}`. Keep the connection open for the response. If input packets stop arriving, the server ends the turn after `idle_timeout_ms` (300–5000, default 800). Silent PCM counts as input; JSON `ping` messages do not extend the deadline.
5. Read `final_transcript`, then `audio_start` (output format, sample rate, first spoken segment and timing), then binary audio and `done`. Silence or an empty recording produces `no_speech` and `done` with `reason: "no_speech"`; open a new turn when the user tries again. PCM messages can contain partial speech segments. If Qwen requests a function, the server sends `tool_calls` and waits for results on **the same socket** before continuing. On failure the server sends `error`. One connection handles one recording and its tool-call rounds.

### Browser UI integration

Serve the UI and WebSocket through an HTTPS origin in production. Microphone capture with `getUserMedia()` requires a secure context (localhost also works), and an HTTPS page cannot open an insecure `ws://` connection. A same-origin proxy lets the browser use its existing auth cookie. Browsers cannot set an `Authorization` header on `new WebSocket()`.

Use an `AudioWorklet` to collect microphone samples into 20–100 ms batches. Downmix to mono and resample to 16 kHz before encoding. `MediaRecorder` usually produces compressed WebM/Opus, which this endpoint does not accept. The transport example below expects batches of normalized mono `Float32Array` samples **already at 16 kHz**:

```js
function openLiveSpeech({ onEvent, onAudio, options = {} }) {
  const url = new URL("/v1/speech-to-speech/live", location.href);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";
  let recording = false;
  ws.onopen = () => {
    ws.send(JSON.stringify({ type: "start", options: {
      lang: "hi", voice: "Ahana", response_format: "pcm16", ...options,
    } }));
  };
  ws.onmessage = ({ data }) => {
    if (typeof data !== "string") return onAudio(data);
    const event = JSON.parse(data);
    if (event.type === "ready") recording = true;
    if (["final_transcript", "done", "error"].includes(event.type)) recording = false;
    onEvent(event);
  };
  return {
    sendSamples(samples) {
      if (!recording || ws.readyState !== WebSocket.OPEN) return;
      const bytes = new ArrayBuffer(samples.length * 2);
      const view = new DataView(bytes);
      for (let i = 0; i < samples.length; i++) {
        const sample = Math.max(-1, Math.min(1, samples[i]));
        view.setInt16(i * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
      }
      ws.send(bytes);
    },
    stop() {
      if (!recording || ws.readyState !== WebSocket.OPEN) return;
      recording = false;
      ws.send(JSON.stringify({ type: "stop" }));
    },
    sendToolResult(toolCallId, content, toolChoice) {
      ws.send(JSON.stringify({
        role: "tool", tool_call_id: toolCallId, content, tool_choice: toolChoice,
      }));
    },
    close() { ws.close(); },
  };
}
```

Start forwarding worklet batches on `ready`; flush the last batch before calling `stop()`. Replace the on-screen text for each `partial_transcript` and commit the text on `final_transcript`. Open or resume an `AudioContext` from a user gesture. On `audio_start`, use the event's output `sample_rate` (usually 24 kHz); decode little-endian PCM16, preserve any leftover byte between frames, and queue buffers in order. The [demo's HTTP PCM player](web/index.html) shows the same buffer-scheduling logic. `stop()` ends input only; keep the socket open until the streamed reply reaches `done`.

`audio_start` is metadata. Play binary messages on a continuous playback timeline. Do not wait for `done` or pass raw PCM to `decodeAudioData()`. PCM chunks can vary in size. `audio_frame_bytes` in `start` caps binary messages (320–65,536 bytes, rounded down to a multiple of four); 960 bytes carries up to 20 ms at 24 kHz mono PCM16. Mithi renders a phrase at a time, so frames can arrive in bursts.

For compressed WebSocket output, install `libopus.so.0` on the server and use:

```json
{"type":"start","voice":"Ahana","output_codec":"opus","delivery_ack":true}
```

Input remains mono PCM16 at 16 kHz. Keep `options.response_format` at its default `pcm16`. When `audio_start.format` is `opus`, each binary message contains **one raw Opus packet**, 20 ms mono, target 32 kbps. `audio_frame_bytes` is ignored. Use a persistent decoder per turn at `audio_start.sample_rate` (24 kHz here, 480 samples per packet). Preserve message boundaries through relays. This is not Ogg or WebM. If the receiver cannot decode Opus, omit `output_codec`.

If `delivery_ack` is true, immediately send `{"type":"audio_ack"}` on receipt of the first binary audio frame (skip WAV header). `done.audio_ack_ms` measures the round trip from first send attempt to receipt of this acknowledgement. Missing acknowledgements produce `null` and can delay `done` by up to 500 ms. `first_audio_ms` is measured from end of input to first send attempt; `first_send_ms` ends when the local WebSocket send returns. `max_send_ms` measures the slowest local send, `audio_bytes` excludes the WAV header, and `max_audio_gap_ms` is between send attempts. Match `turn_id` with client receive and playback measurements. `done` also contains `assistant_text`, `last_input_to_audio_ms`, `final_stt_ms`, `llm_ms`, `first_tts_ms`, `tool_wait_ms`, `context_wait_ms`, and `audio_frames`.

A relay that retrieves book excerpts can set `context_from_client: true` in `start`. For ordinary conversation leave it false. For book turns:

- Start retrieval on `partial_transcript` if possible. Only use results that still match the question. If ready, include the excerpt with the stop command: `{"type":"stop","context":{"type":"context","content":"..."}}`. A standalone `context` before `stop` also works; the last one wins.
- Otherwise send `stop` immediately. When `final_transcript.context_requested` is true, send `{"type":"context","content":"..."}` (up to 4,400 characters) or empty `content` if no excerpt applies. Keep reading messages while retrieving. Set `context_timeout_ms` in `start` (100–4000, default 1500). On timeout the turn continues without excerpts; set a longer timeout if needed. Track `done.context_timed_out`, `stop_reason`, `input_wait_ms` and `context_wait_ms` by `turn_id`.
- With registered tools, `search_with_tools: true` requests one keyword lookup (96-token budget, no retry); a failed lookup falls back to answering without excerpts. Send `tool_choice: "none"` in the last tool result to stream speech directly. For upload-only recognition, `POST /v1/audio/transcriptions` takes multipart `file` and `language` fields and returns `text` and `stt_ms`.

Check `final_transcript.context_requested` before retrieving excerpts. Simple standalone Hindi and English greetings skip optional context and search; explicit required or named tools keep their normal behavior.

For an HTTP fallback, `/v1/speech-to-speech` accepts `stream_events=true` as a multipart field. The response is newline-delimited JSON with `audio_start`, `audio` (base64 audio in `data`), and `done` (full `assistant_text`). In this mode, a relay that has already called `/v1/audio/transcriptions` can pass `recognized_text` in place of the audio upload. The default HTTP response remains streamed audio with metadata headers.

Here is a client that paces a 16 kHz mono PCM16 WAV as live input and saves the streamed reply:

```python
import asyncio
import json
import wave
import aiohttp

async def send_recording(socket, clip):
    while block := clip.readframes(1600):
        await socket.send_bytes(block)
        await asyncio.sleep(0.1)
    await socket.send_json({"type": "stop"})

async def main():
    url = "ws://127.0.0.1:18000/v1/speech-to-speech/live"
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(url) as socket:
            await socket.send_json({"type": "start", "options": {"response_format": "wav"}})
            assert (await socket.receive_json())["type"] == "ready"
            with wave.open("question-16k.wav", "rb") as clip, open("reply.wav", "wb") as reply:
                assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (16000, 1, 2)
                sender = asyncio.create_task(send_recording(socket, clip))
                try:
                    async for message in socket:
                        if message.type == aiohttp.WSMsgType.BINARY:
                            reply.write(message.data)
                        elif message.type == aiohttp.WSMsgType.TEXT:
                            event = json.loads(message.data)
                            print(event)
                            if event["type"] in {"done", "error"}:
                                break
                finally:
                    sender.cancel()
                    await asyncio.gather(sender, return_exceptions=True)

asyncio.run(main())
```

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

`auto` lets the model decide; `none` disables tool calls; `required` requires a call; `{"type":"function","function":{"name":"get_weather"}}` requires one named function. The API forwards these settings to Qwen's native function-calling interface. Speech tool turns use a separate server budget so a small client `max_tokens` cannot truncate the tool call and a runaway call cannot fill the context window. The server retries an incomplete call once and does not forward partial arguments. If older voice history exceeds the context window, the server retries with the current user turn and its tool results; large tool results may be shortened with an explicit marker. For chat, tool arguments count toward `max_tokens`.

1. **Chat JSON:** Read `choices[0].message.tool_calls`. **Chat SSE:** Read `choices[0].delta.tool_calls` and `finish_reason: "tool_calls"`. Tool-enabled chat buffers this model turn to distinguish tool JSON from text; plain chat streams generation incrementally.
2. **Speech:** A tool turn returns `application/json` with `finish_reason`, `transcript`, `message.tool_calls`, and `usage`. With tools enabled, libAi waits for Qwen's full reply before deciding whether to stream audio or return a call. Use `tool_choice: "none"` on the follow-up to enable sentence streaming.
3. Your application checks the tool name and validates its JSON-string `function.arguments`, then runs its registered implementation. libAi does not execute functions.
4. Send the original user message (the `transcript` for voice), the returned assistant `message`, and `{"role":"tool","tool_call_id":"<id from call>","content":"<tool result>"}` in `messages` of the follow-up. Use `tool_choice: "none"` to request a final answer instead of another call. For speech over HTTP, submit the complete audio again with that history and omit `prompt`. Live WebSocket clients can continue the same turn as shown below.

### Live WebSocket agent tools

Put the same chat-style `tools` and `tool_choice` fields inside `start.options` (or at the top level of the `start` message). The `tool_calls` event exposes `choices[0].message.tool_calls`, just like chat JSON. It also retains the existing `message.tool_calls` field.

Run registered functions in your application and send one matching result for each requested ID, in any order, within 15 seconds:

```json
{
  "role": "tool",
  "tool_call_id": "<id returned by the server>",
  "content": "{\"city\":\"Delhi\",\"temperature_c\":28}",
  "tool_choice": "none"
}
```

You can send `type: "tool_result"` instead of `role: "tool"`; `call_id` is an alias for `tool_call_id`, and `result` or `output` are aliases for `content`. If the payload is malformed or its ID does not match, the server sends `tool_result_rejected` and keeps waiting for the corrected result. Late microphone frames and duplicate stop messages do not interrupt tool execution. Omit the follow-up `tool_choice` to let Qwen call another tool; send `"none"` when you want the final answer spoken sentence by sentence. The server keeps the transcript and tool history for this connection. Treat `done` as the end of the turn, not `tool_calls`.
