# Live voice integration: Ahana

Use **one WebSocket per spoken turn** at `/v1/speech-to-speech/live`. The same connection handles transcription, optional book retrieval, answer generation and audio. Do not also call the HTTP transcription or chat APIs for the same turn.

## Connection and authentication

- Browser: use a same-origin `wss://` relay. Keep the AI server token on the relay. Forward binary messages as binary, preserving message boundaries and order.
- Relay: use the authenticated AI server WebSocket endpoint with `Authorization: Bearer <token>` on the upgrade. Use TLS or a private encrypted tunnel when crossing a public network. The deployment's mapped `ws://` port is plaintext.
- Local test on the AI host: `ws://127.0.0.1:18000/v1/speech-to-speech/live`.

## Message sequence

1. Open the socket and send the following **text JSON** message. For ordinary chat keep `context_from_client` false. Enable it only when the relay supplies book excerpts.

```json
{
  "type": "start",
  "lang": "hi",
  "voice": "Ahana",
  "output_codec": "opus",
  "delivery_ack": true,
  "idle_timeout_ms": 800,
  "context_from_client": false,
  "context_timeout_ms": 1500,
  "max_tokens": 96
}
```

2. Wait for `ready`. Save `turn_id`. Send **raw signed PCM16 little-endian, 16 kHz mono** as binary frames. A 20 ms frame is 640 bytes. Resample microphone input first. Do not send a WAV header, WebM, or compressed microphone packets. Maximum recording: 30 seconds.
3. Display each `partial_transcript` in place of the previous partial. On microphone release or detected end of speech, flush the final samples and immediately send `{"type":"stop"}`. Keep reading the socket. Silent PCM still counts as input. The 800 ms inactivity timer is a fallback.
4. On `final_transcript`, check `context_requested`. If true, follow the book instructions below. Otherwise continue reading.
5. Read `audio_start.format` and `sample_rate`. On receiving the first binary audio message send `{"type":"audio_ack"}` once when `delivery_ack` is enabled. Start decoding immediately.
6. `done` ends transmission. Let queued audio finish. On `error`, `no_speech`, cancellation or unexpected disconnect, release resources for this turn. Never reuse a closed socket.

## Book retrieval without delaying the microphone stop

Set `context_from_client: true` in `start`. Begin speculative retrieval on a stable partial transcript if useful. If the excerpt already matches the completed question, attach it to `stop`:

```json
{"type":"stop","context":{"type":"context","content":"Relevant excerpt here"}}
```

Otherwise send plain `stop` immediately. Only when `final_transcript.context_requested` is true, send one of these messages on the same socket:

```json
{"type":"context","content":"Relevant excerpt here"}
```

```json
{"type":"context","content":""}
```

Send the empty version immediately if no excerpt applies. Limit `content` to 4,400 characters. Keep reading while searching. Stop late retrieval work when `audio_start` arrives. The default wait is 1,500 ms (configurable 100–4,000 ms); on timeout the server continues without excerpts. If answers must be grounded in the book, handle missing evidence explicitly in the application. Simple standalone greetings can skip optional retrieval.

For model-selected search, register the search tool in `start`, then send `{"type":"context","content":"","search_with_tools":true}` when requested. Handle `tool_calls` on the same socket. Return a `tool_result` with the matching `tool_call_id`, `content`, and `"tool_choice":"none"` when search is complete. See [tool protocol](IMPLEMENTATION.md).

## Playback

**Opus:** each binary message carries exactly one raw 20 ms Opus packet (mono, target 32 kbps). Use one persistent decoder per turn, e.g. libopus at 24 kHz, 480 samples per packet. Preserve packet boundaries. These packets have no Ogg/WebM container. Do not feed individual packets to `decodeAudioData()`. The AI host requires `libopus.so.0`.

**PCM16 fallback:** omit `output_codec`, keep `response_format: "pcm16"` and set `audio_frame_bytes: 960` for up to 20 ms per message at 24 kHz. PCM messages may be shorter. Use the rate in `audio_start`, not the microphone rate.

### Browser example: PCM16, ordinary chat

Call `openVoiceTurn()` from a user gesture. This example expects a same-origin authenticated relay and an existing microphone resampler. Pass each 16 kHz mono `Int16Array` to `send()` after `ready` resolves. Call `stop()` once when speech ends. Call `cancel()` before interrupting a previous turn.

```js
function openVoiceTurn() {
  const audio = new AudioContext();
  const unlocked = audio.resume();
  const url = new URL("/v1/speech-to-speech/live", location.href);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";
  let resolveReady, rejectReady, rate, drainTimer;
  let cursor = 0, stopped = false, finished = false, closed = false;
  const ready = new Promise((resolve, reject) => {
    resolveReady = resolve;
    rejectReady = reject;
  });
  function cancel() {
    if (closed) return;
    closed = true;
    clearTimeout(drainTimer);
    rejectReady(new Error("Voice turn closed before ready"));
    ws.close();
    audio.close();
  }
  ws.onopen = () => ws.send(JSON.stringify({
    type: "start", lang: "hi", voice: "Ahana",
    response_format: "pcm16", audio_frame_bytes: 960,
    delivery_ack: true, context_from_client: false, idle_timeout_ms: 800
  }));
  ws.onmessage = ({data}) => {
    if (closed) return;
    if (typeof data === "string") {
      const event = JSON.parse(data);
      if (event.type === "ready") resolveReady(event.turn_id);
      if (event.type === "audio_start") rate = event.sample_rate;
      if (event.type === "error" || event.type === "no_speech") {
        console.warn(event.type, event.detail);
        cancel();
      }
      if (event.type === "done") {
        finished = true;
        console.log(event.turn_id, event.input_wait_ms, event.context_wait_ms,
                    event.first_audio_ms, event.audio_ack_ms);
        drainTimer = setTimeout(cancel, Math.max(0, cursor - audio.currentTime) * 1000 + 150);
      }
      return;
    }
    if (!cursor) ws.send(JSON.stringify({type: "audio_ack"}));
    const samples = new Int16Array(data);
    const buffer = audio.createBuffer(1, samples.length, rate);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i++) channel[i] = samples[i] / 32768;
    const source = audio.createBufferSource();
    source.buffer = buffer;
    source.connect(audio.destination);
    if (cursor <= audio.currentTime) cursor = audio.currentTime + 0.06;
    source.start(cursor);
    cursor += buffer.duration;
  };
  ws.onerror = cancel;
  ws.onclose = () => { if (!finished) cancel(); };
  return {
    ready: Promise.all([ready, unlocked]).then(([turnId]) => turnId),
    send(pcm16) {
      if (!stopped && ws.readyState === WebSocket.OPEN) ws.send(pcm16);
    },
    stop() {
      if (!stopped && ws.readyState === WebSocket.OPEN) {
        stopped = true;
        ws.send(JSON.stringify({type: "stop"}));
      }
    },
    cancel
  };
}
```

Stop the microphone tracks and disconnect the recording worklet in the caller. If using Opus, replace the PCM conversion with a decoder and queue its output on the same continuous playback timeline.

## Check delays from the relay machine

Install `aiohttp`. Provide `LIBAI_TOKEN` through your secret manager if the endpoint requires it. Set `LIBAI_WS_URL` to the full WebSocket URL. Run [probe_voice.py](probe_voice.py) with a 16 kHz mono PCM16 WAV:

```sh
python probe_voice.py "$LIBAI_WS_URL" question.wav --runs 10
```

Match `turn_id` between relay and server. Compare turns 1–5 with 6–10. The probe estimates PCM playback starvation; it does not measure the physical speaker.

| Observation | Check |
|---|---|
| `stop_reason: "idle"` or high `input_wait_ms` | Flush the microphone and send `stop` promptly. |
| High `context_wait_ms` or `context_timed_out` | Check retrieval, skip unnecessary context or prefetch. |
| High `llm_ms` or `first_tts_ms` | Check tool calls, prompt size and concurrent inference load. |
| Low `first_audio_ms`, high `received_ms` | Inspect transport and relay queues. `first_send_ms` only measures local send completion. |
| High `audio_ack_ms` | Check the return path and when the receiver acknowledges. This measures a round trip. |
| Fast receipt, late playback | Check decoder lifetime, playback cursor, and stale timers. |
| No `done` | Check the close code and server log stage. Avoid a fixed five-second disconnect during generation. |
