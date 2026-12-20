"""Measure stop-to-first PCM16 delivery from the machine running this probe."""
import argparse
import asyncio
import json
import os
import time
import wave

import aiohttp


async def probe(session, url, audio):
    token = os.environ.get("LIBAI_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    started = time.perf_counter()
    async with session.ws_connect(url, headers=headers) as ws:
        await ws.send_json({"type": "start", "voice": "Ahana", "temperature": 0,
                            "delivery_ack": True, "audio_frame_bytes": 4096})
        ready = await ws.receive_json()
        if ready.get("type") != "ready":
            raise RuntimeError(ready)
        await ws.send_bytes(audio)
        stop = time.perf_counter()
        await ws.send_json({"type": "stop"})
        first = previous = None
        gap = underrun = buffered_until = 0
        async for message in ws:
            now = time.perf_counter()
            if message.type == aiohttp.WSMsgType.BINARY:
                if first is None:
                    first = now
                    await ws.send_json({"type": "audio_ack"})
                else:
                    gap = max(gap, now - previous)
                    underrun += max(0, now - buffered_until)
                previous = now
                buffered_until = max(now, buffered_until) + len(message.data) / (2 * rate)
            elif message.type == aiohttp.WSMsgType.TEXT:
                event = message.json()
                if event["type"] == "audio_start":
                    if event["format"] != "pcm16":
                        raise RuntimeError("Expected PCM16")
                    rate = event["sample_rate"]
                if event["type"] in ("error", "no_speech"):
                    raise RuntimeError(event)
                if event["type"] == "done" and first is not None:
                    print(json.dumps({
                        "turn_id": ready["turn_id"],
                        "setup_and_upload_ms": round((stop - started) * 1000),
                        "received_ms": round((first - stop) * 1000),
                        "server_ms": event["first_audio_ms"],
                        "max_send_ms": event.get("max_send_ms"),
                        "ack_roundtrip_ms": event.get("audio_ack_ms"),
                        "max_receive_gap_ms": round(gap * 1000),
                        "estimated_underrun_ms": round(underrun * 1000),
                    }), flush=True)
                    return
        raise RuntimeError("Connection ended without a complete audio turn")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Full live WebSocket URL; use wss:// on public networks")
    parser.add_argument("wav", help="16 kHz mono PCM16 WAV, up to 30 seconds")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    with wave.open(args.wav, "rb") as clip:
        if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) != (16000, 1, 2):
            parser.error("Expected 16 kHz mono PCM16 WAV")
        if not 0 < clip.getnframes() <= 480000:
            parser.error("Supply 0–30 seconds of audio")
        audio = clip.readframes(clip.getnframes())
    async with aiohttp.ClientSession() as session:
        for _ in range(args.runs):
            async with asyncio.timeout(60):
                await probe(session, args.url, audio)


if __name__ == "__main__":
    asyncio.run(main())
