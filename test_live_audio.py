import asyncio
import ctypes.util
import unittest
from unittest.mock import patch

from live_audio import opus_packets
from voice_engine import stream_sentence_audio


class LiveAudioTest(unittest.IsolatedAsyncioTestCase):
    async def test_first_chunk_precedes_completion_and_order_is_preserved(self):
        release = asyncio.Event()

        async def stream(text, *args):
            yield text.encode()
            if text == "first":
                await release.wait()
            yield b"!"

        async def rest():
            yield "next", 0

        parts = []
        with patch("voice_engine.tts_stream", stream):
            output = stream_sentence_audio(("first", 0), rest(), "hi", "Ahana", "wav", parts)
            async with asyncio.timeout(2):
                self.assertEqual((await anext(output))[:4], b"RIFF")
                self.assertEqual(await anext(output), b"first")
                release.set()
                self.assertEqual([chunk async for chunk in output], [b"!", b"next", b"!"])
        self.assertEqual(parts, ["first", "next"])

    async def test_disconnect_cancels_prefetch(self):
        closed = asyncio.Event()

        async def stream(*args):
            try:
                while True:
                    yield b"xx"
            finally:
                closed.set()

        async def rest():
            yield "second", 0

        with patch("voice_engine.tts_stream", stream):
            output = stream_sentence_audio(("first", 0), rest(), "hi", "Ahana", "pcm16")
            async with asyncio.timeout(2):
                await anext(output)
                await output.aclose()
                self.assertTrue(closed.is_set())

    @unittest.skipUnless(ctypes.util.find_library("opus"), "libopus not installed")
    async def test_opus_crosses_pcm_chunks_and_flushes_delay(self):
        async def stream():
            yield bytes(100)
            yield bytes(860)

        packets = [p async for p in opus_packets(stream(), 24000)]
        self.assertEqual(len(packets), 2)
        self.assertTrue(all(0 < len(p) <= 1275 for p in packets))
