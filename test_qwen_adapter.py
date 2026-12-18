"""CPU-only adapter tests; deliberately no GPU-performance claims."""
import asyncio
import json
import unittest
from unittest.mock import patch
import httpx
import model_engine as engine

class Stream(httpx.AsyncByteStream):
    def __init__(self, name, started, release):
        self.name, self.started, self.release = name, started, release
    async def __aiter__(self):
        self.started.add(self.name)
        yield ("data: " + json.dumps({"choices":[{"delta":{"content":self.name}}]}) + "\n\n").encode()
        await self.release.wait()
        yield b"data: [DONE]\n\n"

class AdapterTest(unittest.IsolatedAsyncioTestCase):
    async def test_twenty_staggered_streams_overlap(self):
        started, release = set(), asyncio.Event()
        def handler(request):
            data = json.loads(request.content)
            self.assertFalse(data["chat_template_kwargs"]["enable_thinking"])
            name = data["messages"][-1]["content"]
            return httpx.Response(200, stream=Stream(name, started, release))
        transport = httpx.MockTransport(handler)
        def client():
            return httpx.AsyncClient(transport=transport)
        async def one(index):
            await asyncio.sleep(index * .005)
            return [chunk async for chunk in engine.generate_stream(
                [{"role":"user","content":str(index)}], max_new_tokens=32)]
        with patch.object(engine, "_client", client):
            tasks = [asyncio.create_task(one(i)) for i in range(20)]
            try:
                async with asyncio.timeout(2):
                    while len(started) < 20:
                        await asyncio.sleep(.005)
                self.assertTrue(all(not t.done() for t in tasks))
            finally:
                release.set()
                results = await asyncio.gather(*tasks)
        self.assertEqual(results, [[str(i)] for i in range(20)])
        self.assertEqual(engine._active, 0)

    async def test_rest_and_tool_contract(self):
        def handler(request):
            data = json.loads(request.content)
            self.assertFalse(data["stream"])
            self.assertIn("TOOLS:", data["messages"][0]["content"])
            return httpx.Response(200, json={"choices":[{"message":{"content":
                '{"tool_calls":[{"function":{"name":"lookup","arguments":"{}"}}]}'}}],
                "usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}})
        with patch.object(engine, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))):
            result = await engine.generate([{"role":"user","content":"look up"}],
                tools=[{"function":{"name":"lookup"}}])
        self.assertEqual(result["tool_calls"][0]["function"]["name"], "lookup")
        self.assertEqual(result["usage"]["total_tokens"],20)

    async def test_truncated_stream_fails_and_releases_slot(self):
        transport = httpx.MockTransport(lambda req: httpx.Response(200, content=b'data: {"choices":[]}\n\n'))
        with patch.object(engine, "_client", lambda: httpx.AsyncClient(transport=transport)):
            with self.assertRaises(RuntimeError):
                async for _ in engine.generate_stream([{"role":"user","content":"hi"}]):
                    pass
        self.assertEqual(engine._active, 0)

if __name__ == "__main__":
    unittest.main()
