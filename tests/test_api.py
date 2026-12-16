"""CPU-only API smoke tests; no GPU or Hugging Face download needed."""
import asyncio
import importlib.util
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.engine = types.ModuleType("model_engine")
        self.engine.MODEL_ID = "google/gemma-3n-E4B-it"
        self.engine.QUANT_MODE = "4bit"
        self.engine.MAX_CONCURRENCY = 1
        self.release = threading.Event()
        self.engine.load_model = lambda: self.release.wait(5)

        async def generate(**kwargs):
            return {"text": "Hello", "tool_calls": None,
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

        self.engine.generate = generate
        self.modules = patch.dict(sys.modules, {"model_engine": self.engine})
        self.modules.start()
        spec = importlib.util.spec_from_file_location("api_under_test", Path(__file__).resolve().parents[1] / "app.py")
        self.api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.api)

    def tearDown(self):
        self.release.set()
        self.modules.stop()

    def test_loading_then_ready(self):
        with TestClient(self.api.app) as client:
            self.assertEqual(client.get("/ping").status_code, 204)
            self.assertEqual(client.post("/v1/completions", json={"prompt": "Hi"}).status_code, 503)
            self.release.set()
            import time
            for _ in range(100):
                if client.get("/ping").status_code == 200:
                    break
                time.sleep(0.01)
            self.assertEqual(client.get("/ping").status_code, 200)
            self.assertTrue(client.get("/health").json()["ready"])
            self.assertEqual(client.get("/v1/models").json()["data"][0]["id"], self.engine.MODEL_ID)
            self.assertEqual(client.post("/v1/completions", json={"prompt": "Hi"}).json()["choices"][0]["text"], "Hello")
            payload = {"messages": [{"role": "user", "content": "Hi"}]}
            self.assertEqual(client.post("/v1/chat/completions", json=payload).json()["choices"][0]["message"]["content"], "Hello")
            self.assertEqual(client.post("/v1/chat/completions", json={**payload, "stream": True}).status_code, 400)

    def test_failed_startup(self):
        def fail():
            raise RuntimeError("mock failed model")
        self.engine.load_model = fail
        self.api.load_model = fail
        with TestClient(self.api.app) as client:
            import time
            for _ in range(100):
                if client.get("/ping").status_code == 503:
                    break
                time.sleep(0.01)
            self.assertEqual(client.get("/ping").status_code, 503)
            self.assertFalse(client.get("/health").json()["ready"])


if __name__ == "__main__":
    unittest.main()
