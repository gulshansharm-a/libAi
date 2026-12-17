"""Run one vLLM engine and one existing API gateway, sharing the worker lifecycle."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

def command():
    cmd = ["vllm", "serve", os.environ["MODEL_WEIGHTS"],
           "--served-model-name", os.environ["MODEL_ID"],
           "--host", "127.0.0.1", "--port", os.getenv("VLLM_PORT", "8001"),
           "--tensor-parallel-size", "1", "--language-model-only",
           "--max-model-len", os.getenv("MAX_CONTEXT_TOKENS", "4096"),
           "--max-num-seqs", os.getenv("MAX_CONCURRENCY", "20"),
           "--max-num-batched-tokens", os.getenv("VLLM_MAX_BATCHED_TOKENS", "4096"),
           "--gpu-memory-utilization", os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.88"),
           "--enable-chunked-prefill", "--enable-prefix-caching",
           "--reasoning-parser", "qwen3", "--generation-config", "vllm"]
    if os.getenv("MODEL_REVISION"):
        cmd += ["--revision", os.environ["MODEL_REVISION"]]
    if os.getenv("VLLM_ENFORCE_EAGER", "0") == "1":
        cmd += ["--enforce-eager"]
    return cmd

def main():
    if os.getenv("PORT", "8000") == os.getenv("VLLM_PORT", "8001"):
        raise ValueError("Public and internal ports must differ")
    if "HF_HOME" not in os.environ:
        volume = Path("/runpod-volume")
        os.environ["HF_HOME"] = str(volume / "huggingface" if volume.is_mount() else Path("/app/.cache/huggingface"))
    children = []
    stopping = False
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    code = 0
    try:
        for cmd in (command(), [sys.executable, "/app/app.py"]):
            children.append(subprocess.Popen(cmd, start_new_session=True))
        while not stopping:
            if any(p.poll() is not None for p in children):
                code = 1
                break
            time.sleep(0.5)
    finally:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 10
        while any(p.poll() is None for p in children) and time.monotonic() < deadline:
            time.sleep(0.2)
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
    return code

if __name__ == "__main__":
    sys.exit(main())
