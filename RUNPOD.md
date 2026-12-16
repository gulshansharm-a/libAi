# Deploy libAi on RunPod Serverless (Load Balancer)

This is a custom FastAPI HTTP worker, not a queue-based RunPod handler. The default model remains **Gemma 3n E4B IT** with NF4 4-bit loading. Existing OpenAI-style routes and JSON tool-call handling are retained.

## Prerequisites

- A compatible NVIDIA GPU and driver supporting the CUDA 12.6 container.
- A Hugging Face account with access to https://huggingface.co/google/gemma-3n-E4B-it. Accept the model terms there; create a read-only token with access to the checkpoint. Do not put the token in Git.
- Enough disk and system RAM for downloading/loading the original checkpoint. Runtime 4-bit quantization does not reduce the original download size. Start with at least 40 GB disk/cache allocation and monitor actual usage. Start on a larger GPU (e.g. 24 GB) if 12 GB fails to load; do not assume 12 GB fits.
- Use an NVIDIA GPU with BF16 support where possible.

## GitHub deployment

1. Review the deployment branch or merge the PR yourself. In RunPod, choose the GitHub source for `gulshansharm-a/libAi` and choose the deployment branch (or main only after you merge).
2. Select **Load Balancer**, not Queue.
3. Select `Dockerfile` at the root (use `/Dockerfile` if the UI requires a leading slash), build context `.`.
4. Set both `PORT=8000` and `PORT_HEALTH=8000`; expose port 8000 over HTTP. RunPod checks `GET /ping`.
5. Set environment variables below. Put `HF_TOKEN` in the provider's secret/environment-variable settings; avoid printing it in logs.
6. For testing, use max workers 1 and active/min workers 0 for cost savings. For lower voice/chat cold-start delays, keep one active worker only if the ongoing cost is acceptable. Model startup can take several minutes; configure startup limits accordingly.
7. Launch the endpoint and inspect build and worker logs. If using network storage, mount it and point `HF_HOME` at a writable persistent path such as `/runpod-volume/huggingface` (verify actual mount path in RunPod). This avoids repeated downloads when workers restart.

| Variable | Initial value |
|---|---|
| MODEL_ID | google/gemma-3n-E4B-it |
| QUANT_MODE | 4bit |
| DEVICE_MAP | auto |
| REQUIRE_CUDA | 1 |
| MAX_CONCURRENCY | 1 |
| MAX_CONTEXT_TOKENS | 4096 |
| MAX_NEW_TOKENS | 512 |
| HOST | 0.0.0.0 |
| PORT | 8000 |
| PORT_HEALTH | 8000 |
| HF_TOKEN | secret; required for gated access |

Do not set MODEL_DIR unless a complete compatible checkpoint is already present there. The default downloads via Hugging Face cache on model initialization.

## Local container smoke test

On a machine with NVIDIA Container Toolkit and authenticated model access:

```bash
docker build -t libai:runpod .
docker run --rm --gpus all -p 8000:8000 \
  --env-file .env -v libai-hf-cache:/app/.cache/huggingface libai:runpod
```

Create .env from .env.example first. Set HF_TOKEN privately; omit MODEL_DIR unless you mounted an existing model. In another terminal:

```bash
curl -i http://localhost:8000/ping
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/v1/models
curl -fsS http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain photosynthesis in two sentences."}],"max_tokens":128,"temperature":0,"stream":false}'
```

Expect /ping 204 until the model loads, 200 after successful initialization, and 503 if initialization fails. Inference routes return 503 during loading/failure. /health reports GPU availability and readiness.

## RunPod HTTP requests

Copy the Load Balancer endpoint base URL from RunPod. Use its authentication key with the Authorization header (do not use the queue /run path).

```bash
curl -fsS "$RUNPOD_LB_URL/v1/chat/completions" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Summarize this chapter."}],"max_tokens":128,"stream":false}'
```

Keep the key server-side; clients should call your own authenticated backend, which can enforce quotas/rate limits. This worker assumes RunPod edge authentication; the local HTTP server itself has no auth and should not be directly exposed.

## Concurrency and voice limitations

This repository uses Transformers generate with an async semaphore, not continuous batching. Begin with concurrency 1 and raise to 2, then 4 only if observed memory and latency permit. A 10–20 concurrent active generation target requires GPU load testing and potentially a compatible batching engine or additional workers. Connected users are not the same as simultaneous generations. No performance numbers are claimed here.

For a book/PDF system, use upstream RAG and page citations. No document ingestion, retrieval, speech pipeline, or streaming is provided by this deployment. For real-time voice, a follow-up streaming/batching change is needed.

## Verification checklist

- [ ] Build Docker image successfully; verify pip check.
- [ ] GPU detected and model downloads, initializes without CPU/disk offload.
- [ ] /ping changes from 204 to 200, or reports 503 on failure.
- [ ] /v1/models, /v1/completions, /v1/chat/completions return expected schemas.
- [ ] Validate tool-call round trip against real model.
- [ ] Benchmark representative prompts, concurrency, peak VRAM, latency and throughput.
- [ ] Validate cold-start and persistent cache behavior on RunPod.

CPU-only API smoke tests (mock model):
```bash
pip install fastapi==0.115.6 httpx
python -m unittest discover -s tests -v
```

References:
- https://huggingface.co/google/gemma-3n-E4B-it
- https://github.com/runpod/runpod-plugins-official/blob/main/plugins/runpod/skills/runpod/golden-paths/14-load-balancing-endpoint.md
