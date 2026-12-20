# libAi — Qwen chat and Mithi speech-to-speech

This deployment uses **Qwen3.5-4B Q4_K_M**, **AI4Bharat IndicConformer 600M**, and **Mithi v2 Flash**. Chat can stream text over SSE. Speech accepts a complete recording over HTTP or live audio chunks over a WebSocket, then streams the spoken reply sentence by sentence.

- **[IMPLEMENTATION.md](IMPLEMENTATION.md):** Request parameters, browser integration, and function/tool calls for both APIs.
- **[DOCS.md](DOCS.md):** Deployment reference, service logs, and GPU benchmarks.
- **`/demo`:** Browser example for streaming chat and playing speech as it arrives. **`/docs`:** OpenAPI UI.

## Install the models and API

The tested environment is Linux, Python 3.12, and an NVIDIA RTX 3060 with 12 GiB VRAM. Reserve at least 15 GiB of disk for model files, dependencies, and build output. Use a CUDA toolkit compatible with your host driver if you build the backends. Run the following from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env
```

Request access to [AI4Bharat's gated IndicConformer repository](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual). Set `HF_TOKEN` in your local `.env` or sign in with `hf auth login`, then run:

```bash
python download_model.py
```

The script downloads the [Qwen GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), the pinned IndicConformer model and assets, and the pinned [Mithi v2 Flash weights and runner](https://huggingface.co/Oomni/mithi-v2-flash). The TTS service loads and warms Mithi at startup. Keep `.env` and model weights local.

## Start the servers

Run each command in a separate terminal. For unattended operation, use three Supervisor programs with the repository as their working directory; configure restart on failure. Use absolute executable and model paths in Supervisor.

### 1. Chat backend

Install the appropriate NVIDIA CUDA build of [`llama.cpp` b13432](https://github.com/ggml-org/llama.cpp/releases/tag/b13432). Keep the shared libraries from the same release next to its executable. Start its `llama-server`:

```bash
/path/to/llama.cpp/llama-server \
  -m models/Qwen3.5-4B-Q4_K_M.gguf --alias Qwen3.5-4B-Q4_K_M \
  --host 127.0.0.1 --port 18001 --parallel 10 -c 30720 -ngl 99 --no-webui \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 -b 512 -ub 256 \
  --chat-template-kwargs '{"enable_thinking":false}'
```

### 2. Mithi TTS backend

```bash
MITHI_DEVICE=cuda .venv/bin/python -m uvicorn mithi_server:app \
  --host 127.0.0.1 --port 18002 --workers 4
```

Each TTS worker keeps one model copy and synthesizes one piece at a time. Use `--workers 1` if VRAM is limited. `MITHI_MODEL_DIR` can override the weights directory and `MITHI_DEVICE=cpu` selects CPU inference.

### 3. FastAPI application

```bash
.venv/bin/python app.py
```

Use one app worker so IndicConformer is loaded once. Qwen and Mithi run in dedicated GPU backends. For GPU STT, use a CUDA-enabled ONNX Runtime build instead of the CPU package (the tested instance uses `onnxruntime-gpu==1.19.2` with CUDA 12 and cuDNN 9 libraries) and set `STT_DEVICE=cuda` in `.env`. The app uses the original IndicConformer CTC weights and keeps GPU inputs and outputs on device between stages. Keep the backends private; route external clients through an authenticated proxy in front of the application.

```bash
curl -fsS http://127.0.0.1:18001/health
curl -fsS http://127.0.0.1:18002/health
curl -fsS http://127.0.0.1:18000/v1/voice/status
```

Visit `http://127.0.0.1:18000/demo` to try both APIs. A busy TTS worker queues incoming pieces. Audio from each Mithi piece is sent when that piece finishes, while later sentences can still be generated.
