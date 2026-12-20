# libAi — Qwen chat API

This deployment uses **Qwen3.5-4B Q4_K_M** via `llama.cpp`. Chat can stream text over SSE.

- **[IMPLEMENTATION.md](IMPLEMENTATION.md):** Request parameters and browser integration.
- **[DOCS.md](DOCS.md):** Deployment reference and service logs.
- **`/demo`:** Browser example for streaming chat. **`/docs`:** OpenAPI UI.

## Install the model and API

The tested environment is Linux, Python 3.12, and an NVIDIA RTX 3060 with 12 GiB VRAM. Run the following from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python download_model.py
```

The script downloads the [Qwen GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF). Keep `.env` and model weights local.

## Start the servers

Run each command in a separate terminal. For unattended operation, use Supervisor programs with the repository as their working directory.

### 1. Chat backend

Install the appropriate NVIDIA CUDA build of [`llama.cpp` b13432](https://github.com/ggml-org/llama.cpp/releases/tag/b13432). Keep the shared libraries from the same release next to its executable. Start its `llama-server`:

```bash
/path/to/llama.cpp/llama-server \
  -m models/Qwen3.5-4B-Q4_K_M.gguf --alias Qwen3.5-4B-Q4_K_M \
  --host 127.0.0.1 --port 18001 --parallel 10 -c 30720 -ngl 99 --no-webui \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 -b 512 -ub 256 \
  --chat-template-kwargs '{"enable_thinking":false}'
```

### 2. FastAPI application

```bash
.venv/bin/python app.py
```

Keep the backend private; route external clients through an authenticated proxy in front of the application.

```bash
curl -fsS http://127.0.0.1:18001/health
curl -fsS http://127.0.0.1:18000/health
```

Visit `http://127.0.0.1:18000/demo` to try the chat API.
