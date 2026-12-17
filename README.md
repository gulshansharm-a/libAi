# libAi — Qwen chat and Maya2 speech-to-speech

This deployment uses **Qwen3.5-9B Q4_K_M**, **AI4Bharat IndicConformer 600M**, and **Maya2 Native Q8_0**. Chat can stream text over SSE. Speech accepts a complete recording over HTTP or live audio chunks over a WebSocket, then streams the spoken reply sentence by sentence.

- **[IMPLEMENTATION.md](IMPLEMENTATION.md):** Request parameters, browser integration, and function/tool calls for both APIs.
- **[DOCS.md](DOCS.md):** Deployment reference, service logs, and GPU benchmarks.
- **`/demo`:** Browser example for streaming chat and playing speech as it arrives. **`/docs`:** OpenAPI UI.

## Install the models and API

The tested environment is Linux, Python 3.12, and an NVIDIA RTX 3060 with 12 GiB VRAM. Reserve at least 15 GiB of disk for model files, dependencies, and build output. Use a CUDA toolkit compatible with your host driver if you build the backends. Run the following from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Request access to [AI4Bharat's gated IndicConformer repository](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual). Set `HF_TOKEN` in your local `.env` or sign in with `hf auth login`, then run:

```bash
python download_model.py
```

The script downloads the [Qwen GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF), the pinned IndicConformer model and assets, and both [Maya2 GGUF files](https://huggingface.co/Harsha001/Maya2-Native-GGUF). Keep `.env` and model weights local.

## Start the servers

Run each command in a separate terminal. For unattended operation, use three Supervisor programs with the repository as their working directory; configure restart on failure. Use absolute executable and model paths in Supervisor.

### 1. Chat backend

Install the appropriate NVIDIA CUDA build of [`llama.cpp` b13432](https://github.com/ggml-org/llama.cpp/releases/tag/b13432). Keep the shared libraries from the same release next to its executable. Start its `llama-server`:

```bash
/path/to/llama.cpp/llama-server \
  -m models/Qwen3.5-9B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 18001 --parallel 10 -c 20480 -ngl 99 --no-webui \
  --flash-attn on -b 512 -ub 256 --chat-template-kwargs '{"enable_thinking":false}'
```

### 2. Maya2 TTS backend

Use [ROCmFPX](https://github.com/HV3002/ROCmFPX) for Maya2 architecture support. The deployed build uses the following revision; use your GPU's CUDA architecture (`86` for RTX 3060):

```bash
git clone https://github.com/HV3002/ROCmFPX.git
git -C ROCmFPX checkout 1901e9d5158d715d9162e34a8e07a258a09c888f
cmake -S ROCmFPX -B ROCmFPX/build -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build ROCmFPX/build --parallel 8 --target llama-server
```

```bash
ROCmFPX/build/bin/llama-server \
  -m models/maya2/Maya2-Native-Q8_0_ROCMFPX.gguf \
  -mm models/maya2/mmproj-Maya2-Native-Q8_0.gguf \
  --host 127.0.0.1 --port 18002 --parallel 4 -c 8192 -ngl 99 --no-webui
```

### 3. FastAPI application

```bash
.venv/bin/python app.py
```

Use one worker so IndicConformer is loaded once. ONNX inference uses the CPU; Qwen and Maya2 run in their dedicated GPU backends. Keep the backends private; route external clients through an authenticated proxy in front of the application.

```bash
curl -fsS http://127.0.0.1:18001/health
curl -fsS http://127.0.0.1:18002/health
curl -fsS http://127.0.0.1:18000/v1/voice/status
```

Visit `http://127.0.0.1:18000/demo` to try both APIs. Maya2 runs four active requests at a time. Additional requests wait for a slot; streaming output does not guarantee playback-speed generation under load.
