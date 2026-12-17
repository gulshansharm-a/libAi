# Dedicated vLLM image; keep its CUDA/PyTorch/Transformers stack intact.
FROM vllm/vllm-openai:v0.32.0-cu129
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8000 PORT_HEALTH=8000 \
    MODEL_ID=Qwen/Qwen3.5-4B MODEL_WEIGHTS=axteam/Qwen3.5-4B-AWQ-4bit \
    QUANT_MODE=4bit MAX_CONCURRENCY=20 MAX_PENDING_REQUESTS=64 \
    MAX_CONTEXT_TOKENS=4096 MAX_NEW_TOKENS=512 VLLM_GPU_MEMORY_UTILIZATION=0.88
COPY app.py model_engine.py launch_vllm.py ./
# vLLM #63121: cu129 image bundles an incompatible CUDA-13 TorchCodec.
# The text-only chat gateway does not use TorchCodec. Remove it before loading the API server.
# Resolve the image's interpreter and CLI at build time, not during a GPU cold start.
RUN set -eux; \
    py="$(command -v python3 || command -v python)"; \
    cli="$(command -v vllm)"; \
    test -x "$py"; test -x "$cli"; \
    if "$py" -m pip --version >/dev/null 2>&1; then "$py" -m pip uninstall -y --break-system-packages torchcodec; else uv pip uninstall --python "$py" torchcodec; fi; \
    "$py" -c 'import fastapi, uvicorn, httpx, websockets; import vllm.entrypoints.openai.api_server; print("libAi API server imports OK")'; \
    "$py" -m py_compile /app/app.py /app/model_engine.py /app/launch_vllm.py; \
    "$py" -c 'from importlib.metadata import version; print("vLLM package:", version("vllm"))'; \
    printf '#!/bin/sh\nset -eu\necho "libAi startup: launching vLLM and API gateway" >&2\nexport PATH="%s:$PATH"\nexec "%s" -u /app/launch_vllm.py\n' "$(dirname "$cli")" "$py" > /usr/local/bin/libai-start; \
    chmod 0755 /usr/local/bin/libai-start; \
    /bin/sh -n /usr/local/bin/libai-start
EXPOSE 8000
ENTRYPOINT []
CMD ["/usr/local/bin/libai-start"]
