# Dedicated vLLM image; do not install the old Transformers/Torch pins on top.
FROM vllm/vllm-openai:v0.32.0
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8000 PORT_HEALTH=8000 \
    MODEL_ID=Qwen/Qwen3.5-4B MODEL_WEIGHTS=axteam/Qwen3.5-4B-AWQ-4bit \
    QUANT_MODE=4bit MAX_CONCURRENCY=20 MAX_PENDING_REQUESTS=64 \
    MAX_CONTEXT_TOKENS=4096 MAX_NEW_TOKENS=512 VLLM_GPU_MEMORY_UTILIZATION=0.88
COPY app.py model_engine.py launch_vllm.py ./
EXPOSE 8000
ENTRYPOINT ["python", "/app/launch_vllm.py"]
