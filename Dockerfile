FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
     PYTHONDONTWRITEBYTECODE=1 \
     HOST=0.0.0.0 \
     PORT=8000 \
     PORT_HEALTH=8000 \
     MODEL_ID=google/gemma-3n-E4B-it \
     QUANT_MODE=4bit \
     MAX_CONCURRENCY=1 \
     MAX_NEW_TOKENS=512 \
     MAX_CONTEXT_TOKENS=4096 \
     REQUIRE_CUDA=1 \
     HF_HOME=/app/.cache/huggingface

# Triton/bitsandbytes can JIT-compile CUDA launcher code at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential     && rm -rf /var/lib/apt/lists/*     && gcc --version
ENV CC=/usr/bin/gcc CXX=/usr/bin/g++

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check
COPY app.py model_engine.py download_model.py ./
EXPOSE 8000
CMD ["python", "app.py"]
