"""Download the weights needed by the deployed text and voice APIs."""

import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download, snapshot_download


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    load_dotenv(root / ".env")
    models = root / "models"
    hf_hub_download(
        "unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf",
        revision="e87f176479d0855a907a41277aca2f8ee7a09523",
        local_dir=models,
    )
    snapshot_download(
        "Oomni/mithi-v2-flash",
        revision="1fc0dd68496a2483508ec764d310146c41ff90be",
        local_dir=models / "mithi-v2-flash",
        allow_patterns=["run.py", "config.json", "*.safetensors", "indic_encoder/*", "LICENSE", "README.md"],
    )
    snapshot_download(
        "ai4bharat/indic-conformer-600m-multilingual",
        revision="2a77d305038dfc502fd9464e7d028b90381976cb",
        local_dir=os.getenv("STT_MODEL_DIR") or models / "indic-conformer-600m",
        token=os.getenv("HF_TOKEN") or None,
    )
