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
        "unsloth/gemma-3n-E4B-it-GGUF", "gemma-3n-E4B-it-Q4_K_M.gguf",
        local_dir=models,
    )
    for name in ("Maya2-Native-Q8_0_ROCMFPX.gguf", "mmproj-Maya2-Native-Q8_0.gguf"):
        hf_hub_download("Harsha001/Maya2-Native-GGUF", name, local_dir=models / "maya2")
    snapshot_download(
        "ai4bharat/indic-conformer-600m-multilingual",
        revision="2a77d305038dfc502fd9464e7d028b90381976cb",
        local_dir=os.getenv("STT_MODEL_DIR") or models / "indic-conformer-600m",
        token=os.getenv("HF_TOKEN") or None,
    )
