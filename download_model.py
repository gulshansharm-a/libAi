"""Download the chat model weights."""

from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    load_dotenv(root / ".env")
    models = root / "models"
    hf_hub_download(
        "unsloth/Qwen3.5-4B-GGUF",
        "Qwen3.5-4B-Q4_K_M.gguf",
        revision="e87f176479d0855a907a41277aca2f8ee7a09523",
        local_dir=models,
    )
