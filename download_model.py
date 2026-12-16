import os
from huggingface_hub import snapshot_download
from dotenv import load_dotenv

load_dotenv()

# Default: Gemma 3n E4B (user-requested "Gemma 4 E4B" variant). Change via MODEL_ID env.
MODEL_ID = os.getenv("MODEL_ID", "google/gemma-3n-E4B-it")
LOCAL_DIR = os.getenv("MODEL_DIR", os.path.join("models", MODEL_ID.replace("/", "--")))
HF_TOKEN = os.getenv("HF_TOKEN")  # required if model is gated


def download_model():
    os.makedirs(LOCAL_DIR, exist_ok=True)
    print(f"Downloading {MODEL_ID} to {LOCAL_DIR} ...")
    path = snapshot_download(
        repo_id=MODEL_ID,
        local_dir=LOCAL_DIR,
        local_dir_use_symlinks=False,
        token=HF_TOKEN,
        resume_download=True,
    )
    print(f"Model downloaded to: {path}")
    return path


if __name__ == "__main__":
    download_model()
