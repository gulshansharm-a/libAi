"""Resident CUDA inference for IndicConformer's CTC speech-recognition path."""

import json
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


class IndicCuda:
    def __init__(self, root):
        root = Path(root)
        assets = root / "assets"
        self.lock = threading.Lock()
        self.preprocess = torch.jit.load(str(assets / "preprocessor.ts"), map_location="cuda").eval()
        self.encoder = self._session(assets / "encoder.onnx", 2624)
        self.decoder = self._session(assets / "ctc_decoder.onnx", 256)
        self.vocab_size = self.decoder.get_outputs()[0].shape[-1]
        self.vocab = json.loads((assets / "vocab.json").read_text(encoding="utf-8"))
        raw_masks = json.loads((assets / "language_masks.json").read_text(encoding="utf-8"))
        self.masks = {
            lang: torch.as_tensor(np.flatnonzero(mask), device="cuda")
            for lang, mask in raw_masks.items()
        }

    @staticmethod
    def _session(path, memory_mib):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_mem_pattern = False
        provider = {
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0",
            "gpu_mem_limit": str(memory_mib * 1024**2),
        }
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=[("CUDAExecutionProvider", provider)],
        )
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"CUDA provider failed for {path.name}")
        session.disable_fallback()
        return session

    @torch.inference_mode()
    def __call__(self, wav, lang, decoder="ctc"):
        if decoder != "ctc":
            raise ValueError("CUDA IndicConformer supports CTC decoding only")
        with self.lock:
            wav = wav.to("cuda")
            length = torch.tensor([wav.shape[-1]], device="cuda")
            features, length = self.preprocess(input_signal=wav, length=length)
            features = features.contiguous()
            length = length.to(dtype=torch.int64).contiguous()
            # ORT uses its own CUDA stream; preprocessing has to finish before
            # handing it Torch's device pointers.
            torch.cuda.current_stream().synchronize()
            encoded = self.encoder.io_binding()
            encoded.bind_input("audio_signal", "cuda", 0, np.float32, tuple(features.shape), features.data_ptr())
            encoded.bind_input("length", "cuda", 0, np.int64, tuple(length.shape), length.data_ptr())
            encoded.bind_output("outputs", "cuda")
            encoded.bind_output("encoded_lengths", "cuda")
            self.encoder.run_with_iobinding(encoded)
            encoded.synchronize_outputs()
            features = encoded.get_outputs()[0]
            logits = torch.empty((1, features.shape()[-1], self.vocab_size), dtype=torch.float32, device="cuda")
            decoded = self.decoder.io_binding()
            decoded.bind_ortvalue_input("encoder_output", features)
            decoded.bind_output(
                "logprobs", "cuda", 0, np.float32,
                tuple(logits.shape), logits.data_ptr(),
            )
            self.decoder.run_with_iobinding(decoded)
            decoded.synchronize_outputs()
            ids = logits[0].index_select(-1, self.masks[lang]).argmax(dim=-1).unique_consecutive().tolist()
            return "".join(self.vocab[lang][i] for i in ids if i != 256).replace("▁", " ").strip()
