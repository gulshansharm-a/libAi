import os
import json
import uuid
import asyncio
import threading
import time
from pathlib import Path
from collections import deque
from typing import Any, Dict, List, Optional, Union, Literal, AsyncGenerator

import torch
from dotenv import load_dotenv
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    Gemma3nForConditionalGeneration,
    AutoTokenizer,
    AutoProcessor,
    BitsAndBytesConfig,
    TextStreamer,
    LogitsProcessor,
    LogitsProcessorList,
    StoppingCriteria,
    StoppingCriteriaList,
    TopPLogitsWarper,
)

# -----------------------
# Config
# -----------------------
load_dotenv()

MODEL_ID = os.getenv("MODEL_ID", "google/gemma-3n-E4B-it")
MODEL_DIR = os.getenv("MODEL_DIR", os.path.join("models", MODEL_ID.replace("/", "--")))
QUANT_MODE = os.getenv("QUANT_MODE", "4bit").lower()  # 4bit | 8bit | none
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "512"))
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "1"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "4096"))
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "4"))
MAX_CONCURRENCY = MAX_BATCH_SIZE
BATCH_WAIT_MS = int(os.getenv("BATCH_WAIT_MS", "25"))
WARMUP_TOKENS = int(os.getenv("WARMUP_TOKENS", "4"))
MAX_STREAM_BATCH_SIZE = int(os.getenv("MAX_STREAM_BATCH_SIZE", "10"))
STREAM_BATCH_WAIT_MS = int(os.getenv("STREAM_BATCH_WAIT_MS", "40"))
MAX_STREAM_BATCH_TOKENS = int(os.getenv("MAX_STREAM_BATCH_TOKENS", "8192"))
if not 1 <= MAX_STREAM_BATCH_SIZE <= 16 or not 0 <= STREAM_BATCH_WAIT_MS <= 1000 or MAX_STREAM_BATCH_TOKENS < MAX_CONTEXT_TOKENS:
    raise ValueError("Invalid streaming batch configuration.")
if not 1 <= MAX_BATCH_SIZE <= 16 or not 0 <= BATCH_WAIT_MS <= 1000 or not 0 <= WARMUP_TOKENS <= 16:
    raise ValueError("Invalid batch/warmup configuration.")
REQUIRE_CUDA = os.getenv("REQUIRE_CUDA", "1").lower() in {"1", "true", "yes"}
if MAX_CONCURRENCY < 1 or MAX_CONTEXT_TOKENS < 1 or MAX_NEW_TOKENS < 1:
    raise ValueError("Concurrency and token limits must be positive.")
if QUANT_MODE not in {"4bit", "8bit", "none"}:
    raise ValueError("Unsupported QUANT_MODE.")
DEVICE_MAP = os.getenv("DEVICE_MAP", "auto")  # uses GPU when available

# Bound waiting requests; one GPU scheduler executes compatible batches.
_pending = deque()
_scheduler_task = None
_queue_limit = int(os.getenv("MAX_PENDING_REQUESTS", "64"))
_gpu_lock = asyncio.Lock()  # serializes GPU work (batch or stream) to avoid concurrent generate()

_model = None
_tokenizer = None
_processor = None
_model_lock = threading.Lock()


def _get_quant_config():
    if QUANT_MODE == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    if QUANT_MODE == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


def _load_source():
    # Prefer local directory if it exists, else fall back to HF model id
    if os.path.isdir(MODEL_DIR) and os.listdir(MODEL_DIR):
        return MODEL_DIR
    # RunPod Model Store snapshots are pre-staged, independent of container HF_HOME.
    cache = Path(os.getenv("RUNPOD_MODEL_CACHE", "/runpod-volume/huggingface-cache/hub"))
    snapshots = cache / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots"
    if snapshots.is_dir():
        for p in sorted(snapshots.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if not (p / "config.json").is_file():
                continue
            index = p / "model.safetensors.index.json"
            if index.is_file():
                names = set(json.loads(index.read_text())["weight_map"].values())
                if not all((p / n).is_file() for n in names):
                    continue
            elif not (p / "model.safetensors").is_file():
                continue
            print(f"[model] Using persistent RunPod snapshot: {p}", flush=True)
            return str(p)
    print("[model] Persistent snapshot not found; using configured Hugging Face cache.", flush=True)
    return MODEL_ID


def load_model():
    """Load model/tokenizer once (thread-safe)."""
    global _model, _tokenizer, _processor
    if _model is not None:
        return _model, _tokenizer, _processor

    with _model_lock:
        if _model is not None:
            return _model, _tokenizer, _processor

        source = _load_source()
        quant_config = _get_quant_config()

        print(f"[model] Loading from: {source}")
        print(f"[model] Quantization: {QUANT_MODE}")
        print(f"[model] CUDA available: {torch.cuda.is_available()}")

        if REQUIRE_CUDA and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; attach a compatible NVIDIA GPU.")

        token = os.getenv("HF_TOKEN") or None
        config = AutoConfig.from_pretrained(source, token=token)
        if config.model_type == "gemma3n" and quant_config is not None:
            # AltUp mutates coefficient weights; keep these layers floating-point.
            quant_config.llm_int8_skip_modules = ["lm_head", "prediction_coefs", "correction_coefs", "modality_router"]
        processor = None
        model_kwargs: Dict[str, Any] = {
            "device_map": DEVICE_MAP,
            "token": token,
            "config": config,
            "torch_dtype": (
                torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                else torch.float16 if torch.cuda.is_available() else torch.float32
            ),
        }
        if quant_config is not None:
            model_kwargs["quantization_config"] = quant_config

        # Multimodal Gemma checkpoints need the conditional generation class;
        # the external API remains text-only.
        if config.model_type == "gemma3n":
            processor = AutoProcessor.from_pretrained(source, token=token)
            tokenizer = processor.tokenizer
            model = Gemma3nForConditionalGeneration.from_pretrained(source, **model_kwargs)
        elif config.model_type == "gemma3":
            processor = AutoProcessor.from_pretrained(source, token=token)
            tokenizer = processor.tokenizer
            model = AutoModelForImageTextToText.from_pretrained(source, **model_kwargs)
        else:
            tokenizer = AutoTokenizer.from_pretrained(source, token=token)
            model = AutoModelForCausalLM.from_pretrained(source, **model_kwargs)

        if REQUIRE_CUDA and any(str(d) in {"cpu", "disk"} for d in getattr(model, "hf_device_map", {}).values()):
            raise RuntimeError("Model offloaded to CPU/disk; use a larger GPU or a smaller model.")

        model.eval()
        tokenizer.padding_side = "left"
        _model, _tokenizer, _processor = model, tokenizer, processor
        print("[model] Loaded.", flush=True)
        if WARMUP_TOKENS:
            try:
                start = time.perf_counter()
                _generate_batch_sync([([{"role": "user", "content": "Say hello."}], None)], WARMUP_TOKENS, 0.0, 1.0)
                print(f"[model] GPU warmup finished in {time.perf_counter() - start:.3f}s", flush=True)
            except Exception:
                _model = _tokenizer = _processor = None
                raise
        return _model, _tokenizer, _processor


# -----------------------
# Tool / function-call helpers
# -----------------------

def _format_tools_for_prompt(tools: Optional[List[Dict[str, Any]]]) -> str:
    """Render OpenAI-style tools as instructions for the model.
    Gemma models don't have a native tool-call token format across all versions,
    so we use a structured prompt contract the model can follow reliably.
    """
    if not tools:
        return ""
    tool_desc = []
    for t in tools:
        fn = t.get("function", t)
        tool_desc.append({
            "name": fn.get("name"),
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
        })
    return (
        "\nYou have access to the following tools. "
        "When you need to call a tool, respond with ONLY a JSON object (no markdown) in this exact format:\n"
        '{"tool_calls":[{"id":"call_<id>","type":"function","function":{"name":"<name>","arguments":"<json-string-of-args>"}}]}\n'
        "If no tool is needed, respond normally with text.\n"
        f"TOOLS:\n{json.dumps(tool_desc, ensure_ascii=False)}\n"
    )


def _build_messages(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    """Normalize incoming messages into chat template format."""
    out: List[Dict[str, str]] = []
    tool_instructions = _format_tools_for_prompt(tools)
    injected = False
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if role == "assistant" and m.get("tool_calls"):
            content = json.dumps({"tool_calls": m["tool_calls"]}, ensure_ascii=False)
        # flatten list content (OpenAI multimodal style) to text for this text-only server
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(p.get("text", ""))
                elif isinstance(p, str):
                    parts.append(p)
            content = "\n".join(parts)
        # handle tool result messages
        if role == "tool":
            name = m.get("name", "tool")
            content = f"[Tool result for {name}]: {content}"
            role = "user"
        if role == "function":
            name = m.get("name", "function")
            content = f"[Function result for {name}]: {content}"
            role = "user"

        if tool_instructions and not injected and role in ("system", "user"):
            if role == "system":
                content = content + "\n" + tool_instructions
                injected = True
            else:
                # no system message: prepend a system message
                out.append({"role": "system", "content": tool_instructions.strip()})
                injected = True
        out.append({"role": role, "content": str(content)})

    if tool_instructions and not injected:
        out.insert(0, {"role": "system", "content": tool_instructions.strip()})
    return out


def _try_parse_tool_calls(text: str) -> Optional[List[Dict[str, Any]]]:
    """Detect if model output is a tool call JSON."""
    text = text.strip()
    # strip code fences if model wrapped them
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        obj = json.loads(text)
    except Exception:
        # try to locate a JSON object in the text
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start:end+1])
            except Exception:
                return None
        else:
            return None
    if not isinstance(obj, dict) or "tool_calls" not in obj:
        return None
    calls = obj["tool_calls"]
    if not isinstance(calls, list):
        return None
    # normalize
    norm = []
    for i, c in enumerate(calls):
        fn = c.get("function", {})
        name = fn.get("name")
        if not name:
            continue
        args = fn.get("arguments", "{}")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        norm.append({
            "id": c.get("id", f"call_{uuid.uuid4().hex[:8]}_{i}"),
            "type": "function",
            "function": {"name": name, "arguments": args},
        })
    return norm or None


# -----------------------
# Generation
# -----------------------

def _generate_batch_sync(requests, max_new_tokens, temperature, top_p):
    model, tokenizer, processor = load_model()
    start = time.perf_counter()
    chats = [_build_messages(messages, tools) for messages, tools in requests]
    encoded = []
    for chat in chats:
        if processor is not None:
            structured = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in chat]
            item = processor.apply_chat_template(structured, tokenize=True, add_generation_prompt=True,
                                                 return_dict=True, return_tensors="pt")
        else:
            item = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                                 return_dict=True, return_tensors="pt")
        encoded.append(item)
    max_new_tokens = min(max_new_tokens, MAX_NEW_TOKENS)
    lengths = [int(item["input_ids"].shape[-1]) for item in encoded]
    if any(n + max_new_tokens > MAX_CONTEXT_TOKENS for n in lengths):
        raise ValueError(f"Prompt plus output exceeds {MAX_CONTEXT_TOKENS} tokens.")
    width = max(lengths)
    keys = set(encoded[0])
    if any(set(item) != keys for item in encoded):
        raise ValueError("Incompatible batch input fields.")
    padded = {}
    for key in keys:
        values = []
        for item, length in zip(encoded, lengths):
            value = item[key]
            if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape != (1, length):
                if len(encoded) == 1 and isinstance(value, torch.Tensor):
                    values.append(value)
                    continue
                raise ValueError(f"Cannot batch input field {key}.")
            pad = tokenizer.pad_token_id if key == "input_ids" else 0
            if pad is None:
                pad = tokenizer.eos_token_id
            values.append(torch.nn.functional.pad(value, (width - length, 0), value=pad))
        padded[key] = torch.cat(values, dim=0)
    device = model.get_input_embeddings().weight.device
    inputs = {k: v.to(device) for k, v in padded.items()}
    kwargs = dict(**inputs, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                  pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id, use_cache=True)
    if temperature > 0:
        kwargs.update(temperature=temperature, top_p=top_p)
    with torch.inference_mode():
        output = model.generate(**kwargs)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    results = []
    for row, prompt_len in zip(output, lengths):
        generated = row[width:].tolist()
        for i, token_id in enumerate(generated):
            if token_id in eos_ids:
                generated = generated[:i + 1]
                break
        text = tokenizer.decode(generated, skip_special_tokens=True)
        results.append({"text": text, "tool_calls": _try_parse_tool_calls(text),
                        "usage": {"prompt_tokens": prompt_len, "completion_tokens": len(generated),
                                  "total_tokens": prompt_len + len(generated)}})
    print(f"[inference] batch={len(requests)} duration_s={time.perf_counter()-start:.3f} "
          f"completion_tokens={sum(r['usage']['completion_tokens'] for r in results)}", flush=True)
    return results


async def _drain_batches():
    global _scheduler_task
    try:
        while _pending:
            await asyncio.sleep(BATCH_WAIT_MS / 1000)
            first = _pending.popleft()
            batch = [first]
            key = first[0]
            for item in list(_pending):
                if len(batch) >= MAX_BATCH_SIZE:
                    break
                if item[0] == key:
                    _pending.remove(item)
                    batch.append(item)
            batch = [item for item in batch if not item[2].cancelled()]
            if not batch:
                continue
            async with _gpu_lock:
                try:
                    results = await asyncio.to_thread(_generate_batch_sync, [item[1] for item in batch], *key)
                    for item, result in zip(batch, results):
                        if not item[2].done():
                            item[2].set_result(result)
                except Exception:
                    for item in batch:
                        if item[2].done():
                            continue
                        try:
                            result = (await asyncio.to_thread(_generate_batch_sync, [item[1]], *key))[0]
                            if not item[2].done():
                                item[2].set_result(result)
                        except Exception as exc:
                            if not item[2].done():
                                item[2].set_exception(exc)
    finally:
        _scheduler_task = None


async def generate(messages, tools=None, max_new_tokens=MAX_NEW_TOKENS, temperature=0.7, top_p=0.9):
    global _scheduler_task
    if len(_pending) >= _queue_limit:
        raise ValueError("Inference queue is full; retry later.")
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    key = (min(max_new_tokens, MAX_NEW_TOKENS), temperature, top_p)
    _pending.append((key, (messages, tools), future))
    if _scheduler_task is None or _scheduler_task.done():
        _scheduler_task = asyncio.create_task(_drain_batches())
    return await future


# -----------------------
# Streaming generation (live tokens)
# -----------------------

# Streaming requests are collected in FIFO microbatches. The model performs
# one batched generate() call and each decoded row has its own output queue.
_stream_pending = deque()
_stream_task = None
_stream_active = 0
_STREAM_END = object()


class _StreamRequest:
    def __init__(self, messages, tools, max_tokens, temperature, top_p):
        self.messages = messages
        self.tools = tools
        self.max_tokens = min(max_tokens, MAX_NEW_TOKENS)
        self.temperature = temperature
        self.top_p = top_p
        self.loop = asyncio.get_running_loop()
        self.queue = asyncio.Queue()
        self.cancelled = threading.Event()
        self.finished = False

    def emit(self, value):
        if not self.cancelled.is_set():
            self.loop.call_soon_threadsafe(self.queue.put_nowait, value)

    def finish(self, error=None):
        if not self.finished:
            self.finished = True
            self.emit(error if error is not None else _STREAM_END)


class _RowTextStreamer(TextStreamer):
    def __init__(self, tokenizer, request):
        super().__init__(tokenizer, skip_prompt=False, skip_special_tokens=True)
        self.request = request

    def on_finalized_text(self, text, stream_end=False):
        if text:
            self.request.emit(text)
        if stream_end:
            self.request.finish()


class _BatchTextStreamer:
    def __init__(self, tokenizer, requests, eos_ids):
        self.rows = [_RowTextStreamer(tokenizer, request) for request in requests]
        self.requests = requests
        self.eos_ids = eos_ids
        self.prompt_pending = True
        self.steps = 0

    def put(self, value):
        if self.prompt_pending:
            self.prompt_pending = False
            return
        tokens = value.reshape(-1).tolist()
        if len(tokens) != len(self.rows):
            raise RuntimeError("Unexpected streaming batch shape")
        self.steps += 1
        for i, (row, request, token) in enumerate(zip(self.rows, self.requests, tokens)):
            if request.finished:
                continue
            if request.cancelled.is_set() or token in self.eos_ids:
                row.end()
                continue
            row.put(value.reshape(-1)[i:i + 1])
            if self.steps >= request.max_tokens:
                row.end()

    def end(self):
        for row, request in zip(self.rows, self.requests):
            if not request.finished:
                row.end()


class _RowStop(StoppingCriteria):
    def __init__(self, requests, prompt_width):
        self.requests = requests
        self.prompt_width = prompt_width

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids.shape[-1] - self.prompt_width
        return torch.tensor([r.cancelled.is_set() or generated >= r.max_tokens for r in self.requests],
                            dtype=torch.bool, device=input_ids.device)


class _RowSampling(LogitsProcessor):
    """Different session temperatures/top-p values without splitting users by config."""
    def __init__(self, requests):
        self.settings = [(r.temperature, r.top_p) for r in requests]

    def __call__(self, input_ids, scores):
        for index, (temperature, top_p) in enumerate(self.settings):
            row = scores[index:index + 1]
            if temperature <= 0 or top_p <= 0:
                best = row.argmax(dim=-1, keepdim=True)
                row = torch.full_like(row, -float("inf")).scatter_(1, best, 0.0)
            else:
                row = row / temperature
                if top_p < 1:
                    row = TopPLogitsWarper(top_p)(input_ids[index:index + 1], row)
            scores[index:index + 1] = row
        return scores


def _encode_stream_request(processor, tokenizer, request):
    chat = _build_messages(request.messages, request.tools)
    if processor is not None:
        structured = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in chat]
        item = processor.apply_chat_template(structured, tokenize=True, add_generation_prompt=True,
                                             return_dict=True, return_tensors="pt")
    else:
        item = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                            return_dict=True, return_tensors="pt")
    length = int(item["input_ids"].shape[-1])
    if length + request.max_tokens > MAX_CONTEXT_TOKENS:
        raise ValueError(f"Prompt plus output exceeds {MAX_CONTEXT_TOKENS} tokens.")
    return item, length


def _run_stream_group(model, tokenizer, group):
    requests = [entry[0] for entry in group]
    encoded = [entry[1] for entry in group]
    lengths = [entry[2] for entry in group]
    width = max(lengths)
    keys = set(encoded[0])
    if any(set(item) != keys for item in encoded):
        raise ValueError("Incompatible batch input fields.")
    padded = {}
    for key in keys:
        values = []
        for item, length in zip(encoded, lengths):
            value = item[key]
            if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape != (1, length):
                if len(group) == 1 and isinstance(value, torch.Tensor):
                    values.append(value)
                    continue
                raise ValueError(f"Cannot batch input field {key}.")
            pad = tokenizer.pad_token_id if key == "input_ids" else 0
            if pad is None:
                pad = tokenizer.eos_token_id
            values.append(torch.nn.functional.pad(value, (width - length, 0), value=pad))
        padded[key] = torch.cat(values, dim=0)
    device = model.get_input_embeddings().weight.device
    inputs = {k: v.to(device) for k, v in padded.items()}
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    streamer = _BatchTextStreamer(tokenizer, requests, eos_ids)
    settings = {(r.temperature, r.top_p) for r in requests}
    kwargs = dict(**inputs, max_new_tokens=max(r.max_tokens for r in requests),
                  pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                  use_cache=True, streamer=streamer, num_beams=1,
                  stopping_criteria=StoppingCriteriaList([_RowStop(requests, width)]))
    if len(settings) == 1:
        temperature, top_p = next(iter(settings))
        kwargs["do_sample"] = temperature > 0 and top_p > 0
        if kwargs["do_sample"]:
            kwargs.update(temperature=temperature, top_p=top_p)
    else:
        kwargs.update(do_sample=True, temperature=1.0, top_p=1.0,
                      logits_processor=LogitsProcessorList([_RowSampling(requests)]))
    started = time.perf_counter()
    with torch.inference_mode():
        model.generate(**kwargs)
    streamer.end()
    print(f"[streaming] batch={len(group)} duration_s={time.perf_counter()-started:.3f}", flush=True)


def _run_stream_batch(requests):
    model, tokenizer, processor = load_model()
    group = []
    width = max_output = 0
    def flush():
        if group:
            try:
                _run_stream_group(model, tokenizer, group)
            except Exception as exc:
                # Do not retry a partially emitted response; fail only unfinished rows.
                for req, _, _ in group:
                    req.finish(exc)
            group.clear()

    for request in requests:
        if request.cancelled.is_set():
            request.finish()
            continue
        try:
            encoded, length = _encode_stream_request(processor, tokenizer, request)
        except Exception as exc:
            request.finish(exc)
            continue
        new_width = max(width, length)
        new_output = max(max_output, request.max_tokens)
        if group and (len(group) + 1) * (new_width + new_output) > MAX_STREAM_BATCH_TOKENS:
            flush()
            width = max_output = 0
        group.append((request, encoded, length))
        width = max(width, length)
        max_output = max(max_output, request.max_tokens)
    flush()


async def _drain_stream_batches():
    global _stream_task, _stream_active
    try:
        while _stream_pending:
            await asyncio.sleep(STREAM_BATCH_WAIT_MS / 1000)
            batch = []
            while _stream_pending and len(batch) < MAX_STREAM_BATCH_SIZE:
                item = _stream_pending.popleft()
                if not item.cancelled.is_set():
                    batch.append(item)
            if not batch:
                continue
            _stream_active = len(batch)
            try:
                async with _gpu_lock:
                    await asyncio.to_thread(_run_stream_batch, batch)
            except Exception as exc:
                for item in batch:
                    item.finish(exc)
            finally:
                _stream_active = 0
    finally:
        _stream_task = None


async def generate_stream(messages, tools=None, max_new_tokens=MAX_NEW_TOKENS,
                          temperature=0.7, top_p=0.9) -> AsyncGenerator[str, None]:
    """Queue for shared batched GPU generation; stream only this request's row."""
    global _stream_task
    if len(_stream_pending) + _stream_active >= _queue_limit:
        raise ValueError("Streaming queue is full; retry later.")
    request = _StreamRequest(messages, tools, max_new_tokens, temperature, top_p)
    _stream_pending.append(request)
    if _stream_task is None or _stream_task.done():
        _stream_task = asyncio.create_task(_drain_stream_batches())
    try:
        while True:
            value = await request.queue.get()
            if value is _STREAM_END:
                return
            if isinstance(value, Exception):
                raise value
            yield value
    finally:
        request.cancelled.set()
