# Qwen3.5-4B continuous batching (candidate deployment)
 
This branch replaces the text inference backend while keeping the existing REST and
/ws/chat routes, per-socket init/configure, prompts, token settings and tool JSON
contract. Both REST and WS use the same private vLLM engine; new requests can enter
its decode scheduler between iterations. The voice gateway is not modified.
 
## RunPod
- Build this branch's root Dockerfile. It uses the pinned vLLM 0.32.0 image,
  not the old requirements.txt (legacy Transformers stack).
- Model: Qwen/Qwen3.5-4B; weights are the third-party AWQ derivative
  axteam/Qwen3.5-4B-AWQ-4bit (compressed-tensors; not an official Qwen quant).
  Review and pin MODEL_REVISION to the checkpoint commit before production.
- Use a CUDA 13 compatible driver and supported NVIDIA GPU; target 16 GB first,
  then a 24 GB GPU if cache slots or kernels fail. Actual memory must be measured.
- Load Balancer; public PORT and PORT_HEALTH 8000. /ping returns 204 during
  initialization and 200 once the private engine is healthy. Private port 8001
  is loopback-only. Set startup timeout to allow model downloads.
- If attached to a network volume, set HF_HOME to its persistent writable cache
  (e.g. /runpod-volume/huggingface); without one downloads may recur.
- Remove old Gemma MODEL_ID, QUANT_MODE, MAX_CONCURRENCY and stale model/cache
  overrides, or explicitly set the values below. Do not replace the working
  endpoint until a canary passes. RunPod Model Store selection, if used, must
  match the new weights. Keep secrets private. One active worker only if budget
  allows; idle timeout 180 seconds is a reasonable starting point.
 
| Environment | Starting value |
|---|---|
| MODEL_ID | Qwen/Qwen3.5-4B |
| MODEL_WEIGHTS | axteam/Qwen3.5-4B-AWQ-4bit |
| QUANT_MODE | 4bit (descriptive; quantization comes from checkpoint) |
| MAX_CONTEXT_TOKENS | 4096 |
| MAX_NEW_TOKENS | 512 |
| MAX_CONCURRENCY | 20 (scheduler cap, not tested capacity) |
| MAX_PENDING_REQUESTS | 64 |
| VLLM_MAX_BATCHED_TOKENS | 4096 |
| VLLM_GPU_MEMORY_UTILIZATION | 0.88 |
| VLLM_ENFORCE_EAGER | 0 (set 1 to diagnose graph memory issues) |
 
The model is text-only at runtime; thinking is disabled for direct responses.
Caller-specific prompts and output limits remain dynamic. Token budgets include
input plus output. The old tool JSON prompt contract remains supported; tool
requests emit a final parsed result instead of streaming partial tool JSON.
 
## Test
CPU-only mock tests: `python -m unittest -v test_qwen_adapter.py`.
They check overlapping 20 staggered calls, session isolation, REST tool schema
and truncated streams, not model or GPU throughput.
 
For real measurements, after /ping is healthy and a warmup request succeeds:
 
```sh
python -m pip install 'websockets>=14,<17'
# Set RUNPOD_API_KEY securely in your environment.
python benchmark_qwen_ws.py --url wss://YOUR_ENDPOINT.api.runpod.ai/ws/chat --users 10 --stagger-ms 100
python benchmark_qwen_ws.py --url wss://YOUR_ENDPOINT.api.runpod.ai/ws/chat --users 20 --stagger-ms 100
```
 
Measure per-user first visible delta (not necessarily first token), completion
time, errors, aggregate throughput, and peak GPU memory. Compare with real
PDF/RAG workloads and different context lengths. A true concurrency test should
show later requests receiving deltas while earlier requests remain active;
short completions can finish before the last staggered request is dispatched.
 
Qwen model card: https://huggingface.co/Qwen/Qwen3.5-4B
Quantized model card: https://huggingface.co/axteam/Qwen3.5-4B-AWQ-4bit
Existing API wire protocol: libAi_API_README.md (old model and performance numbers
do not apply to this candidate).
 
GPU build, weights loading, public ingress and actual concurrency are unverified.
