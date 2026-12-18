"""Run against an authorized warm endpoint; consumes GPU time."""
import argparse
import asyncio
import json
import os
import time
import websockets

async def main(args):
    key = os.getenv("RUNPOD_API_KEY")
    headers = {"Authorization": "Bearer " + key} if key else None
    start = time.perf_counter()
    ready = asyncio.Event()
    count = 0
    lock = asyncio.Lock()
    async def one(i):
        nonlocal count
        async with websockets.connect(args.url, additional_headers=headers, open_timeout=120) as ws:
            await ws.send(json.dumps({"type":"init", "max_tokens":args.tokens, "temperature":0.5}))
            ack = json.loads(await ws.recv())
            if ack.get("type") != "initialized":
                raise RuntimeError("Initialization failed: " + str(ack))
            async with lock:
                count += 1
                if count == args.users:
                    ready.set()
            await ready.wait()
            await asyncio.sleep(i * args.stagger_ms / 1000)
            sent = time.perf_counter()
            await ws.send(json.dumps({"type":"chat", "messages":[{"role":"user","content":
                f"Student {i+1}: explain one application of photosynthesis, then give four detailed examples."}]}))
            first = None
            chunks = 0
            chars = 0
            while True:
                event = json.loads(await ws.recv())
                if event.get("type") == "error":
                    raise RuntimeError(str(event.get("detail")))
                if event.get("type") == "delta" and event.get("content"):
                    if first is None:
                        first = time.perf_counter()
                    chunks += 1
                    chars += len(event["content"])
                if event.get("type") == "done":
                    if first is None:
                        raise RuntimeError("No text streamed")
                    end = time.perf_counter()
                    return {"user":i+1, "dispatch_ms":round((sent-start)*1000,2),
                        "first_delta_ms":round((first-sent)*1000,2),
                        "first_delta_offset_ms":round((first-start)*1000,2),
                        "done_offset_ms":round((end-start)*1000,2),
                        "total_ms":round((end-sent)*1000,2),"chunks":chunks,"characters":chars}
    async with asyncio.timeout(240):
        results = await asyncio.gather(*(one(i) for i in range(args.users)), return_exceptions=True)
    rows = [r if isinstance(r,dict) else {"error":str(r)} for r in results]
    valid = [r for r in rows if "first_delta_ms" in r]
    print(json.dumps({"users":args.users, "successes":len(valid), "stagger_ms":args.stagger_ms,
        "all_first_before_first_done":bool(valid) and max(r["first_delta_offset_ms"] for r in valid) < min(r["done_offset_ms"] for r in valid),
        "samples":rows},indent=2))
    if len(valid) != args.users:
        raise SystemExit(1)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url",required=True)
    p.add_argument("--users", type=int, choices=[10,20], default=10)
    p.add_argument("--tokens",type=int,default=128)
    p.add_argument("--stagger-ms",type=int,default=100)
    args = p.parse_args()
    if not 1 <= args.tokens <= 512 or not 0 <= args.stagger_ms <= 2000:
        p.error("Invalid benchmark limits")
    asyncio.run(main(args))
