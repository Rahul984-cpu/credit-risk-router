import asyncio
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
from src.serving.load_test import build_sample_payloads


async def measure(url, payloads):
    transport = httpx.AsyncHTTPTransport(retries=3,limits=httpx.Limits(max_connections=500))
    async with httpx.AsyncClient(transport=transport,timeout=90) as client:
        for _ in range(120):
            try:
                reply = await client.post(url,json=payloads[0])
                reply.raise_for_status()
                break
            except httpx.ConnectError:
                await asyncio.sleep(.25)
        else:
            raise RuntimeError("Server did not start")
        async def score(i,payload):
            start = time.perf_counter()
            try:
                response = await client.post(url,json=payload)
                response.raise_for_status()
                tier = response.json()["tier_used"]
            except httpx.HTTPError as exc:
                return dict(index=i,error=type(exc).__name__)
            return dict(index=i,tier=tier,ms=1000*(time.perf_counter()-start))
        start = time.perf_counter()
        rows = await asyncio.gather(*(score(i,p) for i,p in enumerate(payloads)))
        elapsed = time.perf_counter()-start
    Path("results/http_requests.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    times = [r["ms"] for r in rows if "ms" in r]
    stats = dict(submitted=len(rows),success=len(times),errors=len(rows)-len(times),
                 elapsed_s=elapsed,success_per_s=len(times)/elapsed,
                 client_concurrency_limit=500,transport="localhost TCP, warmed single Uvicorn worker")
    if times:
        stats.update(zip(["p50_ms","p95_ms","p99_ms"],np.percentile(times,[50,95,99])))
    Path("results/http_metrics.json").write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=="__main__":
    payloads = build_sample_payloads(Path("."),500)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    server = subprocess.Popen([sys.executable,"-m","uvicorn","src.serving.app:app","--host","127.0.0.1",
                               "--port",str(port),"--no-access-log","--backlog","2048"])
    try:
        asyncio.run(measure(f"http://127.0.0.1:{port}/v1/score",payloads))
    finally:
        server.terminate()
        server.wait()
