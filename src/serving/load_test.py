import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from scripts.download_and_prepare import prepare_data
from src.data.preprocess import chronological_split, load_and_clean_loans
from src.serving.app import STATE, app


def build_sample_payloads(root: Path, count: int = 500) -> list[dict]:
    prepare_data(root)
    df = load_and_clean_loans(root)
    _, _, test_df = chronological_split(df)
    fields = [
        "loan_amnt",
        "term",
        "int_rate",
        "sub_grade",
        "emp_length",
        "home_ownership",
        "annual_inc",
        "dti",
        "fico_range_low",
        "inq_last_6mths",
        "revol_util",
        "zip_code",
        "emp_title",
        "title",
        "desc",
    ]
    subset = test_df[fields].head(count)
    return subset.to_dict(orient="records")


async def fire_concurrent_requests(payloads: list[dict], concurrency: int = 50) -> dict:
    STATE.ensure_loaded()
    semaphore = asyncio.Semaphore(concurrency)
    transport = httpx.ASGITransport(app=app)
    latencies_ms = []
    tier3_count = 0

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        async def send_one(item: dict) -> tuple[float, bool]:
            async with semaphore:
                t0 = perf_counter()
                resp = await client.post("/v1/score", json=item)
                elapsed_ms = (perf_counter() - t0) * 1000.0
                resp.raise_for_status()
                body = resp.json()
                return elapsed_ms, body["tier_used"] == "TIER3_TEXT_FUSION"

        results = await asyncio.gather(*(send_one(p) for p in payloads))

    for ms, used_t3 in results:
        latencies_ms.append(ms)
        if used_t3:
            tier3_count += 1

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "total_requests": len(payloads),
        "tier3_escalation_rate": round(tier3_count / max(1, len(payloads)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


def run_load_test(root: Path = Path("."), num_requests: int = 500) -> dict:
    payloads = build_sample_payloads(root, count=num_requests)
    stats = asyncio.run(fire_concurrent_requests(payloads))
    out_path = root / "results" / "load_test_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[2]
    report = run_load_test(root_dir, num_requests=500)
    print(json.dumps(report, indent=2))
