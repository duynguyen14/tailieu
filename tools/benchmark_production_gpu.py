"""Benchmark native GPU debug API with real PDFs and sampled GPU/host RAM usage."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from app.core.config import Settings


def memory_sample(gpu: int) -> dict:
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-gpu=memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    )
    used, total, utilization = (float(value.strip()) for value in result.strip().split(","))
    row = {
        "at_unix": time.time(),
        "gpu_used_mib": used,
        "gpu_total_mib": total,
        "gpu_utilization_percent": utilization,
    }
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        values = {
            line.split(":")[0]: int(line.split()[1]) for line in meminfo.read_text().splitlines()
        }
        row["host_ram_used_mib"] = (values["MemTotal"] - values["MemAvailable"]) / 1024
        row["host_ram_available_mib"] = values["MemAvailable"] / 1024
    return row


def send(client: httpx.Client, url: str, path: Path) -> dict:
    started = time.perf_counter()
    row = {"file": path.name, "status": None}
    try:
        with path.open("rb") as stream:
            response = client.post(url, files={"file": (path.name, stream, "application/pdf")})
        row["status"] = response.status_code
        payload = response.json()
        if response.status_code == 200:
            from app.schemas.production_extraction import ProductionExtractionResponse

            validated = ProductionExtractionResponse.model_validate(payload)
            output = validated.multi_source_output
            row.update(
                valid_debug_schema=True,
                timings=payload["timings"],
                pages=payload["page_count"],
                applicants=len(output.applicants) if output else None,
                warnings=payload.get("warnings", []),
                output_sha256=hashlib.sha256(
                    json.dumps(
                        payload.get("multi_source_output"), sort_keys=True, ensure_ascii=False
                    ).encode()
                ).hexdigest(),
            )
        else:
            row["error"] = str(payload.get("detail", "HTTP error"))[:500]
    except Exception as exc:
        row["error"] = str(exc)[:500]
    row["client_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return row


def summarize(rows: list[dict]) -> dict:
    latencies = sorted(
        row["client_ms"] for row in rows if row["status"] == 200 and row.get("valid_debug_schema")
    )
    return {
        "requests": len(rows),
        "status_counts": dict(Counter(str(row["status"]) for row in rows)),
        "valid_responses": len(latencies),
        "mean_ms": statistics.mean(latencies) if latencies else None,
        "p50_ms": statistics.median(latencies) if latencies else None,
        "p95_ms": latencies[max(0, math.ceil(len(latencies) * 0.95) - 1)] if latencies else None,
        "max_ms": max(latencies) if latencies else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, default=10, help="Distinct PDFs; no automatic repetition"
    )
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 5, 10])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0, help="Physical nvidia-smi GPU index")
    parser.add_argument("--url", default="http://127.0.0.1:28002/api/v1/document-extractions/debug")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--output", type=Path, default=Path("output/benchmark-single-gpu.json"))
    args = parser.parse_args()
    if (
        args.limit < 1
        or args.warmup < 0
        or args.gpu < 0
        or args.timeout <= 0
        or min(args.concurrency) < 1
    ):
        parser.error("Invalid limit, warmup, GPU, timeout or concurrency")
    files = sorted(
        path for path in args.pdf_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf"
    )[: args.limit]
    if not files:
        parser.error("No PDFs found")
    if len(files) < args.limit:
        print(
            f"Only {len(files)} distinct PDFs found (requested {args.limit}); "
            "none will be repeated."
        )
    settings = Settings()
    headers = (
        {settings.production_api_key_header: settings.production_api_key}
        if settings.production_api_key
        else {}
    )
    # Fail before uploading if GPU monitoring is unavailable.
    initial = memory_sample(args.gpu)
    stop = threading.Event()
    samples = [initial]
    monitor_errors = []
    stages = []
    report = {
        "url": args.url,
        "gpu_index": args.gpu,
        "pdf_count": len(files),
        "warmup_excluded": args.warmup,
        "stages": stages,
        "memory_samples": samples,
        "monitor_errors": monitor_errors,
        "note": "Host RAM is system-wide. GPU peaks are sampled, not guaranteed transient peaks. "
        "HTTP errors are not retried. Output hashes do not measure extraction accuracy.",
    }

    def monitor():
        while not stop.wait(0.5):
            try:
                samples.append(memory_sample(args.gpu))
            except Exception as exc:
                monitor_errors.append(str(exc)[:200])

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        with httpx.Client(
            headers=headers,
            timeout=args.timeout,
            trust_env=False,
            limits=httpx.Limits(max_connections=max(args.concurrency)),
        ) as client:
            for _ in range(args.warmup):
                warmup = send(client, args.url, files[0])
                if warmup["status"] != 200 or not warmup.get("valid_debug_schema"):
                    raise RuntimeError(f"Warmup failed: {warmup}")
            for concurrency in args.concurrency:
                rows = []
                stage = {"concurrency": concurrency, "results": rows}
                stages.append(stage)
                sample_start = len(samples)
                started = time.perf_counter()
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = [pool.submit(send, client, args.url, path) for path in files]
                    for future in as_completed(futures):
                        row = future.result()
                        rows.append(row)
                        print(
                            json.dumps({"concurrency": concurrency, **row}, ensure_ascii=False),
                            flush=True,
                        )
                stage.update(
                    summarize(rows), wall_ms=round((time.perf_counter() - started) * 1000, 3)
                )
                samples.append(memory_sample(args.gpu))
                stage["gpu_peak_used_mib"] = max(
                    sample["gpu_used_mib"] for sample in samples[sample_start:]
                )
                print(
                    "STAGE",
                    json.dumps({k: v for k, v in stage.items() if k != "results"}),
                    flush=True,
                )
    finally:
        stop.set()
        thread.join(timeout=6)
        report["gpu_peak_used_mib"] = max(sample["gpu_used_mib"] for sample in samples)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Benchmark saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
