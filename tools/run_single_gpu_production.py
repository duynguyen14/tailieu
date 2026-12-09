"""Run the native Linux extraction stack on one GPU, without changing .env."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Service:
    name: str
    command: list[str]
    port: int
    readiness_path: str


def integer(env: dict[str, str], key: str, default: int, maximum: int) -> int:
    value = int(env.get(key, str(default)))
    if not 1 <= value <= maximum:
        raise ValueError(f"{key} must be between 1 and {maximum}")
    return value


def build_plan(env: dict[str, str]) -> tuple[list[Service], dict[str, str]]:
    """Ports and visible-device remapping are kept consistent in every process."""
    ports = {
        name: integer(env, f"SINGLE_GPU_{name.upper()}_PORT", port, 65535)
        for name, port in (("vllm", 28005), ("mrz", 28007), ("ocr", 28001), ("api", 28002))
    }
    form_enabled = env.get('PRODUCTION_VISA_FORM_ENABLED', 'false').lower() in {'true', '1', 'yes'}
    if form_enabled:
        ports['visa_form'] = integer(env, 'SINGLE_GPU_VISA_FORM_PORT', 28008, 65535)
    if len(set(ports.values())) != len(ports):
        raise ValueError("The service ports must be distinct")
    utilization = float(env.get("VLLM_GPU_MEMORY_UTILIZATION", "0.40"))
    if not 0 < utilization < 1:
        raise ValueError("VLLM_GPU_MEMORY_UTILIZATION must be between 0 and 1")
    max_seqs = integer(env, "VLLM_MAX_NUM_SEQS", 4, 1024)
    max_len = integer(env, "VLLM_MAX_MODEL_LEN", 8192, 131072)
    api_prefix = "/" + env.get("API_PREFIX", "/api/v1").strip("/")
    api_host = env.get("SINGLE_GPU_API_HOST", "127.0.0.1").strip()
    if api_host not in {"127.0.0.1", "0.0.0.0"}:
        raise ValueError("SINGLE_GPU_API_HOST must be 127.0.0.1 or 0.0.0.0")
    model = env.get("PRODUCTION_STUDENT_MODEL_DIR") or str(
        ROOT / "output/student_extractor_qwen3_1_7b_augmented_v9/merged_model"
    )
    model_name = env.get("PRODUCTION_STUDENT_API_MODEL") or "student-extractor"
    overrides = {
        "OCR_RUNTIME_DEVICE": "cuda",
        "OCR_RUNTIME_GPU_DEVICE_ID": "0",
        "OCR_RUNTIME_ALLOW_CPU_FALLBACK": "false",
        "PRODUCTION_GPU_DEVICE_ID": "0",
        "PRODUCTION_OCR_CLASSIFIER_DEVICE": "cpu",
        "PASSPORT_MRZ_DETECTOR_DEVICE": "cpu",
        "PASSPORT_MRZ_OCR_DEVICE": "cuda",
        "PASSPORT_MRZ_OCR_GPU_DEVICE_ID": "0",
        "PASSPORT_MRZ_SERVICE_ENABLED": "true",
        "PASSPORT_MRZ_PRELOAD_MODELS": "true",
        "PASSPORT_MRZ_WARMUP_MODELS": "true",
        "PRODUCTION_PASSPORT_SERVICE_ENABLED": "true",
        "PRODUCTION_OCR_SERVICE_ENABLED": "true",
        "PRODUCTION_EXTRACTION_ENABLED": "true",
        "PRODUCTION_SPLIT_RUNTIME": "true",
        "PRODUCTION_WARMUP_MODELS": "true",
        "PRODUCTION_REQUIRE_GPU": "true",
        "PRODUCTION_OCR_SERVICE_URL": f"http://127.0.0.1:{ports['ocr']}/internal/v1/ocr",
        "PRODUCTION_PASSPORT_SERVICE_URL": f"http://127.0.0.1:{ports['mrz']}/internal/v1/passports",
        "PRODUCTION_STUDENT_API_BASE_URL": f"http://127.0.0.1:{ports['vllm']}/v1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "VISA_FORM_GPU_DEVICE_ID": "0",
    }
    if form_enabled:
        overrides['PRODUCTION_VISA_FORM_SERVICE_URL'] = f"http://127.0.0.1:{ports['visa_form']}/internal/v1/visa-forms"
    services = []
    for name, module, readiness in (
        ("mrz", "app.passport_mrz_main:app", "/internal/v1/passports/readiness"),
        *(([("visa_form", "app.visa_form_main:app", "/internal/v1/visa-forms/readiness")]) if form_enabled else []),
        ("ocr", "app.production_ocr_main:app", "/internal/v1/ocr/readiness"),
        ("vllm", "vllm.entrypoints.openai.api_server", "/v1/models"),
        ("api", "app.production_main:app", f"{api_prefix}/document-extractions/readiness"),
    ):
        default_python = (
            ".venv-vllm-032/bin/python"
            if name == "vllm"
            else (".venv-student/bin/python" if name == "api" else ".venv-ocr/bin/python")
        )
        python = str(ROOT / env.get(f"SINGLE_GPU_{name.upper()}_PYTHON", default_python))
        if name == "vllm":
            command = [
                python,
                "-m",
                module,
                "--model",
                model,
                "--served-model-name",
                model_name,
                "--dtype",
                "bfloat16",
                "--max-model-len",
                str(max_len),
                "--max-num-seqs",
                str(max_seqs),
                "--gpu-memory-utilization",
                str(utilization),
                "--enable-prefix-caching",
                "--generation-config",
                "vllm",
                "--host",
                "127.0.0.1",
                "--port",
                str(ports[name]),
            ]
        else:
            command = [
                python,
                "-m",
                "uvicorn",
                module,
                "--host",
                api_host if name == "api" else "127.0.0.1",
                "--port",
                str(ports[name]),
                "--workers",
                "1",
            ]
        services.append(Service(name, command, ports[name], readiness))
    return services, overrides


def gpu_info(index: int) -> dict:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-gpu=uuid,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    uuid, name, total, free = [part.strip() for part in output.split(",")]
    return {"uuid": uuid, "name": name, "total_mib": float(total), "free_mib": float(free)}


def wait_ready(service: Service, process: subprocess.Popen, timeout: int) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{service.port}{service.readiness_path}"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{service.name} exited with code {process.returncode}; see its log")
        try:
            with opener.open(url, timeout=3) as response:
                payload = json.load(response)
            if payload.get("data") if service.name == "vllm" else payload.get("ready"):
                return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f"{service.name} readiness timed out after {timeout}s")


def stop_children(children: list[subprocess.Popen]) -> None:
    # Only groups created by this launcher are signalled; never kill port owners.
    for process in reversed(children):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 10
    for process in reversed(children):
        try:
            process.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=ROOT / "deploy/single-gpu.env.example")
    parser.add_argument(
        "--dry-run", action="store_true", help="Show the plan; no GPU query or service start"
    )
    args = parser.parse_args()
    profile = args.profile.resolve()
    if not profile.is_file():
        parser.error(f"Profile not found: {profile}")
    env = {**dotenv_values(ROOT / ".env"), **os.environ, **dotenv_values(profile)}
    env = {key: str(value) for key, value in env.items() if value is not None}
    services, overrides = build_plan(env)
    index = int(env.get("SINGLE_GPU_ID", "0"))
    if index < 0:
        parser.error("SINGLE_GPU_ID cannot be negative")
    timeout = integer(env, "SINGLE_GPU_STARTUP_TIMEOUT_SECONDS", 600, 3600)
    print(
        f"Physical GPU index: {index}; logical CUDA device: 0; VRAM budget: "
        f"{env.get('VLLM_GPU_MEMORY_UTILIZATION', '0.40')}",
        flush=True,
    )
    for service in services:
        print(f"{service.name}: {service.command}", flush=True)
    if args.dry_run:
        print("DRY RUN: no files, GPU queries, models or services were started.")
        return
    if sys.platform != "linux":
        parser.error("Service startup is Linux-only; use --dry-run to inspect elsewhere")
    for service in services:
        if not Path(service.command[0]).is_file():
            parser.error(
                f"Python not found: {service.command[0]}; edit its SINGLE_GPU_*_PYTHON setting"
            )
        with socket.socket() as listener:
            # Recently stopped HTTP services leave TIME_WAIT connections. They
            # must not be mistaken for another listening service during restart.
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", service.port))
    info = gpu_info(index)
    needed = info["total_mib"] * float(env.get("VLLM_GPU_MEMORY_UTILIZATION", "0.40")) + 4096
    if info["free_mib"] < needed:
        parser.error(
            f"GPU {index} has {info['free_mib']:.0f} MiB free; require at least {needed:.0f} "
            "for this trial. Existing GPU workloads were NOT stopped. Select a free GPU first."
        )
    # UUID avoids ambiguity between nvidia-smi index order and CUDA enumeration.
    env.update(overrides, CUDA_VISIBLE_DEVICES=info["uuid"])
    log_dir = ROOT / "output/single_gpu_runtime" / time.strftime("%Y%m%d-%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=False)
    (log_dir / "gpu.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    children = []

    def terminate(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        for service in services:
            path = log_dir / f"{service.name}-{service.port}.log"
            with path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    service.command,
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            children.append(process)
            print(f"Starting {service.name}: pid={process.pid} log={path}", flush=True)
            wait_ready(service, process, timeout)
            print(f"Ready: {service.name}", flush=True)
        print(f"All ready on {info['name']} ({info['uuid']}). Logs: {log_dir}", flush=True)
        print(
            f"Debug: http://127.0.0.1:{services[-1].port}"
            f"{env.get('API_PREFIX', '/api/v1')}/document-extractions/debug",
            flush=True,
        )
        while True:
            for service, process in zip(services, children, strict=True):
                if process.poll() is not None:
                    raise RuntimeError(f"{service.name} stopped; see {log_dir}")
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping this launcher's services...", flush=True)
    finally:
        stop_children(children)


if __name__ == "__main__":
    main()
