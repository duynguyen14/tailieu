import pytest

from tools.benchmark_production_gpu import send, summarize
from tools.run_single_gpu_production import Service, build_plan, wait_ready


def test_plan_remaps_all_cuda_ids_and_internal_urls():
    services, env = build_plan(
        {
            "SINGLE_GPU_ID": "1",
            "OCR_RUNTIME_GPU_DEVICE_ID": "4",
            "PRODUCTION_GPU_DEVICE_ID": "3",
            "SINGLE_GPU_OCR_PORT": "29001",
        }
    )
    assert env["OCR_RUNTIME_GPU_DEVICE_ID"] == env["PRODUCTION_GPU_DEVICE_ID"] == "0"
    assert env["PASSPORT_MRZ_OCR_GPU_DEVICE_ID"] == "0"
    assert env["PRODUCTION_OCR_SERVICE_URL"] == "http://127.0.0.1:29001/internal/v1/ocr"
    assert env["PRODUCTION_STUDENT_API_BASE_URL"] == "http://127.0.0.1:28005/v1"
    assert env["PRODUCTION_SPLIT_RUNTIME"] == "true"
    assert env["OCR_RUNTIME_ALLOW_CPU_FALLBACK"] == "false"
    vllm = next(service for service in services if service.name == "vllm")
    assert vllm.command[vllm.command.index("--gpu-memory-utilization") + 1] == "0.4"
    assert vllm.command[vllm.command.index("--max-num-seqs") + 1] == "4"
    assert all(
        service.command[service.command.index("--host") + 1] == "127.0.0.1" for service in services
    )


@pytest.mark.parametrize(
    "env",
    [
        {"SINGLE_GPU_OCR_PORT": "28005"},
        {"VLLM_GPU_MEMORY_UTILIZATION": "1"},
        {"SINGLE_GPU_API_PORT": "0"},
    ],
)
def test_plan_rejects_conflicting_or_invalid_resource_settings(env):
    with pytest.raises(ValueError):
        build_plan(env)


def test_readiness_stops_immediately_when_child_exits():
    class Exited:
        returncode = 3

        def poll(self):
            return self.returncode

    with pytest.raises(RuntimeError, match="exited with code 3"):
        wait_ready(Service("ocr", [], 28001, "/readiness"), Exited(), 10)


def test_public_binding_exposes_only_the_api():
    services, _ = build_plan({"SINGLE_GPU_API_HOST": "0.0.0.0"})
    for service in services:
        host = service.command[service.command.index("--host") + 1]
        assert host == ("0.0.0.0" if service.name == "api" else "127.0.0.1")
    with pytest.raises(ValueError, match="SINGLE_GPU_API_HOST"):
        build_plan({"SINGLE_GPU_API_HOST": "untrusted-host"})


def test_summary_does_not_count_busy_or_invalid_json_as_success():
    rows = [
        {"status": 200, "valid_debug_schema": True, "client_ms": 100},
        {"status": 200, "valid_debug_schema": True, "client_ms": 200},
        {"status": 429, "client_ms": 2},
        {"status": 200, "client_ms": 1},
    ]
    summary = summarize(rows)
    assert summary["requests"] == 4
    assert summary["valid_responses"] == 2
    assert summary["mean_ms"] == 150
    assert summary["p95_ms"] == 200
    assert summary["status_counts"]["429"] == 1


def test_benchmark_records_http_busy_without_retry(tmp_path):
    import httpx

    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, json={"detail": "The GPU extraction worker is busy."})

    path = tmp_path / "scan.pdf"
    path.write_bytes(b"%PDF-fake-test-only")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        row = send(client, "http://test/debug", path)
    assert row["status"] == 429
    assert "busy" in row["error"]
    assert len(calls) == 1


def test_readiness_waits_for_ready_flag_not_just_http_200(monkeypatch):
    import io

    import tools.run_single_gpu_production as launcher

    responses = iter([b'{"ready": false}', b'{"ready": true}'])
    calls = []

    class Running:
        def poll(self):
            return None

    class Opener:
        def open(self, url, timeout):
            calls.append(url)
            return io.BytesIO(next(responses))

    monkeypatch.setattr(launcher.urllib.request, "build_opener", lambda *_: Opener())
    monkeypatch.setattr(launcher.time, "sleep", lambda _: None)
    wait_ready(Service("ocr", [], 28001, "/readiness"), Running(), 10)
    assert len(calls) == 2


def test_benchmark_does_not_accept_invalid_schema_even_with_http_200(tmp_path):
    import httpx

    path = tmp_path / "scan.pdf"
    path.write_bytes(b"%PDF-fake-test-only")
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"timings": {}}))
    ) as client:
        row = send(client, "http://test/debug", path)
    assert row["status"] == 200
    assert "error" in row
    assert summarize([row])["valid_responses"] == 0
