from __future__ import annotations

import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.production_main import create_production_app


def _sample_png_bytes(width: int = 320, height: int = 440) -> bytes:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self) -> dict:
        return self._payload


class _FakeHttpxClient:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def post(self, url: str, json: dict):
        assert url.endswith("/jobs")
        assert len(json["pages"]) == 1
        return _FakeResponse(200, {"job_id": "job-123", "request_id": json["request_id"]})

    def get(self, url: str):
        assert url.endswith("/jobs/job-123")
        return _FakeResponse(
            200,
            {
                "request_id": "req-1",
                "pages": [
                    {
                        "page_number": 1,
                        "fields": [
                            {
                                "field_code": "full_name",
                                "bbox": [10, 20, 200, 50],
                                "crop_bbox": [2, 12, 208, 58],
                                "detector_confidence": 0.96123,
                                "raw_text": ": NGUYEN VAN A",
                                "tokens": [
                                    {"text": "NGUYEN", "confidence": 0.95, "bbox": [10, 20, 80, 50]},
                                    {"text": "VAN", "confidence": 0.91, "bbox": [85, 20, 140, 50]},
                                    {"text": "A", "confidence": 0.90, "bbox": [145, 20, 190, 50]},
                                ],
                            },
                            {
                                "field_code": "passport_number",
                                "bbox": [10, 80, 180, 110],
                                "crop_bbox": [2, 72, 188, 118],
                                "detector_confidence": 0.942,
                                "raw_text": ": AA1138080",
                                "tokens": [
                                    {"text": "AA1138080", "confidence": 0.93, "bbox": [10, 80, 180, 110]}
                                ],
                            },
                            {
                                "field_code": "entry_date",
                                "bbox": [10, 120, 180, 150],
                                "crop_bbox": [2, 112, 188, 158],
                                "detector_confidence": 0.91,
                                "raw_text": "12/10/2026",
                                "tokens": [
                                    {"text": "12/10/2026", "confidence": 0.89, "bbox": [10, 120, 180, 150]}
                                ],
                            },
                        ],
                        "missing_fields": ["contact_email"],
                        "warnings": [],
                    }
                ],
                "processing": {"total_ms": 120.0},
                "warnings": [],
            },
        )


def test_visa_form_extraction_compact_multipart_and_json(monkeypatch):
    import app.api.visa_form_extraction_routes as mod

    monkeypatch.setattr(mod.httpx, "Client", _FakeHttpxClient)

    settings = Settings(
        production_extraction_enabled=False,
        production_api_key="test-secret-key",
        production_visa_form_enabled=True,
        production_visa_form_service_url="http://127.0.0.1:8008/internal/v1/visa-forms",
    )
    app = create_production_app(settings)
    client = TestClient(app)
    png_bytes = _sample_png_bytes(320, 440)

    # 1. Missing API key -> 401
    r_unauth = client.post(
        "/api/v1/visa-form-extractions",
        files={"file": ("form.png", png_bytes, "image/png")},
    )
    assert r_unauth.status_code == 401

    # 2. Multipart PNG upload -> compact Type A response
    r_ok = client.post(
        "/api/v1/visa-form-extractions",
        headers={"X-API-Key": "test-secret-key"},
        files={"file": ("form.png", png_bytes, "image/png")},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["filename"] == "form.png"
    assert data["page_count"] == 1
    assert len(data["pages"]) == 1
    page = data["pages"][0]
    assert page["page_width"] == 320
    assert page["page_height"] == 440
    assert page["missing_fields"] == ["contact_email"]
    assert page["fields"]["full_name"]["value"] == "NGUYEN VAN A"
    assert page["fields"]["full_name"]["raw_text"] == ": NGUYEN VAN A"
    assert page["fields"]["full_name"]["confidence"] == 0.92
    assert page["fields"]["full_name"]["detector_confidence"] == 0.9612
    assert page["fields"]["full_name"]["bbox"] == [10, 20, 200, 50]
    assert page["fields"]["passport_number"]["value"] == "AA1138080"
    assert page["fields"]["entry_date"]["value"] == "2026-10-12"

    # 3. JSON base64 upload
    r_json = client.post(
        "/api/v1/visa-form-extractions",
        headers={"X-API-Key": "test-secret-key"},
        json={
            "filename": "form_b64.png",
            "image_base64": base64.b64encode(png_bytes).decode("ascii"),
        },
    )
    assert r_json.status_code == 200
    assert r_json.json()["pages"][0]["fields"]["passport_number"]["value"] == "AA1138080"
