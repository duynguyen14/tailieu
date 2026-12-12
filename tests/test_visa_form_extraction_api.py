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


def _make_fake_client(page_type: str, rotation_angle: int = 0, call_log: list[str] | None = None):
    class _FakeHttpxClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def post(self, url: str, json: dict | None = None, files: dict | None = None):
            if call_log is not None:
                call_log.append(f"POST {url}")
            if url.endswith("/page-classifications"):
                assert files is not None
                return _FakeResponse(
                    200,
                    {
                        "pages": [
                            {
                                "page_number": 1,
                                "predicted_type": page_type,
                                "confidence": 0.985,
                                "rotation_angle": rotation_angle,
                                "width": 440 if rotation_angle in (90, 270) else 320,
                                "height": 320 if rotation_angle in (90, 270) else 440,
                                "image_base64": base64.b64encode(_sample_png_bytes(440, 320)).decode("ascii"),
                            }
                        ]
                    },
                )
            if url.endswith("/jobs"):
                assert json is not None and len(json["pages"]) == 1
                return _FakeResponse(200, {"job_id": "job-123", "request_id": json["request_id"]})
            raise AssertionError(f"Unexpected POST url: {url}")

        def get(self, url: str):
            if call_log is not None:
                call_log.append(f"GET {url}")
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
                            ],
                            "missing_fields": ["contact_email"],
                            "warnings": [],
                        }
                    ],
                    "processing": {"total_ms": 120.0},
                    "warnings": [],
                },
            )

    return _FakeHttpxClient


def test_visa_form_extraction_with_classification_and_rotation(monkeypatch):
    import app.api.visa_form_extraction_routes as mod

    settings = Settings(
        production_extraction_enabled=False,
        production_api_key="test-secret-key",
        production_ocr_service_url="http://127.0.0.1:8001/internal/v1/ocr",
        production_visa_form_enabled=True,
        production_visa_form_service_url="http://127.0.0.1:8008/internal/v1/visa-forms",
    )
    app = create_production_app(settings)
    client = TestClient(app)
    png_bytes = _sample_png_bytes(320, 440)

    # 1. Unauthorized -> 401
    r_unauth = client.post(
        "/api/v1/visa-form-extractions",
        files={"file": ("form.png", png_bytes, "image/png")},
    )
    assert r_unauth.status_code == 401

    # 2. Rotated 90-degree VISA_APPLICATION_FORM -> rotated upright (440x320) & read via :8008
    calls_vf: list[str] = []
    monkeypatch.setattr(mod.httpx, "Client", _make_fake_client("VISA_APPLICATION_FORM", 90, calls_vf))
    r_ok = client.post(
        "/api/v1/visa-form-extractions",
        headers={"X-API-Key": "test-secret-key"},
        files={"file": ("form.png", png_bytes, "image/png")},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["page_count"] == 1
    assert data["visa_form_page_count"] == 1
    page = data["pages"][0]
    assert page["is_visa_form"] is True
    assert page["page_type"] == "VISA_APPLICATION_FORM"
    assert page["classification_confidence"] == 0.985
    assert page["rotation_angle"] == 90
    assert page["page_width"] == 440
    assert page["page_height"] == 320
    assert page["fields"]["full_name"]["value"] == "NGUYEN VAN A"
    assert page["fields"]["passport_number"]["value"] == "AA1138080"
    assert any(c.endswith("/jobs") for c in calls_vf)

    # 3. Non-visa-form page (HO_CHIEU) -> skipped (:8008 NOT called), is_visa_form=False
    calls_non_vf: list[str] = []
    monkeypatch.setattr(mod.httpx, "Client", _make_fake_client("HO_CHIEU", 0, calls_non_vf))
    r_skip = client.post(
        "/api/v1/visa-form-extractions",
        headers={"X-API-Key": "test-secret-key"},
        json={
            "filename": "passport.png",
            "image_base64": base64.b64encode(png_bytes).decode("ascii"),
        },
    )
    assert r_skip.status_code == 200
    d_skip = r_skip.json()
    assert d_skip["visa_form_page_count"] == 0
    assert d_skip["pages"][0]["is_visa_form"] is False
    assert d_skip["pages"][0]["page_type"] == "HO_CHIEU"
    assert d_skip["pages"][0]["fields"] == {}
    assert not any(c.endswith("/jobs") for c in calls_non_vf)
