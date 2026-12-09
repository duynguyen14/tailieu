import base64
import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from app.core.config import Settings
from app.domain.types import RenderedPage
from app.models.paddle_ocr_engine import OcrTokenPrediction
from app.schemas.visa_form_reading import (
    VisaFormFieldReading,
    VisaFormPageReading,
    VisaFormReadRequest,
    VisaFormReadResponse,
)
from app.services.business_catalog import BusinessCatalogMapper
from app.services.multi_source_aggregation import build_multi_source_output, normalize_form_value
from app.services.production_extraction import ProductionExtractionService
from app.services.production_ocr import ProductionOcrService
from app.services.visa_form_reading import VisaFormReadingService


def mapper():
    return BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))


def field(code, text):
    return VisaFormFieldReading(
        field_code=code,
        raw_text=text,
        bbox=[1, 1, 9, 9],
        crop_bbox=[0, 0, 10, 10],
        detector_confidence=0.9,
    )


def test_form_keeps_person_fields_together_and_preserves_conflicting_options():
    page = VisaFormPageReading(
        page_number=2,
        fields=[
            field("full_name", "JANE DOE"),
            field("full_name", "JANE D0E"),
            field("passport_number", "AB123456"),
            field("gender", "Female"),
            field("nationality", "Canada"),
            field("entry_date", "03/04/2027"),
            field("contact_email", "jane@example.com"),
        ],
    )
    output = build_multi_source_output(
        {"n": {}, "a": [{"nm": "Jane Doe", "pp": "AB123456"}]}, [], mapper(), [page]
    )
    assert len(output.applicants) == 1
    person = output.applicants[0]
    assert person.full_name == ["Jane Doe", "JANE DOE", "JANE D0E"]
    assert person.gender == ["F"] and person.nationality == ["CAN"]
    assert person.entry_date == ["2027-04-03", "2027-03-04"]
    assert person.contact_email == ["jane@example.com"]
    assert any("AMBIGUOUS_DATE" in warning for warning in page.warnings)


def test_unidentified_form_does_not_invent_an_applicant():
    page = VisaFormPageReading(page_number=1, fields=[field("contact_email", "x@example.com")])
    assert build_multi_source_output({"n": {}, "a": []}, [], mapper(), [page]).applicants == []
    assert any("No readable name" in warning for warning in page.warnings)


def test_form_catalog_and_dates_do_not_leak_invalid_values():
    assert normalize_form_value("nationality", "not a real country xyz", mapper())[0] == [None]
    assert normalize_form_value("entry_date", "31/02/2027", mapper()) == ([None], "INVALID_DATE")
    assert normalize_form_value("entry_date", "2027-03-04", mapper()) == (
        ["2027-03-04"],
        "ISO_DATE",
    )


def test_form_job_overlaps_note_ocr_and_llm_before_join(tmp_path):
    started, note_ocr, llm_started = threading.Event(), threading.Event(), threading.Event()
    settings = Settings(
        _env_file=None,
        production_visa_form_enabled=True,
        production_visa_form_service_url="http://visa.test/internal/v1/visa-forms",
        production_split_runtime=True,
        production_ocr_service_url="http://ocr.test/internal/v1/ocr",
        production_ocr_enable_content_crop=False,
        database_url="sqlite:///:memory:",
    )
    form_service = VisaFormReadingService(settings)
    form_service._ready = True
    form_service._process = SimpleNamespace(poll=lambda: None)

    def read_form(payload):
        started.set()
        assert llm_started.wait(5), "Pipeline joined the form job before note LLM ran"
        return VisaFormReadResponse(
            request_id=payload.request_id,
            pages=[
                VisaFormPageReading(
                    page_number=2,
                    fields=[field("full_name", "JANE DOE"), field("passport_number", "AB123456")],
                )
            ],
        )

    form_service._read = read_form

    def form_handler(request):
        if request.method == "POST":
            payload = VisaFormReadRequest.model_validate(json.loads(request.content))
            assert [page.page_number for page in payload.pages] == [2]
            return httpx.Response(200, json=form_service.submit(payload).model_dump())
        assert note_ocr.is_set() and llm_started.is_set()
        return httpx.Response(
            200, json=form_service.collect(request.url.path.split("/")[-1]).model_dump()
        )

    class Renderer:
        def render(self, *_args, **_kwargs):
            return [
                RenderedPage(
                    page_index=i,
                    page_number=i + 1,
                    width=30,
                    height=30,
                    image_bytes=b"",
                    pil_image=Image.new("RGB", (30, 30), "white"),
                )
                for i in range(2)
            ]

    class Ocr:
        def predict_images(self, images):
            assert started.wait(3)
            assert len(images) == 1, "Form page must not be sent through note OCR/LLM again"
            note_ocr.set()
            return [[OcrTokenPrediction("t1", 1, "Embassy request", 0.99, (1, 1, 20, 15), [])]]

    ocr = ProductionOcrService(settings, Renderer())
    ocr._ready = True
    ocr._classifier = SimpleNamespace(
        predict_images=lambda *_args, **_kwargs: [
            SimpleNamespace(label=SimpleNamespace(value=label), confidence=0.99)
            for label in ("DIPLOMATIC_NOTE", "VISA_APPLICATION_FORM")
        ]
    )
    ocr._orientation = SimpleNamespace(
        predict_image=lambda _: SimpleNamespace(angle=0, confidence=0.99)
    )
    ocr._ocr = Ocr()
    ocr._visa_client = httpx.Client(transport=httpx.MockTransport(form_handler))
    result = ocr.reconstruct(
        pdf_path=Path("unit-fixture.pdf"), filename="fixture.pdf", sha256="test-sha"
    )
    assert result.visa_form_job_id and not llm_started.is_set()

    class Student:
        def generate(self, text):
            assert started.is_set() and note_ocr.is_set()
            assert "Embassy" in text
            llm_started.set()
            return {"n": {}, "a": [{"nm": "JANE DOE", "pp": "AB123456"}]}, 5, 1.0

    public = ProductionExtractionService(settings, Renderer())
    public._student = Student()
    public._http_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: (
                httpx.Response(200, json=result.model_dump())
                if req.method == "POST"
                else form_handler(req)
            )
        )
    )
    path = tmp_path / "unit-fixture.pdf"
    path.write_bytes(b"%PDF-unit-test")
    try:
        response = public._extract_split_locked(
            pdf_path=path, filename="fixture.pdf", sha256="test-sha"
        )
        assert response.timings.visa_form_status == "COMPLETED"
        assert len(response.multi_source_output.applicants) == 1
        assert response.visa_form_results[0].page_number == 2
    finally:
        llm_started.set()
        ocr.close()
        public.close()
        form_service._pool.shutdown(wait=True, cancel_futures=True)


def test_crop_ocr_maps_tokens_back_to_page_and_batches_regions():
    settings = Settings(
        _env_file=None, visa_form_ocr_batch_size=2, visa_form_include_crop_previews=False
    )
    service = VisaFormReadingService(settings)
    service._process = SimpleNamespace(stdin=io.StringIO())
    service._messages.put(
        {
            "pages": [
                {
                    "page_number": 7,
                    "fields": [
                        {"field_code": "full_name", "bbox": [10, 10, 40, 30], "confidence": 0.9},
                        {"field_code": "nationality", "bbox": [50, 10, 80, 30], "confidence": 0.9},
                        {
                            "field_code": "passport_number",
                            "bbox": [10, 40, 40, 60],
                            "confidence": 0.9,
                        },
                    ],
                }
            ],
            "yolo_ms": 1.0,
        }
    )
    batches = []

    def predict(images):
        batches.append(len(images))
        return [[OcrTokenPrediction("t", 1, "TEXT", 0.99, (1, 2, 10, 8), [])] for _ in images]

    service._ocr = SimpleNamespace(predict_images=predict)
    image = Image.new("RGB", (100, 100), "white")
    data = io.BytesIO()
    image.save(data, format="PNG")
    image.close()
    try:
        result = service._read(
            VisaFormReadRequest(
                request_id="unit",
                pages=[
                    {"page_number": 7, "image_base64": base64.b64encode(data.getvalue()).decode()}
                ],
            )
        )
        assert batches == [2, 1]
        assert result.pages[0].fields[0].tokens[0].bbox == [8, 9, 17, 15]
        assert "gender" in result.pages[0].missing_fields
    finally:
        service._pool.shutdown()


def test_single_gpu_launcher_includes_form_worker_only_when_enabled():
    from tools.run_single_gpu_production import build_plan

    services, env = build_plan({"PRODUCTION_VISA_FORM_ENABLED": "true"})
    assert [service.name for service in services] == ["mrz", "visa_form", "ocr", "vllm", "api"]
    assert env["VISA_FORM_GPU_DEVICE_ID"] == "0"
    assert ":28008/" in env["PRODUCTION_VISA_FORM_SERVICE_URL"]
    with pytest.raises(ValueError):
        build_plan({"PRODUCTION_VISA_FORM_ENABLED": "true", "SINGLE_GPU_VISA_FORM_PORT": "28001"})


@pytest.mark.parametrize("failure", ["timeout", "wrong-document"])
def test_failed_form_branch_retains_note_result(tmp_path, failure):
    settings = Settings(
        _env_file=None,
        production_visa_form_enabled=True,
        production_split_runtime=True,
        production_ocr_service_url="http://ocr.test",
        production_visa_form_service_url="http://visa.test",
    )
    public = ProductionExtractionService(settings, object())
    public._student = SimpleNamespace(generate=lambda _: ({"n": {"no": "123"}, "a": []}, 1, 1.0))

    def handler(request):
        if request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "filename": "unit.pdf",
                    "sha256": "sha",
                    "page_count": 2,
                    "reconstructed_text": "note text",
                    "pages": [],
                    "visa_form_job_id": "job",
                    "visa_form_status": "RUNNING",
                    "timings": dict.fromkeys(
                        [
                            "render_ms",
                            "orientation_ms",
                            "classification_ms",
                            "ocr_ms",
                            "reconstruction_ms",
                            "total_ms",
                        ],
                        1.0,
                    ),
                },
            )
        return (
            httpx.Response(504, json={"detail": "timeout"})
            if failure == "timeout"
            else httpx.Response(200, json={"request_id": "different-sha"})
        )

    public._http_client = httpx.Client(transport=httpx.MockTransport(handler))
    path = tmp_path / "unit.pdf"
    path.write_bytes(b"%PDF-unit")
    try:
        result = public._extract_split_locked(pdf_path=path, filename="unit.pdf", sha256="sha")
        assert result.multi_source_output.note.note_number == ["123"]
        assert result.visa_form_results == []
        assert result.timings.visa_form_status == ("TIMEOUT" if failure == "timeout" else "ERROR")
        assert any("partial result retained" in warning for warning in result.warnings)
    finally:
        public.close()
