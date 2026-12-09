from __future__ import annotations

import base64
import io
import json
import logging
import math
import queue
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from uuid import uuid4

from app.core.config import DevicePreference, Settings
from app.schemas.production_extraction import ProductionModelStatus, ProductionReadinessResponse
from app.schemas.visa_form_reading import (
    VisaFormFieldReading,
    VisaFormJob,
    VisaFormPageReading,
    VisaFormReadRequest,
    VisaFormReadResponse,
    VisaFormToken,
)
from app.visa_form_fields import FIELD_CODES

LOGGER = logging.getLogger(__name__)


class VisaFormReadingService:
    """Owns one Paddle engine and one persistent, isolated Torch GPU child."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._process = None
        self._ocr = None
        self._messages = queue.Queue()
        self._log = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="visa-form")
        self._capacity = threading.BoundedSemaphore(2)
        self._jobs = {}
        self._jobs_lock = threading.Lock()
        self._error = None
        self._ready = False

    def initialize(self):
        if self._ready or not self.settings.production_visa_form_enabled:
            return
        from app.models.paddle_ocr_engine import PaddleOcrEngine

        model = self.settings.resolve_project_path(self.settings.visa_form_model_path)
        root = Path(__file__).resolve().parents[2]
        # Preserve the venv executable symlink: resolve() would select system Python.
        python = self.settings.visa_form_yolo_python
        if not python.is_absolute():
            python = root / python
        if not model.is_file() or not python.is_file():
            raise FileNotFoundError("Visa-form YOLO checkpoint or Python runtime is missing")
        (root / "logs").mkdir(exist_ok=True)
        self._log = (root / "logs/visa-form-yolo-worker.log").open("a", encoding="utf-8")
        self._process = subprocess.Popen(
            [
                str(python),
                "-u",
                "-m",
                "tools.visa_form_yolo_worker",
                "--model",
                str(model),
                "--device",
                str(self.settings.visa_form_gpu_device_id),
                "--image-size",
                str(self.settings.visa_form_image_size),
                "--confidence",
                str(self.settings.visa_form_confidence),
            ],
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        threading.Thread(target=self._read_worker, daemon=True, name="visa-yolo-protocol").start()
        state = self._receive(120)
        if not state.get("ready"):
            raise RuntimeError("Visa-form YOLO child did not become ready")
        self._ocr = PaddleOcrEngine(self.settings, device_override=DevicePreference.CUDA)
        if self.settings.production_require_gpu and self._ocr.effective_device == "cpu":
            raise RuntimeError("Visa-form crop OCR requires CUDA")
        if self.settings.production_warmup_models:
            from PIL import Image

            probe = Image.new("RGB", (256, 64), "white")
            try:
                self._ocr.predict_image(probe)
            finally:
                probe.close()
        self._ready = True
        LOGGER.info(
            "Visa form v2 ready YOLO=%s OCR=%s", state["device"], self._ocr.effective_device
        )

    def _read_worker(self):
        for line in self._process.stdout:
            try:
                self._messages.put(json.loads(line))
            except ValueError:
                self._messages.put({"error": "Invalid response from visa YOLO child"})
        self._messages.put({"error": "Visa-form YOLO child exited"})

    def _receive(self, timeout):
        try:
            result = self._messages.get(timeout=timeout)
        except queue.Empty as error:
            self._ready = False
            self._error = "Visa-form YOLO timed out; restart the worker"
            if self._process is not None:
                self._process.kill()
            raise TimeoutError(self._error) from error
        if result.get("error"):
            raise RuntimeError(result["error"])
        return result

    def readiness(self):
        alive = self._process is not None and self._process.poll() is None
        return ProductionReadinessResponse(
            enabled=self.settings.production_visa_form_enabled,
            ready=self._ready and alive,
            loading=False,
            error=self._error,
            models=[
                ProductionModelStatus(
                    name="visa_form_yolo_v2",
                    loaded=self._ready and alive,
                    device=f"cuda:{self.settings.visa_form_gpu_device_id}",
                    model=str(self.settings.visa_form_model_path),
                ),
                ProductionModelStatus(
                    name="visa_form_crop_ocr",
                    loaded=self._ocr is not None,
                    device=getattr(self._ocr, "effective_device", None),
                    model=getattr(self._ocr, "model_name", None),
                ),
            ],
        )

    def submit(self, payload: VisaFormReadRequest) -> VisaFormJob:
        if not self.readiness().ready:
            raise RuntimeError(self._error or "Visa-form worker is not ready")
        if not self._capacity.acquire(blocking=False):
            raise TimeoutError("Visa-form worker is busy")
        job_id = uuid4().hex
        with self._jobs_lock:
            # Discard expired results, including crops; never retain an unbounded history.
            now = time.monotonic()
            self._jobs = {key: item for key, item in self._jobs.items() if now - item[0] < 600}
            if len(self._jobs) >= 8:
                self._capacity.release()
                raise TimeoutError("Visa-form result store is full")
            try:
                future = self._pool.submit(self._read, payload)
            except Exception:
                self._capacity.release()
                raise
            future.add_done_callback(lambda _: self._capacity.release())
            self._jobs[job_id] = (now, payload.request_id, future)
        return VisaFormJob(job_id=job_id, request_id=payload.request_id)

    def collect(self, job_id: str) -> VisaFormReadResponse:
        with self._jobs_lock:
            item = self._jobs.get(job_id)
        if item is None:
            raise KeyError("Visa-form job not found or already collected")
        started, _, future = item
        remaining = max(
            0, self.settings.production_visa_form_timeout_seconds - (time.monotonic() - started)
        )
        try:
            result = future.result(timeout=remaining)
        except FutureTimeout as error:
            future.cancel()
            raise TimeoutError("Visa-form branch exceeded its deadline") from error
        finally:
            with self._jobs_lock:
                self._jobs.pop(job_id, None)
        return result

    def _read(self, payload: VisaFormReadRequest) -> VisaFormReadResponse:
        from PIL import Image

        assert self._ocr is not None and self._process is not None
        total_started = time.perf_counter()
        started_at = time.time() * 1000
        LOGGER.info(
            "Visa-form started request_id=%s pages=%d", payload.request_id, len(payload.pages)
        )
        images, crops, owners, pages = [], [], [], []
        try:
            for page in payload.pages:
                data = base64.b64decode(page.image_base64, validate=True)
                if len(data) > self.settings.max_file_size_bytes:
                    raise ValueError("Visa-form page exceeds image byte limit")
                with Image.open(io.BytesIO(data)) as source:
                    if source.width * source.height > self.settings.max_render_pixels:
                        raise ValueError("Visa-form page exceeds pixel limit")
                    images.append(source.convert("RGB"))
            self._process.stdin.write(payload.model_dump_json() + "\n")
            self._process.stdin.flush()
            detection = self._receive(self.settings.production_visa_form_timeout_seconds)
            if len(detection["pages"]) != len(payload.pages):
                raise RuntimeError("YOLO returned an incorrect page count")
            crop_started = time.perf_counter()
            for source, image, detected in zip(
                payload.pages, images, detection["pages"], strict=True
            ):
                if source.page_number != detected["page_number"]:
                    raise RuntimeError("YOLO returned an incorrect page number")
                page = VisaFormPageReading(page_number=source.page_number)
                for field in detected["fields"]:
                    x1, y1, x2, y2 = field["bbox"]
                    box = [
                        max(0, math.floor(x1)),
                        max(0, math.floor(y1)),
                        min(image.width, math.ceil(x2)),
                        min(image.height, math.ceil(y2)),
                    ]
                    pad = self.settings.visa_form_crop_padding
                    padded = [
                        max(0, box[0] - pad),
                        max(0, box[1] - pad),
                        min(image.width, box[2] + pad),
                        min(image.height, box[3] + pad),
                    ]
                    if (
                        box[2] <= box[0]
                        or box[3] <= box[1]
                        or field["field_code"] not in FIELD_CODES
                    ):
                        continue
                    reading = VisaFormFieldReading(
                        field_code=field["field_code"],
                        bbox=box,
                        crop_bbox=padded,
                        detector_confidence=field["confidence"],
                    )
                    crop = image.crop(tuple(padded))
                    if self.settings.visa_form_include_crop_previews:
                        preview = crop.copy()
                        preview.thumbnail((512, 256))
                        buffer = io.BytesIO()
                        preview.save(buffer, format="JPEG", quality=80)
                        preview.close()
                        reading.crop_image_base64 = base64.b64encode(buffer.getvalue()).decode(
                            "ascii"
                        )
                    crops.append(crop)
                    owners.append(reading)
                    page.fields.append(reading)
                page.missing_fields = sorted(
                    set(FIELD_CODES) - {field.field_code for field in page.fields}
                )
                if page.missing_fields:
                    page.warnings.append("YOLO missing fields: " + ", ".join(page.missing_fields))
                pages.append(page)
            crop_ms = (time.perf_counter() - crop_started) * 1000
            ocr_started = time.perf_counter()
            batch_size = self.settings.visa_form_ocr_batch_size
            for offset in range(0, len(crops), batch_size):
                batch = crops[offset : offset + batch_size]
                results = self._ocr.predict_images(batch)
                for field, tokens in zip(
                    owners[offset : offset + batch_size], results, strict=True
                ):
                    x, y = field.crop_bbox[:2]
                    field.tokens = [
                        VisaFormToken(
                            text=token.text,
                            confidence=token.confidence,
                            bbox=[
                                token.bbox[0] + x,
                                token.bbox[1] + y,
                                token.bbox[2] + x,
                                token.bbox[3] + y,
                            ],
                        )
                        for token in tokens
                    ]
                    field.raw_text = " ".join(token.text for token in tokens).strip()
            processing = {
                "started_at_unix_ms": started_at,
                "finished_at_unix_ms": time.time() * 1000,
                "yolo_ms": detection["yolo_ms"],
                "crop_ms": crop_ms,
                "ocr_ms": (time.perf_counter() - ocr_started) * 1000,
                "total_ms": (time.perf_counter() - total_started) * 1000,
            }
            LOGGER.info(
                "Visa-form completed request_id=%s pages=%d crops=%d timings=%s",
                payload.request_id,
                len(pages),
                len(crops),
                processing,
            )
            return VisaFormReadResponse(
                request_id=payload.request_id, pages=pages, processing=processing
            )
        finally:
            for image in [*crops, *images]:
                image.close()

    def close(self):
        self._ready = False
        self._pool.shutdown(wait=True, cancel_futures=True)
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        if self._log is not None:
            self._log.close()
