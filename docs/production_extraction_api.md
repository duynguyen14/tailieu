# Split production PDF extraction API

The public endpoint `POST /api/v1/document-extractions` accepts one scanned PDF
and returns backend-validated multi-source business JSON. Production uses
isolated localhost services so Paddle and Torch never share a Python
environment or CUDA/cuDNN packages.

```text
Frontend
   -> public student API :8002
      -> private OCR API 127.0.0.1:8001
         -> page classification (ONNX CPU)
         -> orientation + OCR (Paddle GPU)
         -> PASSPORT_FRONT pages -> MRZ API 127.0.0.1:8007 (in-memory, parallel)
         -> deterministic text reconstruction
      <- reconstructed text + page diagnostics
      -> Qwen student through vLLM 127.0.0.1:8005
      -> catalog mapping + multi-source aggregation
   <- validated multi-source-v1 JSON
```

Seal detection is not loaded by either service.

For a native Linux trial that puts OCR, MRZ recognition and vLLM on one RTX 3090,
see [the single-GPU profile and benchmark guide](single_gpu_benchmark.md).
It uses separate trial ports and does not require Docker or changes to `.env`.

## Required model artifacts

```text
models/page_classifier/model.onnx
models/page_classifier/labels.json
output/ocr_recognition_latin_ppocrv5_mobile_phase3_v3/inference/
output/student_extractor_qwen3_1_7b_augmented_v9/merged_model/
models/passport_mrz/detector.onnx
models/passport_mrz/recognition/
```

## Environment

Both processes read the same `.env`. A recommended three-GPU host assignment is
Qwen on physical GPU 2, Paddle on physical GPU 3, and the small ONNX classifier
on CPU:

```dotenv
PAGE_CLASSIFIER_MODEL_PATH=models/page_classifier/model.onnx
PAGE_CLASSIFIER_LABELS_PATH=models/page_classifier/labels.json

OCR_RUNTIME_DEVICE=cuda
OCR_RUNTIME_GPU_DEVICE_ID=3
OCR_RUNTIME_ALLOW_CPU_FALLBACK=false
OCR_DETECTION_MODEL_NAME=PP-OCRv6_medium_det
OCR_DETECTION_MODEL_DIR=
OCR_RECOGNITION_MODEL_NAME=latin_PP-OCRv5_mobile_rec
OCR_RECOGNITION_BATCH_SIZE=16
PRODUCTION_CATALOG_MAPPING_ENABLED=true
PRODUCTION_CATALOG_PATH=config/business_catalog.v1.json
OCR_RECOGNITION_MODEL_DIR=output/ocr_recognition_latin_ppocrv5_mobile_phase3_v3/inference

PRODUCTION_EXTRACTION_ENABLED=true
PRODUCTION_SPLIT_RUNTIME=true
PRODUCTION_OCR_SERVICE_ENABLED=true
PRODUCTION_OCR_SERVICE_URL=http://127.0.0.1:8001/internal/v1/ocr
PRODUCTION_OCR_SERVICE_TIMEOUT_SECONDS=300
PRODUCTION_OCR_CLASSIFIER_DEVICE=cpu
PRODUCTION_PASSPORT_SERVICE_ENABLED=true
PRODUCTION_PASSPORT_SERVICE_URL=http://127.0.0.1:8007/internal/v1/passports
PRODUCTION_PASSPORT_SERVICE_TIMEOUT_SECONDS=5
PRODUCTION_PASSPORT_PAGE_TYPES=PASSPORT_FRONT
PRODUCTION_WARMUP_MODELS=true
PRODUCTION_REQUIRE_GPU=true
PRODUCTION_GPU_DEVICE_ID=2
PRODUCTION_STUDENT_MODEL_DIR=output/student_extractor_qwen3_1_7b_augmented_v9/merged_model
PRODUCTION_STUDENT_PRECISION=bf16
PRODUCTION_STUDENT_MAX_INPUT_TOKENS=4096
PRODUCTION_STUDENT_MAX_NEW_TOKENS=1024
PRODUCTION_OCR_PAGE_TYPES=DIPLOMATIC_NOTE,APPLICANT_TABLE,APPLICANT_LIST
PRODUCTION_OCR_ENABLE_REFINEMENT=false
PRODUCTION_INCLUDE_RECONSTRUCTED_TEXT=false

PASSPORT_MRZ_SERVICE_ENABLED=true
PASSPORT_MRZ_DETECTOR_MODEL_PATH=models/passport_mrz/detector.onnx
PASSPORT_MRZ_DETECTOR_DEVICE=cpu
PASSPORT_MRZ_OCR_MODEL_DIR=models/passport_mrz/recognition
PASSPORT_MRZ_OCR_DICT_PATH=models/passport_mrz/recognition/mrz_dict.txt
PASSPORT_MRZ_OCR_DEVICE=cpu
PASSPORT_MRZ_OCR_GPU_DEVICE_ID=0
PASSPORT_MRZ_API_PORT=8007
```

Do not set `CUDA_VISIBLE_DEVICES`: both settings use physical GPU IDs.

## Install isolated dependencies

The existing OCR environment receives only Paddle/ONNX dependencies:

```bash
.venv-ocr/bin/python -m pip install -r requirements-production-ocr-service.txt
```

The existing student environment receives only API/Transformers dependencies;
install its CUDA-enabled Torch wheel separately before this command:

```bash
.venv-student/bin/python -m pip install -r requirements-production-extraction.txt
```

Create a third environment for the private MRZ service. It contains Paddle and
ONNX Runtime, but no Torch/Ultralytics:

```bash
python3 -m venv .venv-passport-mrz
.venv-passport-mrz/bin/python -m pip install -U pip
.venv-passport-mrz/bin/python -m pip install -r requirements-passport-mrz-service.txt
```

No environment contains both `paddlepaddle-gpu` and `torch`, so their pinned
CUDA/cuDNN package versions cannot conflict.

## Start and verify

Start the private MRZ service and private OCR service first. Bind both to
loopback so they are not reachable from other machines:

```bash
.venv-passport-mrz/bin/python -m uvicorn app.passport_mrz_main:app \
  --host 127.0.0.1 --port 8007 --workers 1
```

Verify MRZ preload:

```bash
curl -s http://127.0.0.1:8007/internal/v1/passports/readiness \
  | python3 -m json.tool
```

```bash
.venv-ocr/bin/python -m uvicorn app.production_ocr_main:app \
  --host 127.0.0.1 --port 8001 --workers 1
```

Verify OCR preload:

```bash
curl -s http://127.0.0.1:8001/internal/v1/ocr/readiness | python3 -m json.tool
```

Then start the public student/orchestrator API:

```bash
.venv-student/bin/python -m uvicorn app.production_main:app \
  --host 0.0.0.0 --port 8002 --workers 1
```

The public API reports ready only when both the student runtime and private OCR
service are ready:

```bash
curl -s http://127.0.0.1:8002/api/v1/document-extractions/readiness \
  | python3 -m json.tool
```

Example request:

```bash
curl -X POST http://127.0.0.1:8002/api/v1/document-extractions \
  -F "file=@scan.pdf;type=application/pdf"
```

Both services are single-flight. Concurrent work receives HTTP 429 rather than
competing for GPU memory. The production path is stateless and does not write
the extraction to the annotation database.

## Docker Compose deployment

`docker-compose.production.yml` packages the four production processes while
preserving CUDA isolation:

- vLLM 0.32 on host GPU `${VLLM_GPU_ID:-0}`;
- Paddle page OCR on host GPU `${OCR_GPU_ID:-1}`;
- passport MRZ Paddle runtime on host GPU `${PASSPORT_MRZ_GPU_ID:-2}`;
- the public orchestration API on port `${PRODUCTION_PUBLIC_PORT:-8002}`.

The selected physical GPU is exposed as `cuda:0` inside each container.  Model
artifacts remain on the host and are mounted read-only, so rebuilding an image
does not copy or duplicate model weights.

Required host files are checked by the startup script.  After configuring
`PRODUCTION_API_KEY` and optional GPU IDs in `.env`, start everything with:

```bash
bash deploy/production-up.sh
```

Equivalent raw Compose command:

```bash
docker compose -f docker-compose.production.yml --env-file .env \
  up -d --build --remove-orphans
```

Inspect status and logs:

```bash
docker compose -f docker-compose.production.yml ps
docker compose -f docker-compose.production.yml logs -f
```

Stop the complete stack without deleting model artifacts or the Paddle model
cache volume:

```bash
docker compose -f docker-compose.production.yml down
```

## Native GPU visa application form branch (YOLO v2)

Set `PRODUCTION_VISA_FORM_ENABLED=true` in the native services' environment and
use `PRODUCTION_VISA_FORM_SERVICE_URL=http://127.0.0.1:8008/internal/v1/visa-forms`.
Start the private worker before OCR/API:

```bash
.venv-ocr/bin/python -m uvicorn app.visa_form_main:app \
  --host 127.0.0.1 --port 8008 --workers 1
```

The worker uses `VISA_FORM_MODEL_PATH=output/visa_form_yolo_v2/weights/best.pt`
and starts a persistent `.venv-yolo/bin/python` child for GPU YOLO. The Paddle
parent uses the existing `OCR_DETECTION_MODEL_*` and fine-tuned
`OCR_RECOGNITION_MODEL_*` settings. No model conversion, new weights, or Torch
import inside the Paddle process is required. Use logical CUDA device 0 when
`CUDA_VISIBLE_DEVICES` exposes a single physical GPU; the child inherits this
visibility. Both venvs must already be installed. The optional native
`tools.run_single_gpu_production` launcher also starts this worker when enabled
(default trial port 28008, configurable via `SINGLE_GPU_VISA_FORM_PORT`).

After orientation/classification, MRZ and the form job are dispatched before
note OCR. The form job runs concurrently with note OCR and note LLM inference.
The public orchestrator collects the form job only after LLM inference, then
merges all sources. Do not add form pages to the note LLM input: this would
read the same form twice. Region crops are processed in batches using
`VISA_FORM_OCR_BATCH_SIZE`; the separate bounded worker owns its Paddle engine.
The native form worker is not included in the existing four-service Docker
Compose configuration.

Client URLs and request keys stay the same. The normal endpoint returns the
merged `note` / `applicants` output with array values. When a form contributes,
its additional contact, sponsor, birthplace, purpose, collection/submission
place and application date fields are included. Legacy requests without forms
keep their previous keys. Unmapped catalog values stay null, with raw OCR
available in debug; ambiguous day/month dates retain both valid alternatives.
Unreadable identity does not create a person. Separate forms are merged only
when the existing exact passport or normalized name + birth date rule uniquely
matches; uncertain matches stay separate for review.

The `/debug` endpoint adds `visa_form_results`: detected field boxes, padded
crop boxes, crop JPEG previews (configurable), OCR text/tokens in page
coordinates, normalized values, mapping status and missing-field warnings.
`multi_source_output` is the final merged result; `extraction` and
`compact_model_output` remain the note model's diagnostics.
`visa_form_processing` includes YOLO/crop/OCR durations and start/end timestamps.
`timings` includes branch intervals, `visa_form_ms`, final join wait and status.
Parallel durations overlap and must not be summed as total request time.
Form failures/timeouts retain successful note/passport results with warnings.
`PRODUCTION_VISA_FORM_TIMEOUT_SECONDS` defaults to 120 seconds from job admission;
the existing MRZ timeout remains 5 seconds. Jobs use bounded admission and a
small expiring result cache; they never write to the annotation database.
