# Native Linux: benchmark the existing pipeline on one RTX 3090

This uses the existing GPU project (`tailieu`), NOT the separate `doc_tai_lieu`
CPU project. No model conversion, retraining, Docker build, or dependency
download is needed. The model files, cached Paddle models and Linux environments
must already be installed, as in the existing production deployment.

The launcher keeps Paddle and Torch in separate processes/environments. It
exposes the selected physical GPU by UUID to every child. Inside each process,
that card is logical GPU **0**, even if `SINGLE_GPU_ID=1` on the host. Page
classification and the small MRZ detector stay on CPU. OCR, orientation, MRZ
recognition and vLLM use the same selected card.

## Prepare without starting models

```bash
cd /home/nab/tailieu
cp deploy/single-gpu.env.example .env.single-gpu
```

Review `.env.single-gpu`, particularly:

```dotenv
SINGLE_GPU_ID=0
VLLM_GPU_MEMORY_UTILIZATION=0.40
SINGLE_GPU_API_PYTHON=.venv-student/bin/python
```

Set `SINGLE_GPU_API_PYTHON` to the environment actually used for the current
production API if different. The MRZ environment defaults to `.venv-ocr`, which
has already been used for that service; change it to `.venv-passport-mrz/bin/python`
if that is where its dependencies are installed. The launcher itself needs only
`python-dotenv`, already in the API/OCR requirements.

```bash
.venv-student/bin/python -m tools.run_single_gpu_production \
  --profile .env.single-gpu --dry-run
```

Dry-run prints the commands and mapping without querying CUDA, loading models,
starting APIs or writing configuration. It does not validate installed model
files or environments; actual startup and readiness perform those checks.

Normal `.env` model paths, OCR options, business catalogs and API key are reused.
The trial profile overrides that file for this launch only. Existing `.env`
and the CPU project's files are not modified. CUDA IDs, service URLs and the
split-runtime flags are enforced by the launcher to keep the stack on one GPU.

## Select an available GPU and start

```bash
nvidia-smi
.venv-student/bin/python -m tools.run_single_gpu_production --profile .env.single-gpu
```

The default private trial ports are `28007` (MRZ), `28001` (OCR), `28005` (vLLM)
and `28002` (public API running on loopback for local benchmarking). Existing
ports `8001/8002/8005/8007` and CPU ports `18001/18002/18007` are unchanged.
The launcher refuses an occupied trial port and NEVER kills its owner.

To replace an existing public deployment after a successful trial, set the four
profile ports to `8007/8001/8005/8002` respectively and set
`SINGLE_GPU_API_HOST=0.0.0.0`. Only the public API will bind externally; OCR,
MRZ and vLLM remain loopback-only. Stop the existing services owning those
ports during the maintenance window before starting the replacement.

**Different ports do not free VRAM.** If production already occupies the selected
card, choose another available 3090 or arrange a maintenance window to stop its
GPU services first. The launcher does not stop existing workloads. Its minimum
free-memory preflight is the configured vLLM budget plus 4 GiB; this is an initial
check, not a guarantee against an out-of-memory error on large documents.

Start order: MRZ -> OCR -> vLLM -> API. Each readiness response is checked before
the next process starts. Models remain warm. `VLLM_MAX_NUM_SEQS=4` is a conservative
initial vLLM scheduling limit; it does not increase the API's admission limit.
The trial keeps the existing model/context/generation options so that output
quality can be compared. Tune memory or batching only after collecting a baseline.

Logs are under `output/single_gpu_runtime/<timestamp>/`. Keep this launcher
running in its terminal; Ctrl+C stops only the process groups it created,
including vLLM engine workers. Any child exit triggers cleanup of that trial.
No systemd unit is installed.

## Benchmark ten real dossiers

Put ten representative PDFs in `data/benchmark_single_gpu`, including long
documents and multiple applicants. The benchmark selects distinct files, sorted
by path. If fewer than ten exist it reports that fact; it does not silently
repeat one file ten times.

In a second terminal, first run a sequential baseline:

```bash
cd /home/nab/tailieu
.venv-student/bin/python -m tools.benchmark_production_gpu \
  --pdf-dir data/benchmark_single_gpu --limit 10 --gpu 0 \
  --concurrency 1 --warmup 1 \
  --output output/single-gpu-sequential.json
```

After reviewing the baseline, run the concurrency sweep:

```bash
.venv-student/bin/python -m tools.benchmark_production_gpu \
  --pdf-dir data/benchmark_single_gpu --limit 10 --gpu 0 \
  --concurrency 2 5 10 --warmup 1 \
  --output output/single-gpu-concurrent.json
```

Use the SAME physical index for `--gpu` and `SINGLE_GPU_ID`. API authentication
uses the key/header from `.env`; no key is printed or written to the report.
The default URL is `http://127.0.0.1:28002/api/v1/document-extractions/debug`;
use `--url` if changing the profile API port or prefix.

Reports include individual client/stage times, HTTP status counts, successful
response latency mean/p50/p95, validated debug response schemas, warnings,
applicant counts and hashes of the business output. Hashes help compare runs;
they do not prove extraction accuracy. Review results against approved labels.
No automatic retries conceal 429/502/network failures. The concurrent sweep is
ten total requests PER stage, with at most 2/5/10 in flight, not 10 per worker.

GPU memory/utilization is sampled approximately every 0.5 seconds. Host RAM is
read from `/proc/meminfo` and is system-wide, not the sum of this stack's RSS.
Sampling can miss brief allocation peaks. Check service logs as well for CUDA
out-of-memory errors; growth retained by a framework cache is not by itself a
memory leak. Readiness and warmup are not a full accuracy or load test.

The current API has single-flight locks, and its async handler invokes the
synchronous pipeline. Under concurrent client load requests may queue, time
out, or receive worker-busy errors. This trial intentionally preserves that
behavior. A single GPU profile alone does NOT make ten requests execute in
parallel. Any admission/queue redesign should follow this benchmark, with
separate correctness and memory testing.
