"""Export and benchmark SER v2 (LayoutLMv3-base) and RE v2 (XLM-RoBERTa + Layout) on CPU.

Compares:
  1. PyTorch FP32 (baseline)
  2. ONNX Runtime FP32
  3. ONNX Runtime Dynamic INT8 (MatMul/Gemm)
  4. OpenVINO FP32
  5. OpenVINO from Dynamic INT8 ONNX (if supported cleanly)

Measures BOTH exact Test quality (48 pages / 10,940 words for SER; 2,171 edges for RE)
AND real per-page / per-dossier CPU latency at 4 threads and 8 threads.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import openvino as ov
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from transformers import AutoModelForTokenClassification, AutoProcessor, AutoTokenizer

from tools.train_grounded_kie_re import binary_metrics, read_rows
from tools.train_grounded_kie_re_transformer import TransformerLayoutRE, evaluate_split


def latency_stats(ms_list: list[float]) -> dict:
    s = sorted(ms_list)
    n = len(s)
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    return {
        "count": n,
        "mean_ms": round(statistics.mean(s), 2),
        "p50_ms": round(statistics.median(s), 2),
        "p95_ms": round(s[p95_idx], 2),
        "min_ms": round(s[0], 2),
        "max_ms": round(s[-1], 2),
    }


def extract_bio_spans(labels: list[str]) -> set[tuple[str, int, int]]:
    spans: set[tuple[str, int, int]] = set()
    cur_type: str | None = None
    cur_start = 0
    for i, lbl in enumerate(labels):
        if lbl.startswith("B-"):
            if cur_type is not None:
                spans.add((cur_type, cur_start, i))
            cur_type = lbl[2:]
            cur_start = i
        elif lbl.startswith("I-"):
            t = lbl[2:]
            if cur_type != t:
                if cur_type is not None:
                    spans.add((cur_type, cur_start, i))
                cur_type = t
                cur_start = i
        else:
            if cur_type is not None:
                spans.add((cur_type, cur_start, i))
                cur_type = None
    if cur_type is not None:
        spans.add((cur_type, cur_start, len(labels)))
    return spans


def score_ser_pages(pages: list[dict], pred_labels_list: list[list[str]]) -> dict:
    tp = fp = fn = 0
    by_type = defaultdict(lambda: [0, 0, 0])
    tok_correct = tok_total = 0
    non_o_tp = non_o_fp = non_o_fn = 0

    for page, preds in zip(pages, pred_labels_list, strict=True):
        golds = page["labels"]
        for g, p in zip(golds, preds, strict=True):
            tok_total += 1
            if g == p:
                tok_correct += 1
            if g != "O" and p == g:
                non_o_tp += 1
            elif g == "O" and p != "O":
                non_o_fp += 1
            elif g != "O" and p != g:
                non_o_fn += 1
                if p != "O":
                    non_o_fp += 1

        g_spans = extract_bio_spans(golds)
        p_spans = extract_bio_spans(preds)
        for sp in g_spans & p_spans:
            tp += 1
            by_type[sp[0]][0] += 1
        for sp in p_spans - g_spans:
            fp += 1
            by_type[sp[0]][1] += 1
        for sp in g_spans - p_spans:
            fn += 1
            by_type[sp[0]][2] += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    key_fields = {}
    for t in ("PASSPORT_NUMBER", "DATE_OF_BIRTH", "FULL_NAME", "NOTE_NUMBER", "VISA_TYPE", "GENDER"):
        ttp, tfp, tfn = by_type[t]
        tp_p = ttp / (ttp + tfp) if (ttp + tfp) else 0.0
        tp_r = ttp / (ttp + tfn) if (ttp + tfn) else 0.0
        key_fields[t] = round(2 * tp_p * tp_r / (tp_p + tp_r) if (tp_p + tp_r) else 0.0, 4)

    return {
        "token_accuracy": round(tok_correct / max(tok_total, 1), 4),
        "entity_precision": round(prec, 4),
        "entity_recall": round(rec, 4),
        "entity_f1": round(f1, 4),
        "pred_spans": tp + fp,
        "gold_spans": tp + fn,
        "key_fields_f1": key_fields,
    }


def benchmark_re(dataset_dir: Path, re_model_dir: Path, out_dir: Path, threads_list: list[int]) -> dict:
    print("\n================ RE v2 EXPORT & BENCHMARK ================", flush=True)
    cfg = json.loads((re_model_dir / "config.json").read_text(encoding="utf-8"))
    geom_keys = cfg["geom_keys"]
    mean = np.array(cfg["geom_mean"], dtype=np.float32)
    std = np.array(cfg["geom_std"], dtype=np.float32)
    threshold = float(cfg["threshold"])

    test_rows = read_rows(dataset_dir / "re_test.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(re_model_dir / "tokenizer")

    # Group test rows by record_id to measure real per-dossier latency (all applicant edges in 1 batch)
    by_case: dict[str, list[int]] = defaultdict(list)
    by_case_applicant: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(test_rows):
        by_case[r["record_id"]].append(idx)
        if r["subject_kind"] == "APPLICANT":
            by_case_applicant[r["record_id"]].append(idx)

    geom_all = np.array(
        [[r["features"].get(k, 0.0) for k in geom_keys] for r in test_rows], dtype=np.float32
    )
    geom_all = (geom_all - mean) / std

    # Load PyTorch model
    model = TransformerLayoutRE(cfg["model_name"], geom_dim=len(geom_keys))
    state = torch.load(re_model_dir / "model.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    re_export_dir = out_dir / "re_v2_exports"
    re_export_dir.mkdir(parents=True, exist_ok=True)
    onnx_fp32 = re_export_dir / "re_v2_fp32.onnx"
    onnx_int8 = re_export_dir / "re_v2_int8_dyn.onnx"
    ov_fp32_dir = re_export_dir / "re_v2_ov_fp32"
    ov_int8_dir = re_export_dir / "re_v2_ov_int8"

    # Export ONNX FP32
    if not onnx_fp32.exists():
        print("Exporting RE v2 -> ONNX FP32...", flush=True)
        dummy_enc = tokenizer(
            [test_rows[0]["header_text"]],
            [test_rows[0]["context_text"]],
            truncation=True,
            max_length=128,
            padding=True,
            return_tensors="pt",
        )
        dummy_geom = torch.from_numpy(geom_all[:1])
        torch.onnx.export(
            model,
            (dummy_enc["input_ids"], dummy_enc["attention_mask"], dummy_geom),
            str(onnx_fp32),
            input_names=["input_ids", "attention_mask", "geom"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "geom": {0: "batch"},
                "logits": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
        print(f"Exported {onnx_fp32} ({onnx_fp32.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Dynamic INT8 quantization
    if not onnx_int8.exists():
        print("Quantizing RE v2 -> ONNX Dynamic INT8...", flush=True)
        quantize_dynamic(str(onnx_fp32), str(onnx_int8), weight_type=QuantType.QInt8)
        print(f"Exported {onnx_int8} ({onnx_int8.stat().st_size / 1e6:.1f} MB)", flush=True)

    # OpenVINO IR FP32
    if not (ov_fp32_dir / "model.xml").exists():
        print("Converting RE v2 ONNX FP32 -> OpenVINO IR...", flush=True)
        ov_fp32_dir.mkdir(parents=True, exist_ok=True)
        ov_model = ov.convert_model(str(onnx_fp32))
        ov.save_model(ov_model, str(ov_fp32_dir / "model.xml"), compress_to_fp16=False)

    # OpenVINO IR from INT8 ONNX
    ov_int8_ok = False
    try:
        if not (ov_int8_dir / "model.xml").exists():
            print("Converting RE v2 ONNX INT8 -> OpenVINO IR...", flush=True)
            ov_int8_dir.mkdir(parents=True, exist_ok=True)
            ov_m_int8 = ov.convert_model(str(onnx_int8))
            ov.save_model(ov_m_int8, str(ov_int8_dir / "model.xml"), compress_to_fp16=False)
        ov_int8_ok = True
    except Exception as exc:
        print("OpenVINO INT8 conversion skipped:", exc, flush=True)

    results = {}

    def run_re_variant(name: str, runner_fn, max_len: int, threads: int) -> dict:
        probs = [0.0] * len(test_rows)
        dossier_all_ms = []
        dossier_app_ms = []
        # Warmup
        w_ids = list(by_case.values())[0][:4]
        w_enc = tokenizer(
            [test_rows[i]["header_text"] for i in w_ids],
            [test_rows[i]["context_text"] for i in w_ids],
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="np",
        )
        _ = runner_fn(w_enc["input_ids"], w_enc["attention_mask"], geom_all[w_ids])

        # Evaluate all 23 test cases (chunk batch<=64 for memory safety)
        for rid, idxs in by_case.items():
            t0 = time.perf_counter()
            for start in range(0, len(idxs), 64):
                sub = idxs[start : start + 64]
                enc = tokenizer(
                    [test_rows[i]["header_text"] for i in sub],
                    [test_rows[i]["context_text"] for i in sub],
                    truncation=True,
                    max_length=max_len,
                    padding=True,
                    return_tensors="np",
                )
                logits = runner_fn(enc["input_ids"], enc["attention_mask"], geom_all[sub])
                p = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
                for idx_i, prob in zip(sub, p.tolist(), strict=True):
                    probs[idx_i] = float(prob)
            dossier_all_ms.append((time.perf_counter() - t0) * 1000.0)

        # Also measure realistic applicant-only batching per dossier
        for rid, idxs in by_case_applicant.items():
            t0 = time.perf_counter()
            for start in range(0, len(idxs), 64):
                sub = idxs[start : start + 64]
                enc = tokenizer(
                    [test_rows[i]["header_text"] for i in sub],
                    [test_rows[i]["context_text"] for i in sub],
                    truncation=True,
                    max_length=max_len,
                    padding=True,
                    return_tensors="np",
                )
                _ = runner_fn(enc["input_ids"], enc["attention_mask"], geom_all[sub])
            dossier_app_ms.append((time.perf_counter() - t0) * 1000.0)

        ev = evaluate_split(test_rows, probs, threshold)
        res = {
            "variant": name,
            "threads": threads,
            "max_length": max_len,
            "overall_f1": round(ev["overall"]["f1"], 4),
            "human_audited_18_f1": round(ev["human_audited_only"]["f1"], 4),
            "applicant_f1": round(ev["applicant_edges"]["f1"], 4),
            "cross_page_f1": round(ev["cross_page_applicant_edges"]["f1"], 4),
            "passport_f1": round(ev["by_field"]["applicant.passport_number"]["f1"], 4),
            "full_name_f1": round(ev["by_field"]["applicant.full_name"]["f1"], 4),
            "gender_f1": round(ev["by_field"]["applicant.gender"]["f1"], 4),
            "dossier_all_edges_latency": latency_stats(dossier_all_ms),
            "dossier_applicant_only_latency": latency_stats(dossier_app_ms),
        }
        print(f"  [RE] {name:24s} t={threads} len={max_len} | F1={res['overall_f1']:.4f} (18-gold={res['human_audited_18_f1']:.4f} cross={res['cross_page_f1']:.4f}) | dossier(app) mean={res['dossier_applicant_only_latency']['mean_ms']}ms p50={res['dossier_applicant_only_latency']['p50_ms']}ms", flush=True)
        return res

    core = ov.Core()
    for threads in threads_list:
        torch.set_num_threads(threads)

        # 1. PyTorch FP32
        def pt_run(ids, mask, geom):
            with torch.no_grad():
                return model(
                    torch.from_numpy(ids.astype(np.int64)),
                    torch.from_numpy(mask.astype(np.int64)),
                    torch.from_numpy(geom),
                ).numpy()

        results[f"pytorch_fp32_t{threads}_l256"] = run_re_variant("pytorch_fp32", pt_run, 256, threads)

        # 2. ONNX FP32
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        sess_fp32 = ort.InferenceSession(str(onnx_fp32), sess_options=so, providers=["CPUExecutionProvider"])
        results[f"onnx_fp32_t{threads}_l256"] = run_re_variant(
            "onnx_fp32",
            lambda ids, mask, g, s=sess_fp32: s.run(None, {"input_ids": ids.astype(np.int64), "attention_mask": mask.astype(np.int64), "geom": g})[0],
            256,
            threads,
        )

        # 3. ONNX Dynamic INT8 (test both len=256 and len=192)
        sess_int8 = ort.InferenceSession(str(onnx_int8), sess_options=so, providers=["CPUExecutionProvider"])
        for ml in (256, 192):
            results[f"onnx_int8_t{threads}_l{ml}"] = run_re_variant(
                "onnx_int8_dyn",
                lambda ids, mask, g, s=sess_int8: s.run(None, {"input_ids": ids.astype(np.int64), "attention_mask": mask.astype(np.int64), "geom": g})[0],
                ml,
                threads,
            )

        # 4. OpenVINO FP32
        ov_cfg = {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY"}
        compiled_fp32 = core.compile_model(str(ov_fp32_dir / "model.xml"), "CPU", ov_cfg)
        req_fp32 = compiled_fp32.create_infer_request()
        results[f"openvino_fp32_t{threads}_l256"] = run_re_variant(
            "openvino_fp32",
            lambda ids, mask, g, rq=req_fp32: rq.infer({"input_ids": ids.astype(np.int64), "attention_mask": mask.astype(np.int64), "geom": g})[0],
            256,
            threads,
        )

        # 5. OpenVINO INT8
        if ov_int8_ok:
            compiled_int8 = core.compile_model(str(ov_int8_dir / "model.xml"), "CPU", ov_cfg)
            req_int8 = compiled_int8.create_infer_request()
            for ml in (256, 192):
                results[f"openvino_int8_t{threads}_l{ml}"] = run_re_variant(
                    "openvino_int8",
                    lambda ids, mask, g, rq=req_int8: rq.infer({"input_ids": ids.astype(np.int64), "attention_mask": mask.astype(np.int64), "geom": g})[0],
                    ml,
                    threads,
                )

    return results


def benchmark_ser(dataset_dir: Path, ser_model_dir: Path, out_dir: Path, threads_list: list[int]) -> dict:
    print("\n================ SER v2 EXPORT & BENCHMARK ================", flush=True)
    test_pages = read_rows(dataset_dir / "test.jsonl")
    processor = AutoProcessor.from_pretrained(ser_model_dir, apply_ocr=False)
    model = AutoModelForTokenClassification.from_pretrained(ser_model_dir)
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    ser_export_dir = out_dir / "ser_v2_exports"
    ser_export_dir.mkdir(parents=True, exist_ok=True)
    onnx_fp32 = ser_export_dir / "ser_v2_fp32.onnx"
    onnx_int8 = ser_export_dir / "ser_v2_int8_matmul.onnx"
    ov_fp32_dir = ser_export_dir / "ser_v2_ov_fp32"
    ov_int8_dir = ser_export_dir / "ser_v2_ov_int8"

    # Wrapper so ONNX export only takes the 4 standard tensors
    class SerWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, bbox, pixel_values):
            return self.m(
                input_ids=input_ids,
                attention_mask=attention_mask,
                bbox=bbox,
                pixel_values=pixel_values,
            ).logits

    if not onnx_fp32.exists():
        print("Exporting SER v2 (LayoutLMv3-base) -> ONNX FP32...", flush=True)
        p0 = test_pages[0]
        img0 = Image.open(dataset_dir / p0["image_path"]).convert("RGB")
        enc0 = processor(
            img0,
            p0["words"],
            boxes=p0["boxes"],
            truncation=True,
            max_length=512,
            padding="max_length",
            return_tensors="pt",
        )
        torch.onnx.export(
            SerWrapper(model),
            (enc0["input_ids"], enc0["attention_mask"], enc0["bbox"], enc0["pixel_values"]),
            str(onnx_fp32),
            input_names=["input_ids", "attention_mask", "bbox", "pixel_values"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "bbox": {0: "batch", 1: "seq"},
                "pixel_values": {0: "batch"},
                "logits": {0: "batch", 1: "seq"},
            },
            opset_version=17,
            dynamo=False,
        )
        print(f"Exported {onnx_fp32} ({onnx_fp32.stat().st_size / 1e6:.1f} MB)", flush=True)

    if not onnx_int8.exists():
        print("Quantizing SER v2 -> ONNX Dynamic INT8 (MatMul only, keeping Conv FP32)...", flush=True)
        quantize_dynamic(
            str(onnx_fp32),
            str(onnx_int8),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QInt8,
        )
        print(f"Exported {onnx_int8} ({onnx_int8.stat().st_size / 1e6:.1f} MB)", flush=True)

    ov_fp32_ok = False
    try:
        if not (ov_fp32_dir / "model.xml").exists():
            print("Converting SER v2 ONNX FP32 -> OpenVINO IR...", flush=True)
            ov_fp32_dir.mkdir(parents=True, exist_ok=True)
            ov_m = ov.convert_model(str(onnx_fp32))
            ov.save_model(ov_m, str(ov_fp32_dir / "model.xml"), compress_to_fp16=False)
        ov_fp32_ok = True
    except Exception as exc:
        print("SER OpenVINO FP32 conversion failed:", exc, flush=True)

    ov_int8_ok = False
    try:
        if not (ov_int8_dir / "model.xml").exists():
            print("Converting SER v2 ONNX INT8 -> OpenVINO IR...", flush=True)
            ov_int8_dir.mkdir(parents=True, exist_ok=True)
            ov_m8 = ov.convert_model(str(onnx_int8))
            ov.save_model(ov_m8, str(ov_int8_dir / "model.xml"), compress_to_fp16=False)
        ov_int8_ok = True
    except Exception as exc:
        print("SER OpenVINO INT8 conversion failed:", exc, flush=True)

    def run_ser_variant(name: str, runner_fn, threads: int) -> dict:
        page_ms = []
        all_preds: list[list[str]] = []

        # Warmup on page 0
        img0 = Image.open(dataset_dir / test_pages[0]["image_path"]).convert("RGB")
        enc0 = processor(
            img0,
            test_pages[0]["words"],
            boxes=test_pages[0]["boxes"],
            truncation=True,
            max_length=512,
            stride=128,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="np",
        )
        _ = runner_fn(
            np.asarray(enc0["input_ids"][:1], dtype=np.int64),
            np.asarray(enc0["attention_mask"][:1], dtype=np.int64),
            np.asarray(enc0["bbox"][:1], dtype=np.int64),
            np.asarray(enc0["pixel_values"][:1], dtype=np.float32),
        )

        for page in test_pages:
            t0 = time.perf_counter()
            img = Image.open(dataset_dir / page["image_path"]).convert("RGB")
            enc = processor(
                img,
                page["words"],
                boxes=page["boxes"],
                truncation=True,
                max_length=512,
                stride=128,
                return_overflowing_tokens=True,
                padding=True,
                return_tensors="np",
            )
            n_words = len(page["words"])
            best_score = [-1e9] * n_words
            word_pred = ["O"] * n_words

            input_ids_arr = np.asarray(enc["input_ids"], dtype=np.int64)
            attn_arr = np.asarray(enc["attention_mask"], dtype=np.int64)
            bbox_arr = np.asarray(enc["bbox"], dtype=np.int64)
            pix_arr = np.asarray(enc["pixel_values"], dtype=np.float32)
            n_chunks = input_ids_arr.shape[0]
            for c in range(n_chunks):
                logits = runner_fn(
                    input_ids_arr[c : c + 1],
                    attn_arr[c : c + 1],
                    bbox_arr[c : c + 1],
                    pix_arr[c : c + 1],
                )[0]  # (seq, num_labels)
                word_ids = enc.word_ids(batch_index=c)
                seen_in_chunk = set()
                for tok_idx, wid in enumerate(word_ids):
                    if wid is None or wid in seen_in_chunk or wid >= n_words:
                        continue
                    seen_in_chunk.add(wid)
                    row_logits = logits[tok_idx]
                    pred_id = int(np.argmax(row_logits))
                    score = float(row_logits[pred_id])
                    if score > best_score[wid]:
                        best_score[wid] = score
                        word_pred[wid] = id2label[pred_id]

            page_ms.append((time.perf_counter() - t0) * 1000.0)
            all_preds.append(word_pred)

        metrics = score_ser_pages(test_pages, all_preds)
        res = {
            "variant": name,
            "threads": threads,
            **metrics,
            "page_latency": latency_stats(page_ms),
        }
        print(f"  [SER] {name:20s} t={threads} | F1={res['entity_f1']:.4f} (P={res['entity_precision']:.4f} R={res['entity_recall']:.4f} tokAcc={res['token_accuracy']:.4f}) | mean={res['page_latency']['mean_ms']}ms p50={res['page_latency']['p50_ms']}ms p95={res['page_latency']['p95_ms']}ms", flush=True)
        return res

    results = {}
    core = ov.Core()
    for threads in threads_list:
        torch.set_num_threads(threads)

        # 1. PyTorch FP32
        def pt_run(ids, mask, bbox, pix):
            with torch.no_grad():
                return model(
                    input_ids=torch.from_numpy(ids.astype(np.int64)),
                    attention_mask=torch.from_numpy(mask.astype(np.int64)),
                    bbox=torch.from_numpy(bbox.astype(np.int64)),
                    pixel_values=torch.from_numpy(pix.astype(np.float32)),
                ).logits.numpy()

        results[f"pytorch_fp32_t{threads}"] = run_ser_variant("pytorch_fp32", pt_run, threads)

        # 2. ONNX FP32
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        s_fp32 = ort.InferenceSession(str(onnx_fp32), sess_options=so, providers=["CPUExecutionProvider"])
        results[f"onnx_fp32_t{threads}"] = run_ser_variant(
            "onnx_fp32",
            lambda ids, mask, bbox, pix, s=s_fp32: s.run(None, {"input_ids": ids.astype(np.int64), "attention_mask": mask.astype(np.int64), "bbox": bbox.astype(np.int64), "pixel_values": pix.astype(np.float32)})[0],
            threads,
        )

        # 3. ONNX Dynamic INT8 (MatMul)
        s_int8 = ort.InferenceSession(str(onnx_int8), sess_options=so, providers=["CPUExecutionProvider"])
        results[f"onnx_int8_t{threads}"] = run_ser_variant(
            "onnx_int8_matmul",
            lambda ids, mask, bbox, pix, s=s_int8: s.run(None, {"input_ids": ids.astype(np.int64), "attention_mask": mask.astype(np.int64), "bbox": bbox.astype(np.int64), "pixel_values": pix.astype(np.float32)})[0],
            threads,
        )

        # 4. OpenVINO FP32
        ov_cfg = {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY"}
        if ov_fp32_ok:
            c_fp32 = core.compile_model(str(ov_fp32_dir / "model.xml"), "CPU", ov_cfg)
            rq_fp32 = c_fp32.create_infer_request()
            results[f"openvino_fp32_t{threads}"] = run_ser_variant(
                "openvino_fp32",
                lambda ids, mask, bbox, pix, rq=rq_fp32: rq.infer({"input_ids": ids.astype(np.int64), "attention_mask": mask.astype(np.int64), "bbox": bbox.astype(np.int64), "pixel_values": pix.astype(np.float32)})[0],
                threads,
            )

        # 5. OpenVINO INT8
        if ov_int8_ok:
            c_int8 = core.compile_model(str(ov_int8_dir / "model.xml"), "CPU", ov_cfg)
            rq_int8 = c_int8.create_infer_request()
            results[f"openvino_int8_t{threads}"] = run_ser_variant(
                "openvino_int8",
                lambda ids, mask, bbox, pix, rq=rq_int8: rq.infer({"input_ids": ids.astype(np.int64), "attention_mask": mask.astype(np.int64), "bbox": bbox.astype(np.int64), "pixel_values": pix.astype(np.float32)})[0],
                threads,
            )

    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--ser-model-dir", type=Path, required=True)
    p.add_argument("--re-model-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--threads", type=int, nargs="+", default=[4, 8])
    a = p.parse_args()

    a.output_dir.mkdir(parents=True, exist_ok=True)
    ser_res = benchmark_ser(a.dataset_dir, a.ser_model_dir, a.output_dir, a.threads)
    re_res = benchmark_re(a.dataset_dir, a.re_model_dir, a.output_dir, a.threads)

    report = {"ser": ser_res, "re": re_res}
    out_file = a.output_dir / "cpu_optimization_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full report to {out_file}", flush=True)


if __name__ == "__main__":
    main()
