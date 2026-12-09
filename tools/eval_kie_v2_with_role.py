"""True End-to-End CPU Evaluation WITH Applicant Role Classifier (ZERO ORACLE):
Raw OCR + Images -> SER v2 (OpenVINO FP32, 8t) -> Applicant Role Classifier (XLM-R, 8t)
-> Name-Variant Clustering + 1-to-1 Passport Pairing -> RE v2 (PyTorch FP32, 8t, len=256) -> JSON.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import openvino as ov
import torch
from PIL import Image
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoProcessor,
    AutoTokenizer,
)

from tools.eval_kie_v2_end_to_end import (
    FIELD_FOR_LABEL,
    build_pair_inputs,
    cluster_name_variants,
    extract_ser_entities_from_page,
    id_key,
    read_jsonl,
)
from tools.train_grounded_kie_re_transformer import TransformerLayoutRE


def build_role_text_from_entity(full_text: str, ent: dict, n_pages: int) -> tuple[str, str]:
    start, end = ent["start"], ent["end"]
    lbl = ent["label"]
    header = (
        f"entity_type: {lbl} | page: {ent['page_order'] + 1}/{max(1, n_pages)} | "
        f"y_pos: {ent['cy']:.2f} | text: {ent['text']}"
    )
    ws, we = max(0, start - 200), min(len(full_text), end + 200)
    ctx = (
        full_text[ws:start]
        + f" [ENTITY:{lbl}] "
        + full_text[start:end]
        + " [/ENTITY] "
        + full_text[end:we]
    )
    return header, " ".join(ctx.split())


def cluster_distance(a_list: list[dict], b_list: list[dict]) -> tuple[float, float, float]:
    """Smaller is closer: (min page_delta, min same-page y_delta, min char distance)."""
    best = (999.0, 999.0, 1e9)
    for a in a_list:
        for b in b_list:
            pd = abs(a["page_order"] - b["page_order"])
            yd = abs(a["cy"] - b["cy"]) if pd == 0 else 10.0 + pd
            cd = abs(a["start"] - b["start"])
            cand = (float(pd), float(yd), float(cd))
            if cand < best:
                best = cand
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--ser-model-dir", type=Path, required=True)
    p.add_argument("--ser-ov-xml", type=Path, required=True)
    p.add_argument("--role-model-dir", type=Path, required=True)
    p.add_argument("--re-model-dir", type=Path, required=True)
    p.add_argument("--output-file", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()

    torch.set_num_threads(a.threads)

    # 1. SER v2 (OpenVINO FP32, 8t)
    processor = AutoProcessor.from_pretrained(a.ser_model_dir, apply_ocr=False)
    ser_cfg_model = AutoModelForTokenClassification.from_pretrained(a.ser_model_dir)
    id2label = {int(k): v for k, v in ser_cfg_model.config.id2label.items()}
    del ser_cfg_model
    core = ov.Core()
    ser_compiled = core.compile_model(
        str(a.ser_ov_xml), "CPU", {"INFERENCE_NUM_THREADS": a.threads, "PERFORMANCE_HINT": "LATENCY"}
    )
    ser_req = ser_compiled.create_infer_request()

    # 2. Applicant Role Classifier (PyTorch FP32, 8t, len=192)
    role_cfg = json.loads((a.role_model_dir / "role_config.json").read_text(encoding="utf-8"))
    role_thr = float(role_cfg["threshold"])
    role_max_len = int(role_cfg.get("max_length", 192))
    role_tok = AutoTokenizer.from_pretrained(a.role_model_dir / "best_model")
    role_model = AutoModelForSequenceClassification.from_pretrained(a.role_model_dir / "best_model")
    role_model.eval()

    def score_roles(pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        probs = []
        with torch.inference_mode():
            for s in range(0, len(pairs), 64):
                chunk = pairs[s : s + 64]
                enc = role_tok(
                    [c[0] for c in chunk],
                    [c[1] for c in chunk],
                    truncation=True,
                    max_length=role_max_len,
                    padding=True,
                    return_tensors="pt",
                )
                logits = role_model(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
                ).logits.squeeze(-1)
                probs.extend(logits.sigmoid().tolist())
        return probs

    # 3. RE v2 (PyTorch FP32, 8t, len=256)
    re_cfg = json.loads((a.re_model_dir / "config.json").read_text(encoding="utf-8"))
    geom_keys = re_cfg["geom_keys"]
    geom_mean = np.array(re_cfg["geom_mean"], dtype=np.float32)
    geom_std = np.array(re_cfg["geom_std"], dtype=np.float32)
    re_threshold = float(re_cfg["threshold"])
    re_tokenizer = AutoTokenizer.from_pretrained(a.re_model_dir / "tokenizer")
    re_model = TransformerLayoutRE(re_cfg["model_name"], geom_dim=len(geom_keys))
    re_model.load_state_dict(torch.load(a.re_model_dir / "model.pt", map_location="cpu"))
    re_model.eval()

    def score_re_pairs(pair_specs: list[tuple[str, str, list[float]]]) -> list[float]:
        if not pair_specs:
            return []
        probs = []
        with torch.inference_mode():
            for s in range(0, len(pair_specs), 64):
                chunk = pair_specs[s : s + 64]
                enc = re_tokenizer(
                    [c[0] for c in chunk],
                    [c[1] for c in chunk],
                    truncation=True,
                    max_length=256,
                    padding=True,
                    return_tensors="pt",
                )
                g_np = (np.array([c[2] for c in chunk], dtype=np.float32) - geom_mean) / geom_std
                logits = re_model(enc["input_ids"], enc["attention_mask"], torch.from_numpy(g_np))
                probs.extend(logits.sigmoid().tolist())
        return probs

    test_pages = read_jsonl(a.dataset_dir / "test.jsonl")
    test_rels = read_jsonl(a.dataset_dir / "re_test.jsonl")

    pages_by_case: dict[str, list[dict]] = defaultdict(list)
    for pg in test_pages:
        pages_by_case[pg["record_id"]].append(pg)
    for rid in pages_by_case:
        pages_by_case[rid].sort(key=lambda x: x["page_number"])

    gold_by_case: dict[str, dict] = {}
    for rid, pgs in pages_by_case.items():
        audited = bool(pgs[0].get("human_individually_audited"))
        rels = [r for r in test_rels if r["record_id"] == rid and r["decision"] == "LINK"]
        gold_app_ids = sorted({r["subject_id"] for r in rels if r["subject_kind"] == "APPLICANT"})
        gold_field_vals: dict[str, set[str]] = defaultdict(set)
        for pg in pgs:
            ents, _, _ = extract_ser_entities_from_page(pg, pg["labels"], [1.0] * len(pg["words"]), 0, 0)
            for e in ents:
                if e["label"] in FIELD_FOR_LABEL:
                    gold_field_vals[e["label"]].add(id_key(e["text"]))
        gold_by_case[rid] = {
            "audited": audited,
            "n_applicants": len(gold_app_ids),
            "gold_values_by_label": gold_field_vals,
        }

    # Warmup all 3 models
    p0 = test_pages[0]
    img0 = Image.open(a.dataset_dir / p0["image_path"]).convert("RGB")
    enc0 = processor(img0, p0["words"], boxes=p0["boxes"], truncation=True, max_length=512, padding=True, return_tensors="np")
    _ = ser_req.infer({
        "input_ids": np.asarray(enc0["input_ids"][:1], dtype=np.int64),
        "attention_mask": np.asarray(enc0["attention_mask"][:1], dtype=np.int64),
        "bbox": np.asarray(enc0["bbox"][:1], dtype=np.int64),
        "pixel_values": np.asarray(enc0["pixel_values"][:1], dtype=np.float32),
    })
    _ = score_roles([("entity_type: FULL_NAME", "warmup")])
    _ = score_re_pairs([("field: applicant.full_name", "warmup", [0.0] * len(geom_keys))])

    case_reports = []
    for idx_case, (rid, pgs) in enumerate(sorted(pages_by_case.items()), 1):
        t_start = time.perf_counter()

        # STEP 1: SER v2 (OpenVINO FP32, 8t)
        t_ser0 = time.perf_counter()
        all_entities = []
        text_parts = []
        offset = 0
        for p_order, pg in enumerate(pgs):
            img = Image.open(a.dataset_dir / pg["image_path"]).convert("RGB")
            enc = processor(
                img,
                pg["words"],
                boxes=pg["boxes"],
                truncation=True,
                max_length=512,
                stride=128,
                return_overflowing_tokens=True,
                padding=True,
                return_tensors="np",
            )
            n_words = len(pg["words"])
            best_score = [-1e9] * n_words
            word_pred = ["O"] * n_words
            word_prob = [1.0] * n_words

            in_ids = np.asarray(enc["input_ids"], dtype=np.int64)
            in_mask = np.asarray(enc["attention_mask"], dtype=np.int64)
            in_bbox = np.asarray(enc["bbox"], dtype=np.int64)
            in_pix = np.asarray(enc["pixel_values"], dtype=np.float32)

            for c in range(in_ids.shape[0]):
                logits = ser_req.infer({
                    "input_ids": in_ids[c : c + 1],
                    "attention_mask": in_mask[c : c + 1],
                    "bbox": in_bbox[c : c + 1],
                    "pixel_values": in_pix[c : c + 1],
                })[0][0]
                word_ids = enc.word_ids(batch_index=c)
                seen = set()
                for tidx, wid in enumerate(word_ids):
                    if wid is None or wid in seen or wid >= n_words:
                        continue
                    seen.add(wid)
                    row = logits[tidx]
                    pid = int(np.argmax(row))
                    sc = float(row[pid])
                    if sc > best_score[wid]:
                        best_score[wid] = sc
                        word_pred[wid] = id2label[pid]
                        ex = np.exp(row - np.max(row))
                        word_prob[wid] = float(ex[pid] / np.sum(ex))

            ents, ptxt, offset = extract_ser_entities_from_page(pg, word_pred, word_prob, p_order, offset)
            all_entities.extend(ents)
            text_parts.append(ptxt)
        full_text = "\n\n".join(text_parts)
        ser_ms = (time.perf_counter() - t_ser0) * 1000.0

        # STEP 2: Applicant Role Classifier + Clean Clustering & 1-to-1 Passport Pairing
        t_role0 = time.perf_counter()
        role_cands = [e for e in all_entities if e["label"] in ("FULL_NAME", "PASSPORT_NUMBER")]
        role_inputs = [build_role_text_from_entity(full_text, e, len(pgs)) for e in role_cands]
        role_probs = score_roles(role_inputs)

        app_names = []
        app_pps = []
        dropped_names = []
        for e, pr in zip(role_cands, role_probs, strict=True):
            e["role_prob"] = pr
            if e["label"] == "FULL_NAME":
                if pr >= role_thr:
                    app_names.append(e)
                else:
                    dropped_names.append((e["text"], round(pr, 3)))
            elif e["label"] == "PASSPORT_NUMBER":
                if pr >= role_thr and len(id_key(e["text"])) >= 5:
                    app_pps.append(e)

        name_clusters = cluster_name_variants(app_names)
        pp_map: dict[str, list[dict]] = defaultdict(list)
        for e in app_pps:
            pp_map[id_key(e["text"])].append(e)
        pp_clusters = list(pp_map.values())

        # Greedy 1-to-1 pairing of passport clusters to nearest name cluster
        applicants: list[dict] = []
        used_name_idx: set[int] = set()
        used_pp_idx: set[int] = set()
        pair_candidates = []
        for ni, ncl in enumerate(name_clusters):
            for pi, pcl in enumerate(pp_clusters):
                dist = cluster_distance(ncl, pcl)
                pair_candidates.append((dist, ni, pi))
        pair_candidates.sort(key=lambda x: x[0])

        for dist, ni, pi in pair_candidates:
            if ni in used_name_idx or pi in used_pp_idx:
                continue
            used_name_idx.add(ni)
            used_pp_idx.add(pi)
            applicants.append(
                {"id": f"app_{len(applicants)+1}", "anchors": [*name_clusters[ni], *pp_clusters[pi]]}
            )

        # Remaining applicant name clusters (applicants without passport on note)
        for ni, ncl in enumerate(name_clusters):
            if ni not in used_name_idx:
                applicants.append({"id": f"app_{len(applicants)+1}", "anchors": list(ncl)})

        # Remaining applicant passport clusters without any linked name
        fallback_reasons = []
        for pi, pcl in enumerate(pp_clusters):
            if pi not in used_pp_idx:
                fallback_reasons.append(f"UNPAIRED_APPLICANT_PASSPORT:{pcl[0]['text']}")
                applicants.append({"id": f"app_{len(applicants)+1}", "anchors": list(pcl)})

        if not applicants:
            fallback_reasons.append("NO_APPLICANT_FOUND")
        role_ms = (time.perf_counter() - t_role0) * 1000.0

        # STEP 3: RE v2 Full Field Linking (only to clean applicants!)
        t_re0 = time.perf_counter()
        pred_values_by_label: dict[str, set[str]] = defaultdict(set)
        app_link_specs = []
        app_link_meta = []
        for e in all_entities:
            if e["label"] not in FIELD_FOR_LABEL:
                continue
            scope, fkey = FIELD_FOR_LABEL[e["label"]]
            if scope == "CASE":
                pred_values_by_label[e["label"]].add(id_key(e["text"]))
            else:
                # Skip entities already rejected as NON_APPLICANT by Role Classifier
                if e["label"] in ("FULL_NAME", "PASSPORT_NUMBER") and e.get("role_prob", 1.0) < role_thr:
                    continue
                for app in applicants:
                    app_link_specs.append(
                        build_pair_inputs(
                            full_text, app["anchors"], e, fkey, "APPLICANT", len(applicants), geom_keys
                        )
                    )
                    app_link_meta.append((app["id"], e))

        link_probs = score_re_pairs(app_link_specs)
        for (aid, e), pr in zip(app_link_meta, link_probs, strict=True):
            if pr >= re_threshold:
                pred_values_by_label[e["label"]].add(id_key(e["text"]))
        re_ms = (time.perf_counter() - t_re0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        g = gold_by_case[rid]
        ok = len(applicants) == g["n_applicants"]
        print(
            f"[{idx_case:02d}/23] {rid[:8]} pages={len(pgs)} gold_app={g['n_applicants']} pred_app={len(applicants)} match={ok} "
            f"ser={ser_ms:.0f}ms role={role_ms:.0f}ms re={re_ms:.0f}ms total={total_ms:.0f}ms dropped={len(dropped_names)}",
            flush=True,
        )
        case_reports.append(
            {
                "record_id": rid,
                "pages": len(pgs),
                "human_audited": g["audited"],
                "gold_applicants": g["n_applicants"],
                "pred_applicants": len(applicants),
                "applicant_count_exact": ok,
                "dropped_non_applicants": len(dropped_names),
                "needs_llm_fallback": bool(fallback_reasons),
                "fallback_reasons": fallback_reasons,
                "ser_ms": round(ser_ms, 1),
                "role_ms": round(role_ms, 1),
                "re_ms": round(re_ms, 1),
                "total_kie_ms": round(total_ms, 1),
                "gold_vals": {k: sorted(v) for k, v in g["gold_values_by_label"].items()},
                "pred_vals": {k: sorted(v) for k, v in pred_values_by_label.items()},
            }
        )

    def agg(subset: list[dict], name: str) -> dict:
        n = len(subset)
        app_exact = sum(c["applicant_count_exact"] for c in subset)
        fb = sum(c["needs_llm_fallback"] for c in subset)
        key_labels = [
            "NOTE_NUMBER",
            "SENDER_ORGANIZATION",
            "RECIPIENT_ORGANIZATION",
            "FULL_NAME",
            "PASSPORT_NUMBER",
            "DATE_OF_BIRTH",
            "GENDER",
            "NATIONALITY",
            "VISA_TYPE",
            "NUMBER_OF_ENTRIES",
            "PASSPORT_TYPE",
            "PASSPORT_ISSUE_DATE",
            "PASSPORT_EXPIRATION",
            "PROPOSED_PLACE_OF_VISA_COLLECTION",
        ]
        field_stats = {}
        for lbl in key_labels:
            tp = fp = fn = 0
            for c in subset:
                gs = set(c["gold_vals"].get(lbl, []))
                ps = set(c["pred_vals"].get(lbl, []))
                tp += len(gs & ps)
                fp += len(ps - gs)
                fn += len(gs - ps)
            p_ = tp / (tp + fp) if (tp + fp) else 0.0
            r_ = tp / (tp + fn) if (tp + fn) else 0.0
            f1_ = 2 * p_ * r_ / (p_ + r_) if (p_ + r_) else 0.0
            field_stats[lbl] = {"f1": round(f1_, 4), "p": round(p_, 4), "r": round(r_, 4)}
        totals = [c["total_kie_ms"] for c in subset]
        return {
            "subset": name,
            "cases": n,
            "applicant_count_exact": f"{app_exact}/{n} ({app_exact/max(n,1):.1%})",
            "fallback_flagged": f"{fb}/{n} ({fb/max(n,1):.1%})",
            "mean_kie_ms": round(statistics.mean(totals), 1) if totals else 0,
            "p50_kie_ms": round(statistics.median(totals), 1) if totals else 0,
            "p95_kie_ms": round(sorted(totals)[min(n - 1, int(0.95 * (n - 1)))], 1) if totals else 0,
            "field_e2e_f1": field_stats,
        }

    summary = {
        "threads": a.threads,
        "all_23_test": agg(case_reports, "all_23_test"),
        "human_audited_18": agg([c for c in case_reports if c["human_audited"]], "human_audited_18"),
        "cases": [{k: v for k, v in c.items() if k not in ("gold_vals", "pred_vals")} for c in case_reports],
    }
    a.output_file.parent.mkdir(parents=True, exist_ok=True)
    a.output_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["all_23_test"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
