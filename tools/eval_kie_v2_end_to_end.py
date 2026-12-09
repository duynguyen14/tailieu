"""True End-to-End CPU Evaluation (ZERO ORACLE):
Raw OCR + Page Images -> SER v2 (OpenVINO FP32, 8t) -> 4-Branch Identity Resolution
-> RE v2 (PyTorch FP32, 8t, len=256) -> Final Business Fields vs Approved Gold Test (23 cases).
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import statistics
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import openvino as ov
import torch
from PIL import Image
from transformers import AutoModelForTokenClassification, AutoProcessor, AutoTokenizer

from tools.train_grounded_kie_re_transformer import TransformerLayoutRE


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

FIELD_FOR_LABEL = {
    "NOTE_NUMBER": ("CASE", "note.note_number"),
    "NOTE_ISSUE_DATE": ("CASE", "note.issue_date"),
    "NOTE_ISSUE_PLACE": ("CASE", "note.issue_place"),
    "SENDER_ORGANIZATION": ("CASE", "note.sender_organization"),
    "RECIPIENT_ORGANIZATION": ("CASE", "note.recipient_organization"),
    "REFERENCE_NUMBER": ("CASE", "note.reference_number"),
    "FULL_NAME": ("APPLICANT", "applicant.full_name"),
    "PASSPORT_NUMBER": ("APPLICANT", "applicant.passport_number"),
    "DATE_OF_BIRTH": ("APPLICANT", "applicant.date_of_birth"),
    "GENDER": ("APPLICANT", "applicant.gender"),
    "NATIONALITY": ("APPLICANT", "applicant.nationality"),
    "PASSPORT_TYPE": ("APPLICANT", "applicant.passport_type"),
    "PASSPORT_ISSUE_DATE": ("APPLICANT", "applicant.passport_issue_date"),
    "PASSPORT_EXPIRATION": ("APPLICANT", "applicant.passport_expiration"),
    "PASSPORT_ISSUING_AUTHORITY": ("APPLICANT", "applicant.passport_issuing_authority"),
    "VISA_TYPE": ("APPLICANT", "applicant.visa_type"),
    "NUMBER_OF_ENTRIES": ("APPLICANT", "applicant.number_of_entries"),
    "PROPOSED_PLACE_OF_VISA_COLLECTION": ("APPLICANT", "applicant.proposed_place_of_visa_collection"),
    "PORT_OF_ENTRY": ("APPLICANT", "applicant.port_of_entry"),
    "ENTRY_DATE": ("APPLICANT", "applicant.entry_date"),
    "EXIT_DATE": ("APPLICANT", "applicant.exit_date"),
    "JOB_TITLE": ("APPLICANT", "applicant.job_title"),
    "ORGANIZATION": ("APPLICANT", "applicant.organization"),
    "OCCUPATION": ("APPLICANT", "applicant.occupation"),
}

SUPPORT_FIELDS = {
    "applicant.gender",
    "applicant.visa_type",
    "applicant.entry_date",
    "applicant.passport_type",
    "applicant.nationality",
    "applicant.job_title",
    "applicant.number_of_entries",
}


def strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(
        c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)
    )


def id_key(s: str) -> str:
    return "".join(c for c in strip_accents(s).upper() if c.isalnum())


def name_tokens(s: str) -> list[str]:
    clean = strip_accents(s).upper()
    toks = re.findall(r"[A-Z0-9]+", clean)
    # Remove common titles/honorifics if accidentally attached
    stop = {"MR", "MRS", "MS", "MISS", "DR", "PROF", "ONG", "BA", "CO", "ANH", "CHI", "MADAME", "MONSIEUR"}
    filtered = [t for t in toks if t not in stop]
    return filtered or toks


def names_match_variant(a: str, b: str) -> bool:
    """True if two full_name strings are the same person (bilingual reorder or minor OCR typo)."""
    ka, kb = id_key(a), id_key(b)
    if not ka or not kb:
        return False
    if ka == kb:
        return True
    ta, tb = name_tokens(a), name_tokens(b)
    if sorted(ta) == sorted(tb):
        return True
    # Token-set fuzzy match (handles 1-2 char OCR typo + word reorder, e.g. Hirakawa vs Hirakawva)
    sa, sb = " ".join(sorted(ta)), " ".join(sorted(tb))
    if len(sa) >= 6 and len(sb) >= 6:
        ratio = difflib.SequenceMatcher(None, sa, sb).ratio()
        if ratio >= 0.86:
            return True
    # Subset match when middle name is omitted on one page (at least 2 matching tokens)
    set_a, set_b = set(ta), set(tb)
    if len(set_a & set_b) >= 2 and (set_a <= set_b or set_b <= set_a):
        return True
    return False


def cluster_name_variants(name_entities: list[dict]) -> list[list[dict]]:
    """Group FULL_NAME entities that represent the same person."""
    clusters: list[list[dict]] = []
    for ent in name_entities:
        placed = False
        for cl in clusters:
            if any(names_match_variant(ent["text"], other["text"]) for other in cl):
                cl.append(ent)
                placed = True
                break
        if not placed:
            clusters.append([ent])
    return clusters


def extract_ser_entities_from_page(
    page_row: dict,
    pred_labels: list[str],
    word_confs: list[float],
    page_order: int,
    text_offset: int,
) -> tuple[list[dict], str, int]:
    """Convert predicted BIO labels on 1 page into grounded entity dicts + synthetic page text."""
    words = page_row["words"]
    boxes = page_row["boxes"]  # normalized [0..1000]
    w_starts = []
    w_ends = []
    cur = text_offset
    parts = []
    for i, w in enumerate(words):
        if i > 0:
            parts.append(" ")
            cur += 1
        w_starts.append(cur)
        parts.append(w)
        cur += len(w)
        w_ends.append(cur)
    page_text = "".join(parts)

    entities = []
    cur_type = None
    cur_idxs: list[int] = []

    def flush():
        nonlocal cur_type, cur_idxs
        if cur_type is not None and cur_idxs:
            s_char = w_starts[cur_idxs[0]]
            e_char = w_ends[cur_idxs[-1]]
            txt = " ".join(words[i] for i in cur_idxs)
            x1 = min(boxes[i][0] for i in cur_idxs) / 1000.0
            y1 = min(boxes[i][1] for i in cur_idxs) / 1000.0
            x2 = max(boxes[i][2] for i in cur_idxs) / 1000.0
            y2 = max(boxes[i][3] for i in cur_idxs) / 1000.0
            conf = float(min(word_confs[i] for i in cur_idxs))
            entities.append(
                {
                    "entity_id": f"p{page_order}_e{len(entities)}",
                    "label": cur_type,
                    "text": txt,
                    "start": s_char,
                    "end": e_char,
                    "page_order": page_order,
                    "cx": (x1 + x2) / 2.0,
                    "cy": (y1 + y2) / 2.0,
                    "y1": y1,
                    "y2": y2,
                    "confidence": conf,
                }
            )
        cur_type = None
        cur_idxs = []

    for i, lbl in enumerate(pred_labels):
        if lbl.startswith("B-"):
            flush()
            cur_type = lbl[2:]
            cur_idxs = [i]
        elif lbl.startswith("I-"):
            t = lbl[2:]
            if cur_type == t:
                cur_idxs.append(i)
            else:
                flush()
                cur_type = t
                cur_idxs = [i]
        else:
            flush()
    flush()
    return entities, page_text, cur + 2


def build_pair_inputs(
    full_text: str,
    anchor_ents: list[dict],
    entity: dict,
    field_key: str,
    subject_kind: str,
    n_applicants: int,
    geom_keys: list[str],
) -> tuple[str, str, list[float]]:
    """Build exact RE v2 (header_text, context_text, geom_vector) matching training format."""
    ent_start, ent_end = entity["start"], entity["end"]
    ent_text = entity["text"]
    ent_label = entity["label"]

    anchor_ids = {a["entity_id"] for a in anchor_ents}
    if anchor_ents:
        nearest = min(anchor_ents, key=lambda a: abs(ent_start - a["start"]))
        anc_start, anc_end = nearest["start"], nearest["end"]
        anc_text = " / ".join(a["text"] for a in anchor_ents[:2])
        distances = [ent_start - a["start"] for a in anchor_ents]
        nearest_dist = min(distances, key=abs)
        pairs = [
            (entity["page_order"] - a["page_order"], entity["cx"] - a["cx"], entity["cy"] - a["cy"])
            for a in anchor_ents
        ]
        delta = min(pairs, key=lambda d: 3 * abs(d[0]) + abs(d[1]) + abs(d[2]))
    else:
        anc_start = anc_end = -1
        anc_text = "CASE_NOTE" if subject_kind == "CASE" else "UNNAMED_APPLICANT"
        nearest_dist = len(full_text)
        delta = (20.0, 0.0, 0.0)

    same_page = float(bool(anchor_ents) and delta[0] == 0)
    same_row = float(bool(anchor_ents) and delta[0] == 0 and abs(delta[2]) < 0.025)
    feats = {
        f"field={field_key}": 1.0,
        f"subject={subject_kind}": 1.0,
        f"label={ent_label}": 1.0,
        "anchor_self": float(entity["entity_id"] in anchor_ids),
        "entity_fragments": math.log1p(1),
        "entity_length": math.log1p(max(1, ent_end - ent_start)),
        "applicants": math.log1p(max(1, n_applicants)),
        "anchor_text_distance": math.log1p(abs(nearest_dist)) / 10.0,
        "anchor_precedes": float(nearest_dist >= 0),
        "page_delta": float(delta[0]),
        "x_delta": float(delta[1]),
        "y_delta": float(delta[2]),
        "same_page": same_page,
        "same_row": same_row,
    }
    geom_vec = [feats.get(k, 0.0) for k in geom_keys]

    multi_str = "yes" if n_applicants > 1 else "no"
    header = (
        f"field: {field_key} | subject: {subject_kind} | "
        f"entity_label: {ent_label} | multi_applicant: {multi_str} | "
        f"same_page: {'yes' if same_page > 0.5 else 'no'} | "
        f"same_row: {'yes' if same_row > 0.5 else 'no'} | "
        f"page_delta: {int(round(delta[0]))} | "
        f"anchor: {anc_text} | entity: {ent_text}"
    )

    if anc_start >= 0 and abs(ent_start - anc_start) <= 320:
        w_start = max(0, min(ent_start, anc_start) - 120)
        w_end = min(len(full_text), max(ent_end, anc_end) + 120)
        markers = []
        if entity["entity_id"] in anchor_ids:
            markers.append((ent_start, ent_end, f"[ANCHOR_ENTITY:{ent_label}]", "[/ANCHOR_ENTITY]"))
        else:
            markers.append((anc_start, anc_end, "[ANCHOR]", "[/ANCHOR]"))
            markers.append((ent_start, ent_end, f"[ENTITY:{ent_label}]", "[/ENTITY]"))
        snippet = full_text[w_start:w_end]
        for ms, me, ot, ct in sorted(markers, key=lambda m: m[0], reverse=True):
            rs, re_ = max(0, ms - w_start), min(len(snippet), me - w_start)
            snippet = snippet[:rs] + f" {ot} " + snippet[rs:re_] + f" {ct} " + snippet[re_:]
        context = " ".join(snippet.split())
    else:
        es, ee = max(0, ent_start - 140), min(len(full_text), ent_end + 140)
        e_snip = (
            full_text[es:ent_start]
            + f" [ENTITY:{ent_label}] "
            + full_text[ent_start:ent_end]
            + " [/ENTITY] "
            + full_text[ent_end:ee]
        )
        if anc_start >= 0:
            as_, ae = max(0, anc_start - 100), min(len(full_text), anc_end + 100)
            a_snip = (
                full_text[as_:anc_start]
                + " [ANCHOR] "
                + full_text[anc_start:anc_end]
                + " [/ANCHOR] "
                + full_text[anc_end:ae]
            )
            context = " ".join(f"ANCHOR_CTX: {a_snip} || ENTITY_CTX: {e_snip}".split())
        else:
            context = " ".join(f"ENTITY_CTX: {e_snip}".split())
    return header, context, geom_vec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--ser-model-dir", type=Path, required=True)
    p.add_argument("--ser-ov-xml", type=Path, required=True)
    p.add_argument("--re-model-dir", type=Path, required=True)
    p.add_argument("--output-file", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()

    torch.set_num_threads(a.threads)

    # 1. Load SER v2 (OpenVINO FP32, 8 threads)
    processor = AutoProcessor.from_pretrained(a.ser_model_dir, apply_ocr=False)
    ser_cfg_model = AutoModelForTokenClassification.from_pretrained(a.ser_model_dir)
    id2label = {int(k): v for k, v in ser_cfg_model.config.id2label.items()}
    del ser_cfg_model
    core = ov.Core()
    ser_compiled = core.compile_model(
        str(a.ser_ov_xml), "CPU", {"INFERENCE_NUM_THREADS": a.threads, "PERFORMANCE_HINT": "LATENCY"}
    )
    ser_req = ser_compiled.create_infer_request()

    # 2. Load RE v2 (PyTorch FP32, 8 threads, len=256)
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

    # Load test pages & gold test relations (grouped by record_id)
    test_pages = read_jsonl(a.dataset_dir / "test.jsonl")
    test_rels = read_jsonl(a.dataset_dir / "re_test.jsonl")

    pages_by_case: dict[str, list[dict]] = defaultdict(list)
    for pg in test_pages:
        pages_by_case[pg["record_id"]].append(pg)
    for rid in pages_by_case:
        pages_by_case[rid].sort(key=lambda x: x["page_number"])

    # Build gold applicant & field sets per case from test.jsonl + re_test.jsonl
    gold_by_case: dict[str, dict] = {}
    for rid, pgs in pages_by_case.items():
        audited = bool(pgs[0].get("human_individually_audited"))
        rels = [r for r in test_rels if r["record_id"] == rid and r["decision"] == "LINK"]
        gold_app_ids = sorted({r["subject_id"] for r in rels if r["subject_kind"] == "APPLICANT"})
        # Also extract gold entity texts per label from gold BIO labels
        gold_field_vals: dict[str, set[str]] = defaultdict(set)
        for pg in pgs:
            ents, _, _ = extract_ser_entities_from_page(
                pg, pg["labels"], [1.0] * len(pg["words"]), 0, 0
            )
            for e in ents:
                if e["label"] in FIELD_FOR_LABEL:
                    gold_field_vals[e["label"]].add(id_key(e["text"]))
        gold_by_case[rid] = {
            "audited": audited,
            "n_applicants": len(gold_app_ids),
            "gold_values_by_label": gold_field_vals,
        }

    # Warmup SER + RE
    p0 = test_pages[0]
    img0 = Image.open(a.dataset_dir / p0["image_path"]).convert("RGB")
    enc0 = processor(img0, p0["words"], boxes=p0["boxes"], truncation=True, max_length=512, padding=True, return_tensors="np")
    _ = ser_req.infer({
        "input_ids": np.asarray(enc0["input_ids"][:1], dtype=np.int64),
        "attention_mask": np.asarray(enc0["attention_mask"][:1], dtype=np.int64),
        "bbox": np.asarray(enc0["bbox"][:1], dtype=np.int64),
        "pixel_values": np.asarray(enc0["pixel_values"][:1], dtype=np.float32),
    })
    _ = score_re_pairs([("field: applicant.full_name", "warmup", [0.0] * len(geom_keys))])

    case_reports = []
    for rid, pgs in sorted(pages_by_case.items()):
        t_start = time.perf_counter()

        # --- STEP 1: SER v2 (OpenVINO FP32, 8 threads) ---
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

        # --- STEP 2: 4-BRANCH IDENTITY RESOLUTION ---
        t_id0 = time.perf_counter()
        fallback_reasons = []
        pp_ents = [e for e in all_entities if e["label"] == "PASSPORT_NUMBER"]
        dob_ents = [e for e in all_entities if e["label"] == "DATE_OF_BIRTH"]
        name_ents = [e for e in all_entities if e["label"] == "FULL_NAME"]

        applicants: list[dict] = []  # each: {"id": str, "anchors": list[dict], "branch": str}
        used_name_ids: set[str] = set()

        # Branch B (and table-compatible passport/DOB grouping): group by normalized PASSPORT_NUMBER
        pp_groups: dict[str, list[dict]] = defaultdict(list)
        for e in pp_ents:
            k = id_key(e["text"])
            if len(k) >= 5:
                pp_groups[k].append(e)

        anchor_groups = list(pp_groups.values())
        group_source = "PASSPORT"
        if not anchor_groups and dob_ents:
            dob_groups: dict[str, list[dict]] = defaultdict(list)
            for e in dob_ents:
                dob_groups[id_key(e["text"])].append(e)
            anchor_groups = list(dob_groups.values())
            group_source = "DOB"

        if anchor_groups and name_ents:
            # Score every (anchor_group, name_ent) with RE v2
            specs = []
            meta = []
            for gi, grp in enumerate(anchor_groups):
                for ne in name_ents:
                    specs.append(
                        build_pair_inputs(
                            full_text, grp, ne, "applicant.full_name", "APPLICANT", len(anchor_groups), geom_keys
                        )
                    )
                    meta.append((gi, ne))
            probs = score_re_pairs(specs)
            by_group: dict[int, list[tuple[dict, float]]] = defaultdict(list)
            for (gi, ne), pr in zip(meta, probs, strict=True):
                if pr >= re_threshold:
                    by_group[gi].append((ne, pr))

            for gi, grp in enumerate(anchor_groups):
                linked = by_group.get(gi, [])
                if not linked:
                    # Check if this passport is actually a predecessor passport (no linked applicant name)
                    # Verify self-LINK on passport itself!
                    self_spec = [
                        build_pair_inputs(
                            full_text, grp, grp[0], "applicant.passport_number", "APPLICANT", len(anchor_groups), geom_keys
                        )
                    ]
                    self_p = score_re_pairs(self_spec)[0]
                    if self_p >= re_threshold:
                        fallback_reasons.append(f"PASSPORT_NO_LINKED_NAME:{grp[0]['text']}")
                    continue

                clusters = cluster_name_variants([ne for ne, _ in linked])
                if len(clusters) == 1:
                    chosen_names = clusters[0]
                    applicants.append(
                        {
                            "id": f"app_{len(applicants)+1}",
                            "anchors": [*chosen_names, *grp],
                            "branch": f"B_{group_source}",
                        }
                    )
                    for ne in chosen_names:
                        used_name_ids.add(ne["entity_id"])
                else:
                    # Multiple truly distinct names linked to same passport!
                    # Check if top cluster clearly dominates by probability margin >= 0.05
                    cl_scores = [
                        (max(pr for ne, pr in linked if ne in cl), cl) for cl in clusters
                    ]
                    cl_scores.sort(key=lambda x: x[0], reverse=True)
                    if cl_scores[0][0] >= 0.98 and (cl_scores[0][0] - cl_scores[1][0]) >= 0.05:
                        chosen_names = cl_scores[0][1]
                        applicants.append(
                            {
                                "id": f"app_{len(applicants)+1}",
                                "anchors": [*chosen_names, *grp],
                                "branch": f"B_{group_source}_MARGIN",
                            }
                        )
                        for ne in chosen_names:
                            used_name_ids.add(ne["entity_id"])
                    else:
                        fallback_reasons.append(
                            f"AMBIGUOUS_NAMES_FOR_ANCHOR:{grp[0]['text']}:({len(clusters)} distinct)"
                        )
                        # Still record top cluster for reporting
                        chosen_names = cl_scores[0][1]
                        applicants.append(
                            {
                                "id": f"app_{len(applicants)+1}",
                                "anchors": [*chosen_names, *grp],
                                "branch": "D_AMBIGUOUS",
                            }
                        )
                        for ne in chosen_names:
                            used_name_ids.add(ne["entity_id"])

        # Branch C: Unclaimed FULL_NAME clusters (handles applicants WITHOUT passport or DOB!)
        remaining_names = [e for e in name_ents if e["entity_id"] not in used_name_ids]
        if remaining_names:
            rem_clusters = cluster_name_variants(remaining_names)
            # Self-score each remaining name cluster with RE v2
            self_specs = [
                build_pair_inputs(
                    full_text, cl, cl[0], "applicant.full_name", "APPLICANT", len(applicants) + len(rem_clusters), geom_keys
                )
                for cl in rem_clusters
            ]
            self_probs = score_re_pairs(self_specs)
            support_ents = [
                e for e in all_entities if e["label"] in FIELD_FOR_LABEL and FIELD_FOR_LABEL[e["label"]][1] in SUPPORT_FIELDS
            ]
            for cl, sp in zip(rem_clusters, self_probs, strict=True):
                if sp >= re_threshold:
                    # Verify it has at least 1 nearby supporting field or is the only applicant
                    has_support = False
                    if support_ents:
                        sup_specs = [
                            build_pair_inputs(
                                full_text, cl, se, FIELD_FOR_LABEL[se["label"]][1], "APPLICANT", len(applicants) + 1, geom_keys
                            )
                            for se in support_ents[:20]
                        ]
                        sup_probs = score_re_pairs(sup_specs)
                        has_support = any(p >= re_threshold for p in sup_probs)
                    if has_support or not applicants:
                        applicants.append(
                            {
                                "id": f"app_{len(applicants)+1}",
                                "anchors": cl,
                                "branch": "C_NAME_ONLY",
                            }
                        )
                    elif 0.5 <= sp < 0.99:
                        fallback_reasons.append(f"UNCERTAIN_NAME_ONLY:{cl[0]['text']}({sp:.2f})")

        if not applicants:
            fallback_reasons.append("NO_APPLICANT_FOUND")
        id_ms = (time.perf_counter() - t_id0) * 1000.0

        # --- STEP 3: RE v2 FULL FIELD LINKING ---
        t_re0 = time.perf_counter()
        pred_values_by_label: dict[str, set[str]] = defaultdict(set)
        # Case-level entities link directly to CASE
        app_link_specs = []
        app_link_meta = []
        for e in all_entities:
            if e["label"] not in FIELD_FOR_LABEL:
                continue
            scope, fkey = FIELD_FOR_LABEL[e["label"]]
            if scope == "CASE":
                pred_values_by_label[e["label"]].add(id_key(e["text"]))
            else:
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
        case_reports.append(
            {
                "record_id": rid,
                "pages": len(pgs),
                "human_audited": g["audited"],
                "gold_applicants": g["n_applicants"],
                "pred_applicants": len(applicants),
                "applicant_count_exact": len(applicants) == g["n_applicants"],
                "branches": [x["branch"] for x in applicants],
                "needs_llm_fallback": bool(fallback_reasons),
                "fallback_reasons": fallback_reasons,
                "ser_ms": round(ser_ms, 1),
                "identity_ms": round(id_ms, 1),
                "re_ms": round(re_ms, 1),
                "total_kie_ms": round(total_ms, 1),
                "gold_vals": {k: sorted(v) for k, v in g["gold_values_by_label"].items()},
                "pred_vals": {k: sorted(v) for k, v in pred_values_by_label.items()},
            }
        )

    # Aggregate end-to-end metrics
    def agg(subset: list[dict], name: str) -> dict:
        n = len(subset)
        app_exact = sum(c["applicant_count_exact"] for c in subset)
        fb = sum(c["needs_llm_fallback"] for c in subset)
        field_stats = {}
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
            field_stats[lbl] = {"f1": round(f1_, 4), "p": round(p_, 4), "r": round(r_, 4), "tp": tp, "fp": fp, "fn": fn}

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
        "cpu_direct_no_fallback": agg([c for c in case_reports if not c["needs_llm_fallback"]], "cpu_direct_no_fallback"),
        "cases": [
            {k: v for k, v in c.items() if k not in ("gold_vals", "pred_vals")}
            for c in case_reports
        ],
    }
    a.output_file.parent.mkdir(parents=True, exist_ok=True)
    a.output_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
