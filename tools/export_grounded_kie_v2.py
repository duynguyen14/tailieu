"""Export Round 2 Grounded KIE dataset (SER with safe O supervision + RE with semantic text & layout).

- Preserves the frozen 256 train / 22 val / 23 test split from kie_training_preparation_20261203_final.
- Loads the latest APPROVED revisions from DB for the 45 Val/Test cases (tagging human_individually_audited).
- Enables supervision_mask=True on clean O background tokens while keeping excluded/collision spans masked.
- Emits rich semantic text windows ([ANCHOR] / [ENTITY]) + layout geometry for RE v2 Transformer training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from app.core.config import get_settings
from app.db.database import Database
from app.services.grounded_kie_review import GroundedKieReviewService
from app.services.storage import AnnotationStorage
from tools.export_grounded_kie_experiment import read_jsonl, relation_features
from tools.export_kie_ser_dataset import EntitySpan, ExportToken, normalized_bbox, segment_ocr_token
from tools.prepare_grounded_kie_training import payload_hash, supervision


def _span_overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def project_page_v2(record: dict, page: dict, view: dict, excluded_spans: list[dict]) -> dict:
    """Project OCR spans with safe O supervision; keep collisions and excluded source spans masked."""
    allowed = {e["entity_id"]: e for e in view["entities"]}
    owners = defaultdict(set)
    for entity in record["annotation"]["entities"]:
        for span in entity["ocr_spans"]:
            if span["page_id"] == page["page_id"]:
                for offset in range(span["start"], span["end"]):
                    owners[span["ocr_review_token_id"], offset].add(entity["entity_id"])

    collision_offsets = {
        tok_id: set() for (tok_id, _), ids in owners.items() if len(ids) > 1
    }
    for (tok_id, offset), ids in owners.items():
        if len(ids) > 1:
            collision_offsets[tok_id].add(offset)
    collisions = {eid for ids in owners.values() if len(ids) > 1 for eid in ids}
    allowed = {eid: e for eid, e in allowed.items() if eid not in collisions}

    # Collect excluded OCR token spans on this page so dropped, masked, or colliding entities
    # (MULTI_LABEL, ALIGNMENT_INCOMPLETE, OVERLAPPING_ENTITY, OCR collisions) are never taught as O.
    excluded_by_token: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for ex in excluded_spans or []:
        for span in ex.get("ocr_spans", []):
            if span.get("page_id") == page["page_id"]:
                excluded_by_token[span["ocr_review_token_id"]].append(
                    (int(span["start"]), int(span["end"]))
                )
    masked_ids = {m["entity_id"] for m in view.get("masked_entities", [])} | collisions
    if masked_ids:
        for entity in record["annotation"]["entities"]:
            if entity["entity_id"] not in masked_ids:
                continue
            for span in entity.get("ocr_spans", []):
                if span.get("page_id") == page["page_id"]:
                    excluded_by_token[span["ocr_review_token_id"]].append(
                        (int(span["start"]), int(span["end"]))
                    )

    # Only supervise O background tokens on pages with COMPLETE SER coverage
    page_cov = [
        c
        for c in (record["annotation"].get("coverage") or [])
        if c.get("page_id") == page["page_id"]
    ]
    page_o_safe = bool(page_cov) and all(c.get("ser") == "COMPLETE" for c in page_cov)

    spans = defaultdict(list)
    for entity in allowed.values():
        for span in entity["ocr_spans"]:
            if span["page_id"] == page["page_id"]:
                spans[span["ocr_review_token_id"]].append(
                    EntitySpan(
                        entity["entity_id"],
                        entity["labels"][0],
                        "",
                        None,
                        span["ocr_review_token_id"],
                        span["start"],
                        span["end"],
                    )
                )

    words, boxes, labels, mask, refs = [], [], [], [], []
    previous = None
    for token in sorted(page["tokens"], key=lambda t: t["order"]):
        if not token["include_in_extraction"]:
            continue
        tok_id = token["ocr_review_token_id"]
        export_token = ExportToken(tok_id, token["order"], token["text"], tuple(token["bbox"]))
        tok_collisions = collision_offsets.get(tok_id, set())
        tok_excluded = excluded_by_token.get(tok_id, [])

        for segment in segment_ocr_token(export_token, spans[export_token.id]):
            eid = segment.entity_id
            words.append(segment.text)
            boxes.append(
                normalized_bbox(
                    segment.pixel_bbox, page["ocr_image"]["width"], page["ocr_image"]["height"]
                )
            )
            if eid is not None:
                labels.append(("I-" if eid == previous else "B-") + allowed[eid]["labels"][0])
                mask.append(True)
            else:
                labels.append("O")
                has_collision = any(
                    off in tok_collisions for off in range(segment.char_start, segment.char_end)
                )
                has_excluded = any(
                    _span_overlaps(segment.char_start, segment.char_end, es, ee)
                    for es, ee in tok_excluded
                )
                mask.append(page_o_safe and not (has_collision or has_excluded))
            refs.append(
                {
                    "token_id": tok_id,
                    "char_start": segment.char_start,
                    "char_end": segment.char_end,
                    "entity_id": eid,
                    "source_token_bbox": token["bbox"],
                }
            )
            previous = eid

    return {
        "id": record["record_id"] + ":" + page["page_id"],
        "record_id": record["record_id"],
        "case_id": record["source"]["case_id"],
        "document_id": record["source"]["document_id"],
        "page_id": page["page_id"],
        "page_number": page["page_number"],
        "image_path": "images/" + page["ocr_image"]["sha256"] + ".png",
        "image_sha256": page["ocr_image"]["sha256"],
        "image_width": page["ocr_image"]["width"],
        "image_height": page["ocr_image"]["height"],
        "words": words,
        "boxes": boxes,
        "labels": labels,
        "supervision_mask": mask,
        "source_segments": refs,
        "ocr_collision_entities_masked": sorted(collisions),
    }


def _clean_ws(s: str) -> str:
    return " ".join(s.split())


def build_re_semantic_text(record: dict, relation: dict, feats: dict) -> tuple[str, str]:
    """Build a compact semantic + layout text pair for Transformer RE."""
    ann = record["annotation"]
    text = record["input"]["text"]
    entities = {e["entity_id"]: e for e in ann["entities"]}
    subjects = {s["subject_id"]: s for s in ann["subjects"]}
    entity = entities[relation["entity_id"]]
    subject = subjects[relation["subject_id"]]
    anchors = [entities[eid] for eid in subject["anchor_entity_ids"] if eid in entities]

    ent_spans = sorted(entity["text_spans"], key=lambda s: s["start"])
    ent_start, ent_end = ent_spans[0]["start"], ent_spans[-1]["end"]
    ent_text = _clean_ws(" ".join(s["text"] for s in ent_spans))
    ent_label = "/".join(entity["labels"])

    # Pick nearest anchor to this entity
    if anchors:
        nearest_anchor = min(
            anchors,
            key=lambda a: abs(ent_start - a["text_spans"][0]["start"]),
        )
        anc_spans = sorted(nearest_anchor["text_spans"], key=lambda s: s["start"])
        anc_start, anc_end = anc_spans[0]["start"], anc_spans[-1]["end"]
        anc_text = _clean_ws(
            " / ".join(" ".join(s["text"] for s in a["text_spans"]) for a in anchors[:2])
        )
    else:
        anc_start = anc_end = -1
        anc_text = "CASE_NOTE" if subject["kind"] == "CASE" else "UNNAMED_APPLICANT"

    same_page = "yes" if feats.get("same_page", 0.0) > 0.5 else "no"
    same_row = "yes" if feats.get("same_row", 0.0) > 0.5 else "no"
    multi = "yes" if feats.get("applicants", 0.0) > math.log1p(1) else "no"
    page_delta = int(round(feats.get("page_delta", 0.0)))
    header = (
        f"field: {relation['field_key']} | subject: {subject['kind']} | "
        f"entity_label: {ent_label} | multi_applicant: {multi} | "
        f"same_page: {same_page} | same_row: {same_row} | page_delta: {page_delta} | "
        f"anchor: {anc_text} | entity: {ent_text}"
    )

    # Build marked context window(s)
    if anc_start >= 0 and abs(ent_start - anc_start) <= 320:
        w_start = max(0, min(ent_start, anc_start) - 120)
        w_end = min(len(text), max(ent_end, anc_end) + 120)
        # Insert markers from right to left so offsets stay valid
        markers = []
        if entity["entity_id"] in subject["anchor_entity_ids"]:
            markers.append((ent_start, ent_end, f"[ANCHOR_ENTITY:{ent_label}]", "[/ANCHOR_ENTITY]"))
        else:
            markers.append((anc_start, anc_end, "[ANCHOR]", "[/ANCHOR]"))
            markers.append((ent_start, ent_end, f"[ENTITY:{ent_label}]", "[/ENTITY]"))
        snippet = text[w_start:w_end]
        for ms, me, open_tag, close_tag in sorted(markers, key=lambda m: m[0], reverse=True):
            rs, re_ = max(0, ms - w_start), min(len(snippet), me - w_start)
            snippet = snippet[:rs] + f" {open_tag} " + snippet[rs:re_] + f" {close_tag} " + snippet[re_:]
        context = _clean_ws(snippet)
    else:
        e_w_start = max(0, ent_start - 140)
        e_w_end = min(len(text), ent_end + 140)
        e_snip = (
            text[e_w_start:ent_start]
            + f" [ENTITY:{ent_label}] "
            + text[ent_start:ent_end]
            + " [/ENTITY] "
            + text[ent_end:e_w_end]
        )
        if anc_start >= 0:
            a_w_start = max(0, anc_start - 100)
            a_w_end = min(len(text), anc_end + 100)
            a_snip = (
                text[a_w_start:anc_start]
                + " [ANCHOR] "
                + text[anc_start:anc_end]
                + " [/ANCHOR] "
                + text[anc_end:a_w_end]
            )
            context = _clean_ws(f"ANCHOR_CTX: {a_snip} || ENTITY_CTX: {e_snip}")
        else:
            context = _clean_ws(f"ENTITY_CTX: {e_snip}")

    return header, context


def export_v2(
    prepared: Path,
    storage: Path,
    output: Path,
    copy_images: bool = False,
    *,
    refresh_train_from_db: bool = True,
    include_new_db_cases: bool = True,
) -> dict:
    from sqlalchemy import text as sa_text

    records = read_jsonl(prepared / "records.jsonl")
    manifest = {r["record_id"]: r for r in read_jsonl(prepared / "split_manifest.jsonl")}
    if set(manifest) != {r["record_id"] for r in records}:
        raise ValueError("Frozen split and records differ.")
    removed = {
        r["record_id"]: r["excluded_source_spans"]
        for r in read_jsonl(prepared / "review_queue.jsonl")
    }

    # Fetch latest revisions from live DB for Val/Test (and Train when refresh_train_from_db=True),
    # plus newly reviewed/approved cases in DB not yet in the frozen manifest.
    settings = get_settings()
    db = Database(settings)
    svc = GroundedKieReviewService(database=db, storage=AnnotationStorage(storage))
    approved_overrides: dict[str, tuple[dict, bool, str]] = {}
    new_db_records: list[tuple[str, dict, bool, str]] = []
    known_case_ids = {r["source"]["case_id"] for r in records}
    try:
        for rid, m in manifest.items():
            should_fetch = refresh_train_from_db or m["split"] in ("validation_candidate", "test_candidate")
            if not should_fetch:
                continue
            try:
                det = svc.detail(rid)
            except Exception:
                continue
            if det["status"] == "APPROVED":
                note = det.get("review_note") or ""
                individually_audited = "Bulk-approved" not in note
                approved_overrides[rid] = (det["record"], individually_audited, note)

        if include_new_db_cases:
            with db.engine.connect() as conn:
                db_rows = conn.execute(
                    sa_text(
                        "SELECT id, case_id, created_at FROM kie_grounded_annotation_records "
                        "ORDER BY created_at DESC"
                    )
                ).fetchall()
            latest_new_by_case: dict[str, str] = {}
            for db_rid, db_cid, _ in db_rows:
                scid = str(db_cid)
                if scid in known_case_ids or scid in latest_new_by_case:
                    continue
                latest_new_by_case[scid] = str(db_rid)
            for scid, db_rid in latest_new_by_case.items():
                det = svc.detail(db_rid)
                if det["status"] != "APPROVED":
                    continue
                note = det.get("review_note") or ""
                individually_audited = "Bulk-approved" not in note
                new_db_records.append((db_rid, det["record"], individually_audited, note))
    finally:
        db.close()

    # Guard against data leakage: collect val/test fingerprints (including normalized passport numbers)
    def _leakage_keys(rec: dict) -> set[tuple[str, str]]:
        src = rec["source"]
        keys = {
            ("case", src["case_id"]),
            ("document", src["document_id"]),
            ("text", src["text_sha256"]),
        }
        for p in rec["input"]["pages"]:
            sha = p.get("ocr_image", {}).get("sha256")
            if sha:
                keys.add(("image", sha))
        for ent in rec["annotation"].get("entities", []):
            if "PASSPORT_NUMBER" in ent.get("labels", []):
                raw_pp = "".join(s.get("text", "") for s in ent.get("text_spans", []))
                norm_pp = re.sub(r"[^A-Z0-9]", "", raw_pp.upper())
                if len(norm_pp) >= 5:
                    keys.add(("passport", norm_pp))
        return keys

    holdout_keys: set[tuple[str, str]] = set()
    for base_record in records:
        rid = base_record["record_id"]
        if manifest[rid]["split"] in ("validation_candidate", "test_candidate"):
            rec_obj = approved_overrides[rid][0] if rid in approved_overrides else base_record
            holdout_keys.update(_leakage_keys(rec_obj))

    skipped_leakage_cases = 0
    for db_rid, db_rec, individually_audited, note in new_db_records:
        if _leakage_keys(db_rec) & holdout_keys:
            skipped_leakage_cases += 1
            continue
        records.append({**db_rec, "record_id": db_rid})
        manifest[db_rid] = {
            "record_id": db_rid,
            "case_id": db_rec["source"]["case_id"],
            "split": "train_candidate",
            "split_group": f"db_new:{db_rec['source']['case_id']}",
        }
        approved_overrides[db_rid] = (db_rec, individually_audited, note)

    split_names = {
        "train_candidate": "train",
        "validation_candidate": "val",
        "test_candidate": "test",
    }
    pages_by_split: dict[str, list[dict]] = defaultdict(list)
    rels_by_split: dict[str, list[dict]] = defaultdict(list)
    image_sources: dict[str, Path] = {}
    audited_counts = Counter()

    for base_record in records:
        rid = base_record["record_id"]
        split = split_names[manifest[rid]["split"]]
        if rid in approved_overrides:
            record, individually_audited, _ = approved_overrides[rid]
            quality = "HUMAN_AUDITED" if individually_audited else "APPROVED_BULK"
            audited_counts[(split, quality)] += 1
        else:
            record = base_record
            individually_audited = False
            quality = "SILVER_ASSISTANT"
            audited_counts[(split, quality)] += 1

        # Keep base record_id for stable join/traceability
        record = dict(record)
        record["record_id"] = rid
        ex_spans = removed.get(rid, [])
        view = supervision(record, ex_spans)

        for page in record["input"]["pages"]:
            row = project_page_v2(record, page, view, ex_spans)
            row["split_group"] = manifest[rid]["split_group"]
            row["annotation_quality"] = quality
            row["human_individually_audited"] = individually_audited
            if row["words"]:
                pages_by_split[split].append(row)
                source = (storage / page["ocr_image"]["path"]).resolve()
                if not source.is_relative_to(storage.resolve()):
                    raise ValueError("Image path leaves annotation storage.")
                if hashlib.sha256(source.read_bytes()).hexdigest() != row["image_sha256"]:
                    raise ValueError("Frozen image hash mismatch.")
                image_sources[row["image_path"]] = source

        for rel in view["relations"]:
            feats = relation_features(record, rel)
            header, context = build_re_semantic_text(record, rel, feats)
            rels_by_split[split].append(
                {
                    "id": rid + ":" + rel["relation_id"],
                    "record_id": rid,
                    "case_id": record["source"]["case_id"],
                    "document_id": record["source"]["document_id"],
                    "split_group": manifest[rid]["split_group"],
                    "subject_id": rel["subject_id"],
                    "entity_id": rel["entity_id"],
                    "field_key": rel["field_key"],
                    "decision": rel["decision"],
                    "target": int(rel["decision"] == "LINK"),
                    "features": feats,
                    "header_text": header,
                    "context_text": context,
                    "subject_kind": "APPLICANT"
                    if rel["field_key"].startswith("applicant.")
                    else "CASE",
                    "multi_applicant": feats["applicants"] > math.log1p(1),
                    "cross_page": not bool(feats["same_page"]),
                    "annotation_quality": quality,
                    "human_individually_audited": individually_audited,
                    "candidate_scope": "EXPLICIT_ANNOTATED_EDGES_ONLY",
                }
            )

    types = sorted(
        {
            label[2:]
            for rows in pages_by_split.values()
            for r in rows
            for label, m in zip(r["labels"], r["supervision_mask"])
            if m and label != "O"
        }
    )
    bio = ["O"] + [prefix + label for label in types for prefix in ("B-", "I-")]

    o_words = {
        s: sum(
            1
            for r in rows
            for lbl, m in zip(r["labels"], r["supervision_mask"])
            if m and lbl == "O"
        )
        for s, rows in pages_by_split.items()
    }
    ent_words = {
        s: sum(
            1
            for r in rows
            for lbl, m in zip(r["labels"], r["supervision_mask"])
            if m and lbl != "O"
        )
        for s, rows in pages_by_split.items()
    }
    masked_words = {
        s: sum(1 for r in rows for m in r["supervision_mask"] if not m)
        for s, rows in pages_by_split.items()
    }

    content_hasher = hashlib.sha256()
    serialized_files: dict[str, str] = {}
    for split in ("train", "val", "test"):
        for name, rows in [(split, pages_by_split[split]), ("re_" + split, rels_by_split[split])]:
            text_payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
            serialized_files[name + ".jsonl"] = text_payload
            content_hasher.update(name.encode("utf-8"))
            content_hasher.update(text_payload.encode("utf-8"))
    labels_payload = json.dumps({"bio_labels": bio}, indent=2)
    content_hasher.update(labels_payload.encode("utf-8"))
    content_fingerprint = content_hasher.hexdigest()

    stats = {
        "dataset_version": "kie-grounded-v3-live-db-safe-o",
        "dataset_fingerprint": content_fingerprint,
        "o_supervision_enabled": True,
        "partial_page_o_masked": True,
        "refresh_train_from_db": refresh_train_from_db,
        "include_new_db_cases": include_new_db_cases,
        "skipped_leakage_cases": skipped_leakage_cases,
        "ser_evaluation_scope": "FULL_PAGE_INCLUDING_O",
        "re_evaluation_scope": "ORACLE_ENTITIES_AND_ANCHORS_EXPLICIT_EDGES_ONLY",
        "pages": {s: len(rows) for s, rows in pages_by_split.items()},
        "cases": dict(Counter(split_names[r["split"]] for r in manifest.values())),
        "quality_breakdown": {f"{s}:{q}": c for (s, q), c in sorted(audited_counts.items())},
        "relations": {s: len(rows) for s, rows in rels_by_split.items()},
        "supervised_o_words": o_words,
        "supervised_entity_words": ent_words,
        "masked_ignored_words": masked_words,
        "total_words": {s: sum(len(r["words"]) for r in rows) for s, rows in pages_by_split.items()},
        "images": len(image_sources),
    }

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    if copy_images:
        (output / "images").mkdir()
        for rel, source in image_sources.items():
            shutil.copyfile(source, output / rel)
    for fname, text_payload in serialized_files.items():
        (output / fname).write_text(text_payload, encoding="utf-8")
    (output / "labels.json").write_text(labels_payload, encoding="utf-8")
    (output / "dataset_statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (output / "split_manifest.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in manifest.values()), encoding="utf-8"
    )
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared-dir", type=Path, required=True)
    p.add_argument("--storage-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--copy-images", action="store_true")
    a = p.parse_args()
    print(json.dumps(export_v2(a.prepared_dir, a.storage_dir, a.output_dir, a.copy_images), indent=2))


if __name__ == "__main__":
    main()
