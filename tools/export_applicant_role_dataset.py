"""Export Applicant Role Classification dataset (APPLICANT=1 vs NON_APPLICANT=0)
from the frozen 301-case split (256 train / 22 val / 23 test).

Uses the latest APPROVED revisions from DB for the 45 Val/Test cases.
Covers all FULL_NAME and PASSPORT_NUMBER entities with their exact ±200-char text window
and normalized page position (page_ratio, y_pos).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from app.core.config import get_settings
from app.db.database import Database
from app.services.grounded_kie_review import GroundedKieReviewService
from app.services.storage import AnnotationStorage
from tools.export_grounded_kie_experiment import read_jsonl


def _clean_ws(s: str) -> str:
    return " ".join(s.split())


def build_role_input(record: dict, entity: dict, ent_label: str) -> tuple[str, str]:
    text = record["input"]["text"]
    pages = {p["page_id"]: p for p in record["input"]["pages"]}
    n_pages = max(1, len(record["input"]["pages"]))

    spans = sorted(entity["text_spans"], key=lambda s: s["start"])
    start, end = spans[0]["start"], spans[-1]["end"]
    lit = _clean_ws(" ".join(s["text"] for s in spans))

    # Relative page index & vertical position (crucial for distinguishing bottom-of-page signatories)
    page_ord = 1
    y_pos = 0.5
    if entity.get("ocr_spans"):
        sp0 = entity["ocr_spans"][0]
        pg = pages.get(sp0["page_id"])
        if pg:
            page_ord = int(pg.get("case_page_order", 0)) + 1
            tok = next(
                (t for t in pg["tokens"] if t["ocr_review_token_id"] == sp0["ocr_review_token_id"]),
                None,
            )
            if tok and pg["ocr_image"]["height"]:
                y_pos = ((tok["bbox"][1] + tok["bbox"][3]) / 2.0) / float(pg["ocr_image"]["height"])

    header = (
        f"entity_type: {ent_label} | page: {page_ord}/{n_pages} | "
        f"y_pos: {y_pos:.2f} | text: {lit}"
    )
    w_start = max(0, start - 200)
    w_end = min(len(text), end + 200)
    ctx = (
        text[w_start:start]
        + f" [ENTITY:{ent_label}] "
        + text[start:end]
        + " [/ENTITY] "
        + text[end:w_end]
    )
    return header, _clean_ws(ctx)


def export_role_dataset(prepared: Path, storage: Path, output: Path) -> dict:
    records = read_jsonl(prepared / "records.jsonl")
    manifest = {r["record_id"]: r for r in read_jsonl(prepared / "split_manifest.jsonl")}

    settings = get_settings()
    db = Database(settings)
    svc = GroundedKieReviewService(database=db, storage=AnnotationStorage(storage))
    approved_overrides: dict[str, tuple[dict, bool]] = {}
    try:
        for rid, m in manifest.items():
            if m["split"] in ("validation_candidate", "test_candidate"):
                det = svc.detail(rid)
                if det["status"] == "APPROVED":
                    note = det.get("review_note") or ""
                    approved_overrides[rid] = (det["record"], "Bulk-approved" not in note)
    finally:
        db.close()

    split_map = {
        "train_candidate": "train",
        "validation_candidate": "val",
        "test_candidate": "test",
    }
    rows_by_split: dict[str, list[dict]] = defaultdict(list)
    stats_counter = Counter()

    for base_rec in records:
        rid = base_rec["record_id"]
        split = split_map[manifest[rid]["split"]]
        if rid in approved_overrides:
            rec, audited = approved_overrides[rid]
        else:
            rec, audited = base_rec, False

        ann = rec["annotation"]
        linked_name = {
            rel["entity_id"]
            for rel in ann["relations"]
            if rel["field_key"] == "applicant.full_name" and rel["decision"] == "LINK"
        }
        linked_pp = {
            rel["entity_id"]
            for rel in ann["relations"]
            if rel["field_key"] == "applicant.passport_number" and rel["decision"] == "LINK"
        }

        for ent in ann["entities"]:
            if not ent.get("text_spans"):
                continue
            if "FULL_NAME" in ent["labels"]:
                lbl = "FULL_NAME"
                target = 1 if ent["entity_id"] in linked_name else 0
            elif "PASSPORT_NUMBER" in ent["labels"]:
                lbl = "PASSPORT_NUMBER"
                target = 1 if ent["entity_id"] in linked_pp else 0
            else:
                continue

            header, ctx = build_role_input(rec, ent, lbl)
            rows_by_split[split].append(
                {
                    "id": f"{rid}:{ent['entity_id']}",
                    "record_id": rid,
                    "split_group": manifest[rid]["split_group"],
                    "entity_id": ent["entity_id"],
                    "entity_type": lbl,
                    "target": target,
                    "header_text": header,
                    "context_text": ctx,
                    "human_individually_audited": audited,
                }
            )
            stats_counter[(split, lbl, target)] += 1

    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (output / f"role_{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_by_split[split]),
            encoding="utf-8",
        )
    summary = {
        "counts": {s: len(rows_by_split[s]) for s in ("train", "val", "test")},
        "breakdown": {
            f"{s}:{lbl}:{'APPLICANT' if t else 'NON_APPLICANT'}": c
            for (s, lbl, t), c in sorted(stats_counter.items())
        },
    }
    (output / "dataset_statistics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared-dir", type=Path, required=True)
    p.add_argument("--storage-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(export_role_dataset(a.prepared_dir, a.storage_dir, a.output_dir), indent=2))


if __name__ == "__main__":
    main()
