"""Append explicitly authored assistant corrections without overwriting review history."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sqlalchemy import select

from app.db.models import KieGroundedRecord, KieGroundedReviewHead
from tools.prepare_grounded_kie_training import apply_correction, payload_hash


def publish(database, service, sources: list[dict], manifest: dict, batch_id: str, *, execute=False):
    by_id = {r["record_id"]: r for r in sources}
    corrected = []
    for decision in manifest["corrections"]:
        corrected.append(apply_correction(by_id[decision["record_id"]], decision)[0])
    if len({r["source"]["case_id"] for r in corrected}) != len(corrected):
        raise ValueError("Corrections must refer to separate cases.")
    receipt = []
    with database.session() as session:
        cases = [r["source"]["case_id"] for r in corrected]
        rows = list(session.scalars(select(KieGroundedRecord)
                    .where(KieGroundedRecord.case_id.in_(cases))
                    .with_hint(KieGroundedRecord, "WITH (UPDLOCK,HOLDLOCK)", "mssql")))
        live = {r.id: r for r in rows}
        heads = list(session.scalars(select(KieGroundedReviewHead)
                     .where(KieGroundedReviewHead.base_record_id.in_(list(live)))
                     .with_hint(KieGroundedReviewHead, "WITH (UPDLOCK,HOLDLOCK)", "mssql")))
        if heads:
            raise ValueError("Human review exists for a corrected case; reconcile it first.")
        # Validate every case before inserting any rows. A single conflict rolls
        # back the entire operation; a rerun with the same payload is idempotent.
        for record in corrected:
            parent_id = record["annotation"]["parent_record_id"]
            parent = live.get(parent_id)
            if parent is None or json.loads(parent.payload_json) != by_id[parent_id]:
                raise ValueError("Live source proposal changed or is missing.")
            existing = live.get(record["record_id"])
            if existing:
                if json.loads(existing.payload_json) != record or existing.batch_id != batch_id:
                    raise ValueError("Existing correction differs from the prepared proposal.")
            elif max((r for r in rows if r.case_id == parent.case_id),
                     key=lambda r: (r.created_at, r.id)).id != parent_id:
                raise ValueError("A newer case proposal exists; re-audit it before publishing.")
            if existing is None:
                service._check_frozen_source(session, record)
            if execute and existing is None:
                src = record["source"]
                payload = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                import hashlib
                session.add(KieGroundedRecord(
                    id=record["record_id"], batch_id=batch_id, document_id=src["document_id"],
                    case_id=src["case_id"], reconstruction_id=src["reconstruction_id"],
                    schema_version=record["schema_version"], taxonomy_version=record["taxonomy_version"],
                    annotation_status="PROPOSED", author_kind="ASSISTANT",
                    author_id=record["annotation"]["author"]["id"], parent_record_id=parent_id,
                    text_sha256=src["text_sha256"], ocr_snapshot_sha256=src["ocr_snapshot_sha256"],
                    payload_sha256=hashlib.sha256(payload.encode()).hexdigest(), payload_json=payload))
            receipt.append({"record_id": record["record_id"], "parent_record_id": parent_id,
                            "case_id": record["source"]["case_id"], "batch_id": batch_id,
                            "payload_sha256_canonical": payload_hash(record),
                            "status": "ALREADY_PRESENT" if existing else "INSERTED" if execute else "DRY_RUN"})
        if execute:
            session.flush()
            for record in corrected:
                saved = session.get(KieGroundedRecord, record["record_id"])
                session.refresh(saved)
                if json.loads(saved.payload_json) != record:
                    raise ValueError("Correction readback mismatch; transaction rolled back.")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-records", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.receipt.exists():
        raise ValueError("Use a new receipt path; existing audit receipts must be preserved.")
    from app.core.config import get_settings
    from app.db.database import Database
    from app.services.grounded_kie_review import GroundedKieReviewService
    from app.services.storage import AnnotationStorage
    settings = get_settings()
    db = Database(settings)
    service = GroundedKieReviewService(database=db, storage=AnnotationStorage(settings.annotation_storage_path))
    try:
        receipt = publish(db, service,
            [json.loads(line) for line in args.source_records.read_text(encoding="utf-8").splitlines() if line.strip()],
            json.loads(args.decisions.read_text(encoding="utf-8")), args.batch_id, execute=args.execute)
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"mode": "EXECUTE" if args.execute else "DRY_RUN", "records": len(receipt),
                          "batch_id": args.batch_id, "statuses": sorted({r["status"] for r in receipt})}))
    finally:
        db.close()


if __name__ == "__main__":
    main()
