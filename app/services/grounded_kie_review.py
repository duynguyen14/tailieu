from __future__ import annotations

import copy
import hashlib
import json
import mimetypes
from pathlib import Path
from uuid import uuid4

from sqlalchemy import func, select, true, update
from sqlalchemy.exc import IntegrityError

from app.db.database import Database
from app.db.models import (
    AnnotationDocument,
    CaseTextReconstruction,
    KieGroundedRecord,
    KieGroundedReviewHead,
    KieGroundedReviewRevision,
    OcrReview,
    OcrReviewToken,
    OcrRun,
)
from app.schemas.grounded_kie_review import GroundedReviewRequest
from app.services.grounded_kie_validation import (
    GroundedValidationError,
    catalog,
    contract,
    validate_record,
)
from app.services.storage import AnnotationStorage, StoragePathError


class GroundedNotFoundError(LookupError):
    pass


class GroundedConflictError(RuntimeError):
    pass


class GroundedKieReviewService:
    def __init__(
        self, *, database: Database, storage: AnnotationStorage, catalog_path: Path | None = None
    ) -> None:
        self.database, self.storage = database, storage
        self.catalog_path = catalog_path

    @staticmethod
    def _base(session, record_id):
        base = session.get(KieGroundedRecord, record_id)
        if base is None:
            raise GroundedNotFoundError("Grounded proposal was not found.")
        return base

    @staticmethod
    def _current(session, base):
        head = session.get(KieGroundedReviewHead, base.id)
        revision = session.get(KieGroundedReviewRevision, head.latest_revision_id) if head else None
        if head and (revision is None or revision.base_record_id != base.id):
            raise GroundedConflictError(
                "Review head is inconsistent; reload or contact the administrator."
            )
        record = json.loads(revision.payload_json if revision else base.payload_json)
        return head, revision, record

    def batches(self):
        with self.database.session() as session:
            rows = session.execute(
                select(
                    KieGroundedRecord.batch_id,
                    func.count().label("records"),
                    func.max(KieGroundedRecord.created_at).label("created_at"),
                )
                .group_by(KieGroundedRecord.batch_id)
                .order_by(func.max(KieGroundedRecord.created_at).desc())
            ).all()
            return {"items": [{"batch_id": b, "records": n, "created_at": dt} for b, n, dt in rows]}

    def review_queues(self):
        with self.database.session() as session:
            rows = session.execute(
                select(
                    KieGroundedRecord.review_queue,
                    func.count().label("records"),
                    func.max(KieGroundedRecord.created_at).label("created_at"),
                )
                .where(KieGroundedRecord.review_queue.is_not(None))
                .group_by(KieGroundedRecord.review_queue)
                .order_by(KieGroundedRecord.review_queue)
            ).all()
            approved_rows = session.execute(
                select(
                    KieGroundedRecord.review_queue,
                    func.count().label("approved"),
                )
                .join(
                    KieGroundedReviewHead,
                    KieGroundedReviewHead.base_record_id == KieGroundedRecord.id,
                )
                .join(
                    KieGroundedReviewRevision,
                    KieGroundedReviewRevision.id == KieGroundedReviewHead.latest_revision_id,
                )
                .where(
                    KieGroundedRecord.review_queue.is_not(None),
                    KieGroundedReviewRevision.status == "APPROVED",
                )
                .group_by(KieGroundedRecord.review_queue)
            ).all()
            approved_map = {q: n for q, n in approved_rows}
            return {
                "items": [
                    {
                        "review_queue": q,
                        "records": n,
                        "approved": approved_map.get(q, 0),
                        "created_at": dt,
                    }
                    for q, n, dt in rows
                ]
            }

    def _serialize_summary(self, session, base, filename):
        head, revision, record = self._current(session, base)
        return {
            "base_record_id": base.id,
            "batch_id": base.batch_id,
            "case_id": base.case_id,
            "filename": filename,
            "review_queue": base.review_queue,
            "version": head.version if head else 0,
            "status": revision.status if revision else base.annotation_status,
            "pages": len(record["input"]["pages"]),
            "applicants": sum(
                s["kind"] == "APPLICANT" for s in record["annotation"]["subjects"]
            ),
            "training_eligible": bool(revision and revision.training_eligible),
        }

    def records(self, batch_id: str, offset: int = 0, limit: int = 50):
        with self.database.session() as session:
            query = (
                select(KieGroundedRecord, AnnotationDocument.original_filename)
                .join(
                    AnnotationDocument,
                    AnnotationDocument.id == KieGroundedRecord.document_id,
                )
                .where(KieGroundedRecord.batch_id == batch_id)
            )
            total = session.scalar(
                select(func.count())
                .select_from(KieGroundedRecord)
                .where(KieGroundedRecord.batch_id == batch_id)
            )
            rows = session.execute(
                query.order_by(AnnotationDocument.original_filename, KieGroundedRecord.id)
                .offset(offset)
                .limit(limit)
            ).all()
            items = [self._serialize_summary(session, base, filename) for base, filename in rows]
            return {"items": items, "total": total, "offset": offset, "limit": limit}

    def records_by_queue(self, review_queue: str, offset: int = 0, limit: int = 50):
        raw = review_queue.strip()
        if not raw:
            raise GroundedValidationError("review_queue filter must not be blank.")
        with self.database.session() as session:
            if raw == "ALL":
                condition = KieGroundedRecord.review_queue.is_not(None)
            else:
                queues = [q.strip() for q in raw.split(",") if q.strip()]
                if not queues:
                    raise GroundedValidationError("review_queue filter must not be blank.")
                condition = KieGroundedRecord.review_queue.in_(queues)
            query = (
                select(KieGroundedRecord, AnnotationDocument.original_filename)
                .join(
                    AnnotationDocument,
                    AnnotationDocument.id == KieGroundedRecord.document_id,
                )
                .where(condition)
            )
            total = session.scalar(
                select(func.count()).select_from(KieGroundedRecord).where(condition)
            )
            rows = session.execute(
                query.order_by(
                    KieGroundedRecord.review_queue,
                    AnnotationDocument.original_filename,
                    KieGroundedRecord.id,
                )
                .offset(offset)
                .limit(limit)
            ).all()
            items = [self._serialize_summary(session, base, filename) for base, filename in rows]
            return {"items": items, "total": total, "offset": offset, "limit": limit}

    def detail(self, record_id: str):
        with self.database.session() as session:
            base = self._base(session, record_id)
            head, revision, record = self._current(session, base)
            history = list(
                session.scalars(
                    select(KieGroundedReviewRevision)
                    .where(
                        KieGroundedReviewRevision.base_record_id == base.id,
                    )
                    .order_by(KieGroundedReviewRevision.version.desc())
                )
            )
            document = session.get(AnnotationDocument, base.document_id)
            return {
                "base_record_id": base.id,
                "batch_id": base.batch_id,
                "review_queue": base.review_queue,
                "filename": document.original_filename if document else base.document_id,
                "version": head.version if head else 0,
                "revision_id": revision.id if revision else None,
                "status": revision.status if revision else base.annotation_status,
                "reviewer": revision.reviewer if revision else "",
                "review_note": revision.review_note if revision else "",
                "issues": validate_record(record, catalog_path=self.catalog_path),
                "record": record,
                "training_eligible": bool(revision and revision.training_eligible),
                "history": [
                    {
                        "id": r.id,
                        "version": r.version,
                        "status": r.status,
                        "reviewer": r.reviewer,
                        "review_note": r.review_note,
                        "created_at": r.created_at,
                        "training_eligible": r.training_eligible,
                    }
                    for r in history
                ],
            }

    def revision(self, record_id: str, revision_id: str):
        with self.database.session() as session:
            self._base(session, record_id)
            revision = session.get(KieGroundedReviewRevision, revision_id)
            if revision is None or revision.base_record_id != record_id:
                raise GroundedNotFoundError("Revision was not found for this proposal.")
            return {
                "record": json.loads(revision.payload_json),
                "version": revision.version,
                "reviewer": revision.reviewer,
                "review_note": revision.review_note,
            }

    def proposal(self, record_id: str):
        with self.database.session() as session:
            base = self._base(session, record_id)
            return {"record": json.loads(base.payload_json), "version": 0}

    def image(self, record_id: str, page_id: str):
        with self.database.session() as session:
            base = self._base(session, record_id)
            record = json.loads(base.payload_json)
        page = next((p for p in record["input"]["pages"] if p["page_id"] == page_id), None)
        if page is None:
            raise GroundedNotFoundError("Page does not belong to this frozen proposal.")
        return self._image(page)

    def _image(self, page):
        info = page["ocr_image"]
        if not info["path"] or not info["sha256"] or info["asset_status"] != "VERIFIED":
            raise GroundedNotFoundError(
                "The frozen OCR image has not been verified. Source preparation is required."
            )
        try:
            data = self.storage.read_bytes(info["path"])
        except (FileNotFoundError, StoragePathError) as exc:
            raise GroundedNotFoundError(
                "Frozen OCR image is missing. Check ANNOTATION_STORAGE_DIR on this server."
            ) from exc
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise GroundedConflictError(
                "OCR image hash changed; do not review against a replacement image."
            )
        return (
            data,
            mimetypes.guess_type(info["path"])[0] or "application/octet-stream",
            info["sha256"],
        )

    def _check_frozen_source(self, session, record):
        src, inp = record["source"], record["input"]
        reconstruction = session.get(CaseTextReconstruction, src["reconstruction_id"])
        if (
            reconstruction is None
            or reconstruction.case_id != src["case_id"]
            or reconstruction.reconstructed_text != inp["text"]
            or reconstruction.source_fingerprint != src["source_fingerprint"]
        ):
            raise GroundedConflictError(
                "Frozen reconstruction changed or is missing. Approval was not saved."
            )
        try:
            structure = json.loads(reconstruction.structure_json)
            source_pages = structure["pages"]
        except (ValueError, TypeError, KeyError) as exc:
            raise GroundedConflictError("Frozen source metadata is missing or invalid.") from exc
        by_page = {p["page_id"]: p for p in source_pages}
        for page in inp["pages"]:
            sp = by_page.get(page["page_id"], {})
            if (
                sp.get("ocr_review_id") != page["ocr_review_id"]
                or sp.get("ocr_run_id") != page["ocr_run_id"]
            ):
                raise GroundedConflictError("Reconstruction OCR snapshot changed.")
            review = session.get(OcrReview, page["ocr_review_id"])
            run = session.get(OcrRun, page["ocr_run_id"])
            if (
                review is None
                or run is None
                or review.ocr_run_id != run.id
                or run.page_id != page["page_id"]
            ):
                raise GroundedConflictError("Frozen OCR run/review no longer matches the page.")
            tokens = list(
                session.scalars(
                    select(OcrReviewToken)
                    .where(OcrReviewToken.review_id == review.id)
                    .order_by(OcrReviewToken.token_order)
                )
            )
            if len(tokens) != len(page["tokens"]):
                raise GroundedConflictError("Frozen OCR token count changed.")
            for frozen, live in zip(page["tokens"], tokens, strict=True):
                if (
                    frozen["ocr_review_token_id"],
                    frozen["ocr_token_row_id"],
                    frozen["order"],
                    frozen["text"],
                    frozen["bbox"],
                    frozen["include_in_extraction"],
                ) != (
                    live.id,
                    live.source_token_id,
                    live.token_order,
                    live.reviewed_text,
                    [live.x1, live.y1, live.x2, live.y2],
                    live.include_in_extraction,
                ):
                    raise GroundedConflictError("Frozen OCR token contents changed.")
            self._image(page)

    def save(self, record_id: str, request: GroundedReviewRequest):
        try:
            with self.database.session() as session:
                base = self._base(session, record_id)
                head, previous, record = self._current(session, base)
                version = head.version if head else 0
                if request.expected_version != version:
                    raise GroundedConflictError(
                        "Another reviewer saved a newer version. "
                        "Reload before saving; your edits were not written."
                    )
                revision_id = str(uuid4())
                record = copy.deepcopy(record)
                record["record_id"] = revision_id
                record["annotation"] = copy.deepcopy(request.annotation)
                ann = record["annotation"]
                ann.update(
                    status=request.action,
                    author={"kind": "HUMAN", "id": request.reviewed_by},
                    reviewed_by=request.reviewed_by if request.action == "APPROVED" else None,
                    parent_record_id=previous.id if previous else base.id,
                )
                issues = validate_record(record, catalog_path=self.catalog_path)
                for rel in ann.get("relations", []):
                    rel["review_status"] = (
                        "PROPOSED" if rel.get("decision") == "UNRESOLVED" else "VERIFIED"
                    )
                # Original warnings are source evidence, not a checkbox to hide training blockers.
                original = json.loads(base.payload_json)["annotation"]["warnings"]
                submitted = {(w.get("code"), w.get("message")) for w in ann.get("warnings", [])}
                if any((w["code"], w["message"]) not in submitted for w in original):
                    raise GroundedValidationError(
                        "Keep original source warnings. "
                        "Document your resolution in the review note "
                        "or add a new warning; do not erase the source history."
                    )
                if request.action == "REJECTED" and not (request.review_note or "").strip():
                    raise GroundedValidationError("Explain why this proposal is rejected.")
                if request.action == "APPROVED":
                    self._check_frozen_source(session, record)
                    if (not ann["entities"] or not ann["relations"]) and not request.confirm_empty:
                        raise GroundedValidationError(
                            "Explicitly confirm an empty entity/relation set; "
                            "it is not approved by a normal save."
                        )
                    if not request.acknowledge_all_issues:
                        missing = set(issues) - set(request.acknowledged_issues)
                        if missing:
                            raise GroundedValidationError(
                                "Acknowledge unresolved/source issues before approval: "
                                + ", ".join(sorted(missing))
                            )
                eligible = request.action == "APPROVED" and not issues
                record["validation"] = {
                    "text_ready": eligible,
                    "layout_ready": eligible,
                    "re_ready": eligible,
                    "issues": issues,
                }
                revision = KieGroundedReviewRevision(
                    id=revision_id,
                    base_record_id=base.id,
                    parent_revision_id=previous.id if previous else None,
                    version=version + 1,
                    status=request.action,
                    reviewer=request.reviewed_by,
                    review_note=request.review_note,
                    payload_json=json.dumps(record, ensure_ascii=False),
                    acknowledged_issues_json=json.dumps(
                        request.acknowledged_issues, ensure_ascii=False
                    ),
                    training_eligible=eligible,
                )
                session.add(revision)
                session.flush()
                if head:
                    changed = session.execute(
                        update(KieGroundedReviewHead)
                        .where(
                            KieGroundedReviewHead.base_record_id == base.id,
                            KieGroundedReviewHead.version == request.expected_version,
                        )
                        .values(version=version + 1, latest_revision_id=revision_id)
                        .execution_options(synchronize_session=False)
                    )
                    if changed.rowcount != 1:
                        raise GroundedConflictError(
                            "Concurrent review detected. Reload; no revision was committed."
                        )
                else:
                    session.add(
                        KieGroundedReviewHead(
                            base_record_id=base.id, latest_revision_id=revision_id, version=1
                        )
                    )
                    session.flush()
        except IntegrityError as exc:
            raise GroundedConflictError(
                "Concurrent review detected. Reload; no revision was committed."
            ) from exc
        return self.detail(record_id)

    def approved_export(self, batch_id: str):
        """Read-only canonical JSONL; never regenerates labels or exports unresolved gold."""
        with self.database.session() as session:
            rows = session.scalars(
                select(KieGroundedReviewRevision)
                .join(
                    KieGroundedReviewHead,
                    KieGroundedReviewHead.latest_revision_id == KieGroundedReviewRevision.id,
                )
                .join(
                    KieGroundedRecord, KieGroundedRecord.id == KieGroundedReviewHead.base_record_id
                )
                .where(
                    KieGroundedRecord.batch_id == batch_id,
                    KieGroundedReviewRevision.status == "APPROVED",
                    KieGroundedReviewRevision.training_eligible == true(),
                )
                .order_by(KieGroundedRecord.id)
            ).all()
            records = [json.loads(row.payload_json) for row in rows]
            for record in records:
                if validate_record(record, catalog_path=self.catalog_path):
                    raise GroundedConflictError(
                        "An approved record no longer passes the current validation policy."
                    )
                self._check_frozen_source(session, record)
            return "".join(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                for record in records
            )

    def catalogs(self):
        return {
            "version": catalog(self.catalog_path)["version"],
            "field_labels": contract()["x-field-label-support"],
            "catalogs": {
                key: [i["canonical"] for i in value["items"]]
                for key, value in catalog(self.catalog_path)["catalogs"].items()
            },
        }
