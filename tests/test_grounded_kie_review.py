from __future__ import annotations

import base64
import copy
import hashlib
import json
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.core.config import Settings
from app.db.models import (
    AnnotationDocument,
    CaseTextReconstruction,
    DocumentCase,
    KieGroundedRecord,
    KieGroundedReviewRevision,
    OcrReview,
    OcrReviewToken,
    OcrRun,
)
from app.main import create_app
from app.services.storage import AnnotationStorage

PREFIX = "/api/v1/grounded-kie-review"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jXioAAAAASUVORK5CYII="
)


def fixture_record():
    """Tiny unit-test fixture, not synthetic benchmark/training data."""
    text = "A😀LI\nBOB\nF\nP123\n"
    image = {
        "path": "page.png",
        "sha256": hashlib.sha256(PNG).hexdigest(),
        "width": 1,
        "height": 1,
        "asset_status": "VERIFIED",
    }
    pages = []
    for num, bounds, tokens in [
        (1, (0, 11), [("name", "A😀LI"), ("other", "BOB"), ("gender", "F")]),
        (2, (11, 16), [("passport", "P123")]),
    ]:
        pages.append(
            {
                "page_id": f"page-{num}",
                "page_number": num,
                "case_page_order": num,
                "text_sequence": num - 1,
                "page_type": "DIPLOMATIC_NOTE",
                "page_role": "NOTE",
                "ocr_run_id": f"run-{num}",
                "ocr_review_id": f"review-{num}",
                "text_ranges": [{"start": bounds[0], "end": bounds[1]}],
                "original_image": image.copy(),
                "ocr_image": image.copy(),
                "bbox_space": "OCR_IMAGE_PIXELS",
                "preprocess_version": "test",
                "preprocess_metadata": {},
                "tokens": [
                    {
                        "ocr_review_token_id": key,
                        "ocr_token_row_id": None,
                        "order": i,
                        "text": value,
                        "bbox": [0, 0, 1, 1],
                        "include_in_extraction": True,
                    }
                    for i, (key, value) in enumerate(tokens, 1)
                ],
            }
        )
    entities = []
    for key, label, literal, start, page in [
        ("name", "FULL_NAME", "A😀LI", 0, 1),
        ("other", "FULL_NAME", "BOB", 5, 1),
        ("gender", "GENDER", "F", 9, 1),
        ("passport", "PASSPORT_NUMBER", "P123", 11, 2),
    ]:
        entities.append(
            {
                "entity_id": key,
                "labels": [label],
                "text_spans": [{"start": start, "end": start + len(literal), "text": literal}],
                "ocr_spans": [
                    {
                        "page_id": f"page-{page}",
                        "ocr_review_token_id": key,
                        "start": 0,
                        "end": len(literal),
                        "text": literal,
                    }
                ],
                "alignment_status": "EXACT",
                "alignment_note": None,
                "normalizations": [
                    {
                        "kind": "CATALOG",
                        "value": "F",
                        "catalog_key": "gender",
                        "catalog_version": "business-catalog-v3",
                        "status": "VERIFIED",
                    }
                ]
                if key == "gender"
                else [],
            }
        )
    relations = []
    for entity, subject, field in [
        ("name", "alice", "full_name"),
        ("other", "bob", "full_name"),
        ("passport", "alice", "passport_number"),
        ("gender", "alice", "gender"),
        ("gender", "bob", "gender"),
    ]:
        relations.append(
            {
                "relation_id": f"rel-{len(relations)}",
                "subject_id": subject,
                "entity_id": entity,
                "field_key": "applicant." + field,
                "decision": "LINK",
                "review_status": "VERIFIED",
                "evidence_spans": next(
                    e["text_spans"] for e in entities if e["entity_id"] == entity
                ),
            }
        )
    fields = ["applicant.full_name", "applicant.gender", "applicant.passport_number"]
    return {
        "schema_version": "kie-grounded-v1",
        "taxonomy_version": "unit-test-only",
        "record_id": "proposal",
        "source": {
            "document_id": "doc",
            "case_id": "case",
            "reconstruction_id": "reconstruction",
            "reconstruction_status": "GENERATED",
            "algorithm_version": "test",
            "source_fingerprint": "b" * 64,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "ocr_snapshot_sha256": "c" * 64,
            "teacher_job_id": None,
            "teacher_review_id": None,
        },
        "task": {"entity_labels": ["FULL_NAME", "GENDER", "PASSPORT_NUMBER"], "field_keys": fields},
        "input": {
            "text": text,
            "offset_unit": "unicode_codepoint",
            "span_interval": "[start,end)",
            "normalization": "NONE",
            "synthetic_spans": [],
            "pages": pages,
        },
        "annotation": {
            "status": "PROPOSED",
            "author": {"kind": "ASSISTANT", "id": "fixture"},
            "reviewed_by": None,
            "parent_record_id": None,
            "coverage": [
                {"page_id": p["page_id"], "field_keys": fields, "ser": "COMPLETE", "re": "COMPLETE"}
                for p in pages
            ],
            "subjects": [
                {
                    "subject_id": "case",
                    "kind": "CASE",
                    "anchor_entity_ids": [],
                    "identity_status": "CONFIRMED",
                },
                {
                    "subject_id": "alice",
                    "kind": "APPLICANT",
                    "anchor_entity_ids": ["name", "passport"],
                    "identity_status": "CONFIRMED",
                },
                {
                    "subject_id": "bob",
                    "kind": "APPLICANT",
                    "anchor_entity_ids": ["other"],
                    "identity_status": "CONFIRMED",
                },
            ],
            "entities": entities,
            "relations": relations,
            "document_labels": [],
            "warnings": [],
        },
        "validation": {"text_ready": False, "layout_ready": False, "re_ready": False, "issues": []},
    }


@contextmanager
def client_fixture(tmp_path):
    settings = Settings(
        _env_file=None,
        model_backend="mock",
        device="cpu",
        production_extraction_enabled=False,
        database_url="sqlite:///:memory:",
        auto_create_db=True,
        annotation_storage_dir="tmp",
    )
    with TestClient(create_app(settings)) as client:
        client.app.state.annotation_storage = AnnotationStorage(tmp_path)
        client.app.state.grounded_kie_review_service.storage = client.app.state.annotation_storage
        record = fixture_record()
        client.app.state.annotation_storage.write_bytes("page.png", PNG)
        with client.app.state.database.session() as session:
            session.add(
                AnnotationDocument(
                    id="doc",
                    original_filename="unit-fixture.pdf",
                    pdf_relative_path="x.pdf",
                    sha256="a" * 64,
                    page_count=2,
                    review_status="REVIEWED",
                )
            )
            session.add(
                DocumentCase(
                    id="case",
                    document_id="doc",
                    case_index=1,
                    status="REVIEWED",
                    start_page_number=1,
                    end_page_number=2,
                )
            )
            session.add(
                CaseTextReconstruction(
                    id="reconstruction",
                    case_id="case",
                    algorithm_version="test",
                    source_fingerprint="b" * 64,
                    reconstructed_text=record["input"]["text"],
                    structure_json=json.dumps({"pages": record["input"]["pages"]}),
                    page_count=2,
                    token_count=4,
                )
            )
            for p in record["input"]["pages"]:
                session.add(
                    OcrRun(
                        id=p["ocr_run_id"],
                        page_id=p["page_id"],
                        status="COMPLETED",
                        model_name="fixture",
                        model_version="test",
                        device="cpu",
                    )
                )
                session.add(
                    OcrReview(
                        id=p["ocr_review_id"],
                        ocr_run_id=p["ocr_run_id"],
                        reviewed_by="fixture",
                        status="REVIEWED",
                    )
                )
                for t in p["tokens"]:
                    session.add(
                        OcrReviewToken(
                            id=t["ocr_review_token_id"],
                            review_id=p["ocr_review_id"],
                            token_order=t["order"],
                            reviewed_text=t["text"],
                            x1=0,
                            y1=0,
                            x2=1,
                            y2=1,
                            include_in_extraction=True,
                        )
                    )
            session.add(
                KieGroundedRecord(
                    id="proposal",
                    batch_id="batch",
                    document_id="doc",
                    case_id="case",
                    reconstruction_id="reconstruction",
                    schema_version=record["schema_version"],
                    taxonomy_version=record["taxonomy_version"],
                    annotation_status="PROPOSED",
                    author_kind="ASSISTANT",
                    author_id="fixture",
                    text_sha256=record["source"]["text_sha256"],
                    ocr_snapshot_sha256="c" * 64,
                    payload_sha256="d" * 64,
                    payload_json=json.dumps(record, ensure_ascii=False),
                )
            )
        yield client, record


def post(client, record, version=0, action="DRAFT", **extra):
    return client.post(
        PREFIX + "/records/proposal/reviews",
        json={
            "reviewed_by": "Reviewer",
            "expected_version": version,
            "action": action,
            "annotation": copy.deepcopy(record["annotation"]),
            **extra,
        },
    )


def test_draft_approval_shared_cross_page_and_immutable_source(tmp_path):
    with client_fixture(tmp_path) as (client, original):
        assert client.get(PREFIX + "/batches").json()["items"][0]["records"] == 1
        assert client.get(PREFIX + "/batches/batch/records").json()["items"][0]["applicants"] == 2
        assert client.get(PREFIX + "/records/proposal").json()["version"] == 0
        draft = post(client, original).json()
        assert draft["status"] == "DRAFT" and draft["version"] == 1
        assert draft["training_eligible"] is False
        assert draft["record"]["input"] == original["input"]
        assert len(draft["record"]["annotation"]["entities"]) == 4
        assert client.get(PREFIX + "/batches/batch/approved.jsonl").text == ""
        approved_response = post(client, draft["record"], version=1, action="APPROVED")
        assert approved_response.status_code == 200, approved_response.text
        approved = approved_response.json()
        assert approved["status"] == "APPROVED" and approved["version"] == 2
        assert approved["training_eligible"] is True
        assert approved["record"]["annotation"]["parent_record_id"] == draft["revision_id"]
        assert len(approved["history"]) == 2
        assert approved["record"]["annotation"]["author"]["kind"] == "HUMAN"
        assert client.get(PREFIX + "/records/proposal/proposal").json()["record"] == original
        exported = json.loads(client.get(PREFIX + "/batches/batch/approved.jsonl").text)
        assert exported["record_id"] == approved["revision_id"]
        old = client.get(PREFIX + f"/records/proposal/revisions/{draft['revision_id']}").json()
        assert old["record"]["annotation"]["status"] == "DRAFT"
        with client.app.state.database.session() as s:
            assert json.loads(s.get(KieGroundedRecord, "proposal").payload_json) == original


def test_stale_version_rolls_back_and_preserves_edits(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        assert post(client, record).status_code == 200
        assert post(client, record, reviewed_by="Second reviewer").status_code == 409
        with client.app.state.database.session() as s:
            assert s.scalar(select(func.count()).select_from(KieGroundedReviewRevision)) == 1


@pytest.mark.parametrize(
    "mutation",
    [
        "utf16",
        "label",
        "alias",
        "scope",
        "duplicate",
        "extra",
        "unknown_anchor",
        "wrong_normalization_kind",
    ],
)
def test_invalid_semantic_edits_are_not_written(tmp_path, mutation):
    with client_fixture(tmp_path) as (client, record):
        a = record["annotation"]
        if mutation == "utf16":
            a["entities"][0]["text_spans"][0]["end"] = 5
        elif mutation == "label":
            a["entities"][0]["labels"] = ["INVENTED_LABEL"]
        elif mutation == "alias":
            a["entities"][2]["normalizations"][0]["value"] = "Female"
        elif mutation == "scope":
            a["relations"][0]["subject_id"] = "case"
        elif mutation == "duplicate":
            a["relations"].append(copy.deepcopy(a["relations"][0]))
        elif mutation == "extra":
            a["input"] = {"text": "rewritten"}
        elif mutation == "unknown_anchor":
            a["subjects"][1]["anchor_entity_ids"] = ["unknown"]
        elif mutation == "wrong_normalization_kind":
            a["entities"][0]["normalizations"] = [
                {
                    "kind": "DATE",
                    "value": "2026-01-01",
                    "catalog_key": None,
                    "catalog_version": None,
                    "status": "VERIFIED",
                }
            ]
        response = post(client, record)
        assert response.status_code == 422, response.text
        assert client.get(PREFIX + "/records/proposal").json()["version"] == 0


def test_issues_acknowledged_approval_is_not_training_gold(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        record["annotation"]["relations"][0]["decision"] = "UNRESOLVED"
        record["annotation"]["coverage"][0]["ser"] = "PARTIAL"
        draft = post(client, record).json()
        assert {"UNRESOLVED_RELATIONS", "PARTIAL_COVERAGE"} <= set(draft["issues"])
        assert post(client, draft["record"], version=1, action="APPROVED").status_code == 422
        response = post(
            client,
            draft["record"],
            version=1,
            action="APPROVED",
            acknowledged_issues=draft["issues"],
        )
        assert response.status_code == 200
        assert response.json()["training_eligible"] is False
        assert client.get(PREFIX + "/batches/batch/approved.jsonl").text == ""


def test_conflicting_candidates_stay_visible(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        n = copy.deepcopy(record["annotation"]["entities"][2]["normalizations"][0])
        n["value"] = "M"
        record["annotation"]["entities"][2]["normalizations"].append(n)
        draft = post(client, record).json()
        assert "CONFLICTING_NORMALIZED_CANDIDATES" in draft["issues"]
        assert [
            n["value"] for n in draft["record"]["annotation"]["entities"][2]["normalizations"]
        ] == ["F", "M"]


@pytest.mark.parametrize("changed_source", ["text", "token", "image"])
def test_source_changes_block_approval_without_committing(tmp_path, changed_source):
    with client_fixture(tmp_path) as (client, record):
        draft = post(client, record).json()
        if changed_source == "image":
            client.app.state.annotation_storage.write_bytes("page.png", b"replacement")
        else:
            with client.app.state.database.session() as s:
                if changed_source == "text":
                    s.get(CaseTextReconstruction, "reconstruction").reconstructed_text = "changed"
                else:
                    s.get(OcrReviewToken, "name").reviewed_text = "changed"
        assert post(client, draft["record"], version=1, action="APPROVED").status_code == 409
        assert client.get(PREFIX + "/records/proposal").json()["version"] == 1


def test_empty_review_requires_explicit_confirmation_and_reviewer(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        record["annotation"]["subjects"] = record["annotation"]["subjects"][:1]
        record["annotation"]["entities"] = []
        record["annotation"]["relations"] = []
        assert post(client, record, reviewed_by="   ").status_code == 422
        assert (
            post(
                client,
                record,
                action="APPROVED",
                acknowledged_issues=["EMPTY_ENTITY_SET", "EMPTY_RELATION_SET"],
            ).status_code
            == 422
        )
        result = post(
            client,
            record,
            action="APPROVED",
            confirm_empty=True,
            acknowledged_issues=["EMPTY_ENTITY_SET", "EMPTY_RELATION_SET"],
        )
        assert result.status_code == 200
        assert result.json()["training_eligible"] is False


def test_image_access_and_rejection(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        response = client.get(PREFIX + "/records/proposal/pages/page-1/image")
        assert response.status_code == 200 and response.content == PNG
        assert client.get(PREFIX + "/records/proposal/pages/unrelated/image").status_code == 404
        assert post(client, record, action="REJECTED").status_code == 422
        rejected = post(client, record, action="REJECTED", review_note="Wrong source packet")
        assert rejected.status_code == 200 and rejected.json()["status"] == "REJECTED"
        assert client.get(PREFIX + "/batches/batch/approved.jsonl").text == ""


def test_malformed_annotation_returns_validation_error(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        record["annotation"]["relations"] = [None]
        assert post(client, record).status_code == 422


def test_document_label_requires_a_real_subject_and_evidence(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        record["annotation"]["document_labels"] = [
            {
                "subject_id": "unknown",
                "field_key": "applicant.relationship",
                "value": "relative",
                "value_kind": "TEXT",
                "catalog_version": None,
                "evidence_spans": [{"start": 0, "end": 4, "text": "A😀LI"}],
                "review_status": "PROPOSED",
            }
        ]
        assert post(client, record).status_code == 422


def test_review_uses_the_configured_business_catalog(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        custom = tmp_path / "custom-catalog.json"
        custom.write_text(
            json.dumps(
                {
                    "version": "custom-v1",
                    "catalogs": {"gender": {"items": [{"canonical": "Z", "aliases": []}]}},
                }
            ),
            encoding="utf-8",
        )
        client.app.state.grounded_kie_review_service.catalog_path = custom
        response = client.get(PREFIX + "/catalogs")
        assert response.json()["version"] == "custom-v1"
        assert response.json()["catalogs"]["gender"] == ["Z"]
        assert post(client, record).status_code == 422


def test_original_warning_cannot_be_hidden_to_enable_training(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        original = copy.deepcopy(record)
        original["annotation"]["warnings"].append(
            {
                "code": "SOURCE_EXCLUDES_ISSUE_DATE",
                "message": "Frozen input omitted a source date.",
                "related_ids": [],
            }
        )
        with client.app.state.database.session() as session:
            session.get(KieGroundedRecord, "proposal").payload_json = json.dumps(original)
        assert post(client, record).status_code == 422


def test_new_draft_supersedes_previous_approved_export(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        approved = post(client, record, action="APPROVED")
        assert approved.status_code == 200
        assert client.get(PREFIX + "/batches/batch/approved.jsonl").text
        assert post(client, approved.json()["record"], version=1).status_code == 200
        assert client.get(PREFIX + "/batches/batch/approved.jsonl").text == ""


def test_sql_server_review_tables_preserve_unicode_and_versions():
    from sqlalchemy.dialects import mssql
    from sqlalchemy.schema import CreateTable

    from app.db.models import KieGroundedReviewHead

    ddl = str(CreateTable(KieGroundedReviewRevision.__table__).compile(dialect=mssql.dialect()))
    assert "NVARCHAR(max)" in ddl
    assert "UNIQUE (base_record_id, version)" in ddl
    head = str(CreateTable(KieGroundedReviewHead.__table__).compile(dialect=mssql.dialect()))
    assert "PRIMARY KEY (base_record_id)" in head


def test_approved_export_uses_a_sql_server_compatible_boolean_filter(tmp_path):
    from sqlalchemy import event
    from sqlalchemy.dialects import mssql

    with client_fixture(tmp_path) as (client, record):
        statements = []

        def capture(connection, clause, multiparams, params, execution_options):
            statements.append(clause)

        engine = client.app.state.database.engine
        event.listen(engine, "before_execute", capture)
        try:
            response = client.get(PREFIX + "/batches/batch/approved.jsonl")
        finally:
            event.remove(engine, "before_execute", capture)
        assert response.status_code == 200
        sql = [
            str(statement.compile(dialect=mssql.dialect()))
            for statement in statements
            if "training_eligible" in str(statement)
        ]
        assert len(sql) == 1
        assert "training_eligible = 1" in sql[0]
        assert "IS 1" not in sql[0]


@pytest.mark.parametrize("identity_status", ["UNRESOLVED", "CONFIRMED"])
def test_descriptive_person_anchor_never_fabricates_a_confirmed_identity(tmp_path, identity_status):
    with client_fixture(tmp_path) as (client, record):
        record["taxonomy_version"] = "unit-test-person-reference"
        record["task"]["entity_labels"].append("PERSON_REFERENCE")
        record["annotation"]["entities"][1]["labels"] = ["PERSON_REFERENCE"]
        record["annotation"]["subjects"][2]["identity_status"] = identity_status
        record["annotation"]["relations"] = [
            r for r in record["annotation"]["relations"] if r["entity_id"] != "other"
        ]
        # The taxonomy belongs to the immutable source proposal, not to editable annotation.
        proposal = copy.deepcopy(record)
        proposal["annotation"]["subjects"][2]["identity_status"] = "UNRESOLVED"
        with client.app.state.database.session() as session:
            session.get(KieGroundedRecord, "proposal").payload_json = json.dumps(proposal)
        response = post(client, record)
        if identity_status == "CONFIRMED":
            assert response.status_code == 422
            assert client.get(PREFIX + "/records/proposal").json()["version"] == 0
        else:
            assert response.status_code == 200
            draft = response.json()
            assert "IDENTITY_UNRESOLVED" in draft["issues"]
            approved = post(
                client, draft["record"], version=1, action="APPROVED",
                acknowledged_issues=draft["issues"],
            )
            assert approved.status_code == 200
            assert approved.json()["training_eligible"] is False
            assert client.get(PREFIX + "/batches/batch/approved.jsonl").text == ""


def test_gender_alone_cannot_anchor_an_unnamed_applicant(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        person = record["annotation"]["subjects"][2]
        person["anchor_entity_ids"] = ["gender"]
        person["identity_status"] = "UNRESOLVED"
        assert post(client, record).status_code == 422


def test_review_queue_lists_and_filters_records(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        assert client.get(PREFIX + "/review-queues").json() == {"items": []}
        with client.app.state.database.session() as session:
            session.get(KieGroundedRecord, "proposal").review_queue = "GOLD_TEST_20261203"

        queues = client.get(PREFIX + "/review-queues").json()["items"]
        assert len(queues) == 1
        assert queues[0]["review_queue"] == "GOLD_TEST_20261203"
        assert queues[0]["records"] == 1
        assert queues[0]["approved"] == 0

        filtered = client.get(PREFIX + "/records", params={"review_queue": "ALL"}).json()
        assert filtered["total"] == 1
        assert filtered["items"][0]["base_record_id"] == "proposal"
        assert filtered["items"][0]["review_queue"] == "GOLD_TEST_20261203"

        by_name = client.get(
            PREFIX + "/records", params={"review_queue": "GOLD_TEST_20261203"}
        ).json()
        assert by_name["total"] == 1

        empty = client.get(
            PREFIX + "/records", params={"review_queue": "GOLD_VAL_20261203"}
        ).json()
        assert empty["total"] == 0

        # Approve and confirm approved count increments
        draft = post(client, record).json()
        approved = post(
            client,
            draft["record"],
            version=1,
            action="APPROVED",
            acknowledged_issues=draft["issues"],
        )
        assert approved.status_code == 200
        queues_after = client.get(PREFIX + "/review-queues").json()["items"]
        assert queues_after[0]["approved"] == 1
