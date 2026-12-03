"""Code invariants only. Fixtures are never benchmark or training documents."""
import copy
import hashlib
import json

import pytest

from tests.test_grounded_kie_review import client_fixture, fixture_record
from sqlalchemy import func, select
from app.db.models import KieGroundedRecord, KieGroundedReviewRevision
from app.services.grounded_kie_validation import validate_record
from tools.prepare_grounded_kie_training import (
    apply_correction, grouped_records, payload_hash, prepare, supervision,
)
from tools.publish_grounded_kie_corrections import publish


def exclusion(record, entity_id="gender"):
    entity = next(e for e in record["annotation"]["entities"] if e["entity_id"] == entity_id)
    return {"record_id": record["record_id"], "expected_payload_sha256": payload_hash(record),
            "reason": "Unit test exclusion", "exclude_entities": [{
                "entity_id": entity_id, "expected_text": [s["text"] for s in entity["text_spans"]],
                "expected_labels": entity["labels"], "reason": "Explicit test decision"}]}


@pytest.mark.parametrize("code", ["SOURCE_REQUIRES_ATTENTION:SOURCE_OCR_NAME_ERRORS",
                                  "SOURCE_REQUIRES_ATTENTION:SOURCE_OCR_PASSPORT_ERROR",
                                  "SOURCE_REQUIRES_ATTENTION:NEW_SOURCE_CONCERN"])
def test_prefixed_source_warning_cannot_fall_through_gold_filter(code):
    record = fixture_record()
    record["annotation"]["warnings"] = [{"code": code, "message": "test", "related_ids": []}]
    assert code in validate_record(record)
    assert not any("SOURCE_REQUIRES_ATTENTION:SOURCE_REQUIRES_ATTENTION:" in i
                   for i in validate_record(record))


def test_exclusion_keeps_sources_other_labels_and_immutable_history():
    record = fixture_record()
    original = copy.deepcopy(record)
    decision = exclusion(record)
    fixed, removed = apply_correction(record, decision)
    assert record == original
    assert fixed["input"] == record["input"] and fixed["source"] == record["source"]
    assert fixed["annotation"]["parent_record_id"] == record["record_id"]
    assert fixed["record_id"] != record["record_id"]
    assert fixed["annotation"]["status"] == "PROPOSED"
    assert fixed["annotation"]["reviewed_by"] is None
    assert len(fixed["annotation"]["entities"]) == 3
    assert len(removed[0]["relations"]) == 2
    assert all(r["entity_id"] != "gender" for r in fixed["annotation"]["relations"])
    assert "PARTIAL_COVERAGE" in validate_record(fixed)
    assert not any(fixed["validation"][k] for k in ("text_ready", "layout_ready", "re_ready"))
    assert apply_correction(record, decision) == (fixed, removed)


def test_stale_or_wrong_decision_and_identity_anchor_are_blocked():
    record = fixture_record()
    decision = exclusion(record)
    record["annotation"]["warnings"].append({"code": "TEST", "message": "new", "related_ids": []})
    with pytest.raises(ValueError, match="source changed"):
        apply_correction(record, decision)
    decision = exclusion(record)
    decision["exclude_entities"][0]["expected_text"] = ["wrong"]
    with pytest.raises(ValueError, match="evidence"):
        apply_correction(record, decision)
    with pytest.raises(ValueError, match="anchor"):
        apply_correction(record, exclusion(record, "name"))


def test_unknown_edges_are_not_negatives_and_ambiguous_entities_are_masked():
    record = fixture_record()
    record["annotation"]["relations"][0]["decision"] = "UNRESOLVED"
    record["annotation"]["relations"][1]["decision"] = "NO_LINK"
    record["annotation"]["entities"][2]["labels"].append("FULL_NAME")
    view = supervision(record, [])
    assert view["unlabelled_token_policy"] == "IGNORE_LOSS_NOT_O"
    assert not any(r["decision"] == "UNRESOLVED" for r in view["relations"])
    assert any(r["decision"] == "NO_LINK" for r in view["relations"])
    assert any(e["entity_id"] == "gender" for e in view["masked_entities"])
    assert not any(e["entity_id"] == "gender" for e in view["entities"])


def test_conflicting_normalized_values_are_not_arbitrarily_selected():
    record = fixture_record()
    gender = copy.deepcopy(record["annotation"]["entities"][2])
    gender["entity_id"] = "gender-2"
    gender["text_spans"] = [{"start": 20, "end": 21, "text": "M"}]
    gender["normalizations"][0]["value"] = "M"
    record["annotation"]["entities"].append(gender)
    rel = copy.deepcopy(record["annotation"]["relations"][3])
    rel.update(relation_id="conflict", entity_id="gender-2")
    record["annotation"]["relations"].append(rel)
    view = supervision(record, [])
    assert not any(r["subject_id"] == "alice" and r["field_key"] == "applicant.gender"
                   for r in view["relations"])
    assert any(r["reason"] == "CONFLICTING_CANDIDATES" for r in view["masked_relations"])


def split_fixture(index):
    record = fixture_record()
    record["record_id"] = f"record-{index}"
    src = record["source"]
    src.update(case_id=f"case-{index}", document_id=f"doc-{index}", text_sha256=str(index))
    for page in record["input"]["pages"]:
        page["ocr_image"]["sha256"] = f"image-{index}"
    record["annotation"]["relations"] = []
    return record


def test_split_units_keep_shared_images_passports_and_explicit_duplicates_together():
    records = [split_fixture(i) for i in range(7)]
    records[1]["input"]["pages"][0]["ocr_image"]["sha256"] = "image-0"
    for record in records[2:4]:
        record["annotation"]["relations"] = [{"decision": "LINK", "field_key": "applicant.passport_number",
                                               "entity_id": "passport"}]
    groups = grouped_records(records, [["case-4", "case-5"]])
    assert sorted(map(len, groups)) == [1, 2, 2, 2]
    # review_splits validates content features, so use the empty-proposal fixtures
    # for grouping assertions here; full real-data validation is tested separately.
    memberships = [{r["record_id"] for r in group} for group in groups]
    assert {"record-0", "record-1"} in memberships
    assert {"record-2", "record-3"} in memberships
    assert {"record-4", "record-5"} in memberships


def test_full_preparation_is_deterministic_and_never_calls_proposals_gold():
    # Same source values group together, so create separate frozen unit records.
    records = []
    for i in range(5):
        r = fixture_record()
        r["record_id"] = f"record-{i}"
        r["source"]["case_id"] = f"case-{i}"
        r["source"]["document_id"] = f"doc-{i}"
        r["annotation"]["subjects"][0]["subject_id"] = f"case-{i}"
        # Different source records with the same text must share a split.
        records.append(r)
    with pytest.raises(ValueError, match="Holdout"):
        prepare(records, {"corrections": []}, holdout_groups=2)
    for i, r in enumerate(records):
        records[i] = json.loads(json.dumps(r).replace("P123", f"P12{i}"))
        r = records[i]
        r["source"]["text_sha256"] = hashlib.sha256(r["input"]["text"].encode()).hexdigest()
        for p in r["input"]["pages"]:
            p["ocr_image"]["sha256"] = hashlib.sha256(f"unit-image-{i}".encode()).hexdigest()
    result = prepare(records, {"corrections": []}, holdout_groups=2)
    assert result == prepare(records, {"corrections": []}, holdout_groups=2)
    assert result["summary"]["splits"] == {"train_candidate": 3, "validation_candidate": 1, "test_candidate": 1}
    assert result["summary"]["gold_eligible"] == 0
    assert len(result["silver_supervision"]) == 3
    assert all(not r["human_approved"] and not r["gold_eligible"] for r in result["split_manifest"])
    records[0]["task"]["entity_labels"].append("COUNTRY")
    records[0]["annotation"]["entities"][2]["labels"].append("COUNTRY")
    rare_result = prepare(records, {"corrections": []}, holdout_groups=2)
    assert next(r for r in rare_result["split_manifest"] if r["record_id"] == "record-0")["split"] == "train_candidate"
    with pytest.raises(ValueError, match="Select one"):
        prepare([records[0], {**records[0], "record_id": "duplicate-case"}], {"corrections": []})
    record = fixture_record()
    record["annotation"]["status"] = "APPROVED"
    record["annotation"]["author"] = {"kind": "HUMAN", "id": "unit-reviewer"}
    record["annotation"]["reviewed_by"] = "unit-reviewer"
    with pytest.raises(ValueError, match="assistant proposals"):
        prepare([record], {"corrections": []})


def test_publish_is_append_only_idempotent_and_does_not_create_human_reviews(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        service = client.app.state.grounded_kie_review_service
        manifest = {"corrections": [exclusion(record)]}
        args = (service.database, service, [record], manifest, "unit-correction-batch")
        assert publish(*args)[0]["status"] == "DRY_RUN"
        with service.database.session() as session:
            assert session.scalar(select(func.count()).select_from(KieGroundedRecord)) == 1
        assert publish(*args, execute=True)[0]["status"] == "INSERTED"
        assert publish(*args, execute=True)[0]["status"] == "ALREADY_PRESENT"
        with service.database.session() as session:
            assert session.scalar(select(func.count()).select_from(KieGroundedRecord)) == 2
            assert session.scalar(select(func.count()).select_from(KieGroundedReviewRevision)) == 0
            assert json.loads(session.get(KieGroundedRecord, record["record_id"]).payload_json) == record


def test_publish_rejects_stale_db_and_human_review_without_writing(tmp_path):
    with client_fixture(tmp_path) as (client, record):
        service = client.app.state.grounded_kie_review_service
        changed = copy.deepcopy(record)
        changed["annotation"]["warnings"].append({"code": "TEST", "message": "stale", "related_ids": []})
        with pytest.raises(ValueError, match="Live source"):
            publish(service.database, service, [changed], {"corrections": [exclusion(changed)]}, "unit", execute=True)
        response = client.post("/api/v1/grounded-kie-review/records/proposal/reviews", json={
            "expected_version": 0, "reviewed_by": "unit-human", "action": "DRAFT",
            "annotation": record["annotation"]})
        assert response.status_code == 200
        with pytest.raises(ValueError, match="Human review"):
            publish(service.database, service, [record], {"corrections": [exclusion(record)]}, "unit", execute=True)
        with service.database.session() as session:
            assert session.scalar(select(func.count()).select_from(KieGroundedRecord)) == 1
