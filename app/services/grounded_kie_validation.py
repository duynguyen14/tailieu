"""Validate human edits, never generate semantic labels or auto-select candidates."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

from app.core.config import PROJECT_ROOT


class GroundedValidationError(ValueError):
    pass


@lru_cache(maxsize=1)
def contract() -> dict:
    return json.loads(
        (PROJECT_ROOT / "config/kie_grounded_v1.schema.json").read_text(encoding="utf-8")
    )


@lru_cache(maxsize=8)
def catalog(path: Path | None = None) -> dict:
    return json.loads(
        (path or PROJECT_ROOT / "config/business_catalog.v1.json").read_text(encoding="utf-8")
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GroundedValidationError(message)


def validate_record(record: dict, *, catalog_path: Path | None = None) -> list[str]:
    """Structural/grounding checks reject invalid edits; returned issues need human attention."""
    errors = sorted(
        Draft202012Validator(contract()).iter_errors(record), key=lambda e: str(list(e.path))
    )
    if errors:
        error = errors[0]
        raise GroundedValidationError(f"{'/'.join(map(str, error.path))}: {error.message}")
    source, inp, ann, task = (record[k] for k in ("source", "input", "annotation", "task"))
    _require(
        hashlib.sha256(inp["text"].encode("utf-8")).hexdigest() == source["text_sha256"],
        "Frozen text hash mismatch.",
    )
    pages = {p["page_id"]: p for p in inp["pages"]}
    _require(len(pages) == len(inp["pages"]), "Duplicate page IDs.")
    tokens = {}
    for p in pages.values():
        for token in p["tokens"]:
            _require(token["ocr_review_token_id"] not in tokens, "Duplicate OCR token IDs.")
            tokens[token["ocr_review_token_id"]] = (p, token)
            x1, y1, x2, y2 = token["bbox"]
            _require(
                0 <= x1 < x2 <= p["ocr_image"]["width"]
                and 0 <= y1 < y2 <= p["ocr_image"]["height"],
                "Source bbox exceeds OCR image.",
            )
    entities = {e["entity_id"]: e for e in ann["entities"]}
    subjects = {s["subject_id"]: s for s in ann["subjects"]}
    _require(
        len(entities) == len(ann["entities"]) and len(subjects) == len(ann["subjects"]),
        "Duplicate entity/subject IDs.",
    )
    cases = [s for s in subjects.values() if s["kind"] == "CASE"]
    _require(
        len(cases) == 1 and cases[0]["subject_id"] == source["case_id"],
        "Exactly one source CASE subject is required.",
    )
    for subject in subjects.values():
        _require(
            all(a in entities for a in subject["anchor_entity_ids"]), "Unknown subject anchor."
        )
        if subject["kind"] == "APPLICANT":
            _require(bool(subject["anchor_entity_ids"]), "Applicant needs a source anchor.")
            anchor_labels = {
                label
                for anchor in subject["anchor_entity_ids"]
                for label in entities[anchor]["labels"]
            }
            _require(
                bool(anchor_labels & {"FULL_NAME", "PASSPORT_NUMBER"})
                or (
                    subject["identity_status"] == "UNRESOLVED"
                    and "PERSON_REFERENCE" in anchor_labels
                ),
                "Applicant needs a name/passport anchor, or an explicit PERSON_REFERENCE "
                "with identity_status UNRESOLVED. A descriptive reference cannot confirm identity.",
            )
    issues = set()
    physical = set()
    occupied = []
    for entity in entities.values():
        _require(
            set(entity["labels"]) <= set(task["entity_labels"]),
            "Entity label is outside the frozen taxonomy.",
        )
        key = tuple((s["start"], s["end"]) for s in entity["text_spans"])
        _require(
            key not in physical,
            "Duplicate physical entity: share one entity through multiple relations.",
        )
        physical.add(key)
        sorted_spans = sorted(key)
        _require(
            all(
                end <= following_start
                for (_, end), (following_start, _) in zip(
                    sorted_spans, sorted_spans[1:], strict=False
                )
            ),
            "A single entity cannot repeat or overlap its own text fragments.",
        )
        if len(entity["labels"]) > 1:
            issues.add("MULTI_LABEL_TRAINING_VIEW_REQUIRED")
        for span in entity["text_spans"]:
            if any(span["start"] < end and start < span["end"] for start, end in occupied):
                issues.add("OVERLAPPING_SPANS_TRAINING_VIEW_REQUIRED")
            occupied.append((span["start"], span["end"]))
            _require(
                0 <= span["start"] < span["end"] <= len(inp["text"]),
                "Text span outside frozen text.",
            )
            _require(
                inp["text"][span["start"] : span["end"]] == span["text"],
                "Text span does not match exact Unicode codepoint offsets.",
            )
            _require(
                not any(
                    span["start"] < s["end"] and s["start"] < span["end"]
                    for s in inp["synthetic_spans"]
                ),
                "Entity overlaps synthetic reconstruction markers.",
            )
        for span in entity["ocr_spans"]:
            _require(span["ocr_review_token_id"] in tokens, "Unknown OCR token.")
            p, token = tokens[span["ocr_review_token_id"]]
            _require(
                p["page_id"] == span["page_id"] and token["include_in_extraction"],
                "Excluded or wrong-page OCR token.",
            )
            _require(
                0 <= span["start"] < span["end"] <= len(token["text"]), "OCR span out of bounds."
            )
            _require(
                token["text"][span["start"] : span["end"]] == span["text"],
                "OCR span text mismatch.",
            )
        if entity["alignment_status"] == "EXACT":
            _require(
                [s["text"] for s in entity["text_spans"]]
                == [s["text"] for s in entity["ocr_spans"]],
                "EXACT text and OCR spans differ.",
            )
        if entity["alignment_status"] == "WHITESPACE_EQUIVALENT":
            _require(
                "".join("".join(s["text"] for s in entity["text_spans"]).split())
                == "".join("".join(s["text"] for s in entity["ocr_spans"]).split()),
                "WHITESPACE_EQUIVALENT source texts differ beyond whitespace.",
            )
        if not entity["ocr_spans"] or (
            entity["alignment_status"] == "MANUALLY_VERIFIED" and not entity["alignment_note"]
        ):
            issues.add("ALIGNMENT_INCOMPLETE")
        if entity["alignment_status"] not in {
            "EXACT",
            "WHITESPACE_EQUIVALENT",
            "MANUALLY_VERIFIED",
        }:
            issues.add("ALIGNMENT_INCOMPLETE")
        for norm in entity["normalizations"]:
            if norm["kind"] == "CATALOG":
                definitions = catalog(catalog_path)["catalogs"]
                _require(
                    norm["catalog_version"] == catalog(catalog_path)["version"],
                    "Catalog version mismatch.",
                )
                _require(norm["catalog_key"] in definitions, "Unknown catalog key.")
                supported = set(
                    contract()["x-field-label-support"].get(
                        ("note." if norm["catalog_key"] == "sender_organization" else "applicant.")
                        + norm["catalog_key"],
                        [],
                    )
                )
                if norm["catalog_key"] == "nationality":
                    supported.add("COUNTRY")
                if norm["catalog_key"] == "sender_organization":
                    supported.add("ORGANIZATION")
                _require(
                    bool(set(entity["labels"]) & supported),
                    "Catalog key does not match the entity labels.",
                )
                allowed = {item["canonical"] for item in definitions[norm["catalog_key"]]["items"]}
                _require(
                    norm["value"] in allowed,
                    "Catalog value must be a canonical code, not an alias/name.",
                )
            if norm["kind"] == "DATE":
                _require(
                    bool(
                        set(entity["labels"])
                        & {
                            "DATE",
                            "DATE_OF_BIRTH",
                            "NOTE_ISSUE_DATE",
                            "PASSPORT_ISSUE_DATE",
                            "PASSPORT_EXPIRATION",
                            "ENTRY_DATE",
                            "EXIT_DATE",
                        }
                    ),
                    "DATE normalization requires a date entity label.",
                )
                try:
                    _require(
                        date.fromisoformat(norm["value"]).isoformat() == norm["value"],
                        "Date must use YYYY-MM-DD.",
                    )
                except ValueError as exc:
                    raise GroundedValidationError("Invalid ISO calendar date.") from exc
    relation_ids, triples, values = set(), set(), {}
    code_fields = {
        "applicant.gender",
        "applicant.nationality",
        "applicant.passport_type",
        "applicant.visa_type",
        "applicant.number_of_entries",
    }
    date_fields = {
        "note.issue_date",
        "applicant.date_of_birth",
        "applicant.passport_issue_date",
        "applicant.passport_expiration",
        "applicant.entry_date",
        "applicant.exit_date",
    }
    for rel in ann["relations"]:
        _require(rel["relation_id"] not in relation_ids, "Duplicate relation ID.")
        relation_ids.add(rel["relation_id"])
        _require(
            rel["entity_id"] in entities and rel["subject_id"] in subjects,
            "Unknown relation endpoint.",
        )
        subject, entity, field = (
            subjects[rel["subject_id"]],
            entities[rel["entity_id"]],
            rel["field_key"],
        )
        _require(field in task["field_keys"], "Unknown field key.")
        _require(
            field.startswith("note." if subject["kind"] == "CASE" else "applicant."),
            "Relation subject/field scope mismatch.",
        )
        triple = (rel["subject_id"], rel["entity_id"], field)
        _require(triple not in triples, "Duplicate or contradictory relation decisions.")
        triples.add(triple)
        for span in rel["evidence_spans"]:
            _require(
                0 <= span["start"] < span["end"] <= len(inp["text"])
                and inp["text"][span["start"] : span["end"]] == span["text"],
                "Relation evidence does not match source.",
            )
        _require(
            any(
                evidence["start"] <= mention["start"] and evidence["end"] >= mention["end"]
                for evidence in rel["evidence_spans"]
                for mention in entity["text_spans"]
            ),
            "Relation evidence must include the referenced source mention.",
        )
        if rel["decision"] == "UNRESOLVED":
            issues.add("UNRESOLVED_RELATIONS")
        if rel["decision"] != "LINK":
            continue
        _require(
            bool(set(entity["labels"]) & set(contract()["x-field-label-support"].get(field, []))),
            "Positive relation label does not support its field.",
        )
        norms = [n for n in entity["normalizations"] if n["status"] == "VERIFIED"]
        if field in code_fields and not any(
            n["kind"] == "CATALOG" and n["catalog_key"] == field.split(".")[1] for n in norms
        ):
            issues.add("CATALOG_MAPPING_INCOMPLETE")
        if field in date_fields and not any(n["kind"] == "DATE" for n in norms):
            issues.add("DATE_NORMALIZATION_INCOMPLETE")
        # Only compare explicit normalized candidates. Never infer a winner from raw strings.
        for norm in norms:
            if norm["kind"] in {"CATALOG", "DATE"} and (
                norm["kind"] != "CATALOG" or norm["catalog_key"] == field.split(".")[1]
            ):
                values.setdefault((rel["subject_id"], field), set()).add(norm["value"])
    if any(len(v) > 1 for v in values.values()):
        issues.add("CONFLICTING_NORMALIZED_CANDIDATES")
    covered = set()
    for coverage in ann["coverage"]:
        _require(
            coverage["page_id"] in pages and set(coverage["field_keys"]) <= set(task["field_keys"]),
            "Invalid coverage page/field.",
        )
        for field in coverage["field_keys"]:
            pair = (coverage["page_id"], field)
            _require(pair not in covered, "Duplicate field coverage.")
            covered.add(pair)
        if coverage["ser"] != "COMPLETE" or coverage["re"] != "COMPLETE":
            issues.add("PARTIAL_COVERAGE")
    if len(covered) != len(pages) * len(task["field_keys"]):
        issues.add("PARTIAL_COVERAGE")
    if any(s["identity_status"] != "CONFIRMED" for s in subjects.values()):
        issues.add("IDENTITY_UNRESOLVED")
    for warning in ann["warnings"]:
        _require(
            set(warning["related_ids"]) <= set(entities) | set(subjects) | relation_ids,
            "Unknown warning reference.",
        )
        warning_code = warning["code"]
        # Some proposals already store the public issue prefix. Preserve every
        # explicit source-attention warning, without silently losing it or
        # adding the prefix a second time.
        if warning_code.startswith("SOURCE_REQUIRES_ATTENTION:"):
            issues.add(warning_code)
        elif warning_code in {
            "SOURCE_EXCLUDES_ISSUE_DATE",
            "SOURCE_OCR_NAME_ERRORS",
            "SOURCE_OCR_PASSPORT_ERROR",
            "RECONSTRUCTED_TABLE_ROW_SHIFT",
            "CONTRADICTORY_HONORIFIC",
        }:
            issues.add("SOURCE_REQUIRES_ATTENTION:" + warning["code"])
    for label in ann["document_labels"]:
        _require(label["subject_id"] in subjects, "Unknown document-label subject.")
        subject = subjects[label["subject_id"]]
        _require(
            label["field_key"].startswith("note." if subject["kind"] == "CASE" else "applicant."),
            "Document-label subject/field scope mismatch.",
        )
        for span in label["evidence_spans"]:
            _require(
                0 <= span["start"] < span["end"] <= len(inp["text"])
                and inp["text"][span["start"] : span["end"]] == span["text"],
                "Document-label evidence does not match the frozen source.",
            )
        # Semantic labels need their own approved taxonomy/training view; not auto-approved here.
        issues.add("DOCUMENT_LABEL_TRAINING_NOT_CONFIGURED")
    if not entities:
        issues.add("EMPTY_ENTITY_SET")
    if not ann["relations"]:
        issues.add("EMPTY_RELATION_SET")
    return sorted(issues)
