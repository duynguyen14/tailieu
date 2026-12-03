"""Prepare silver supervision and a held-out review pool from frozen proposals.

No DB writes, semantic guessing, automatic approval, or model downloads. Corrections
must name exact entities and pin the complete source payload by hash.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from app.services.grounded_kie_validation import validate_record


def payload_hash(record: dict) -> str:
    raw = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def apply_correction(record: dict, decision: dict) -> tuple[dict, list[dict]]:
    """Apply explicit exclusions only; do not infer replacement labels or values."""
    if payload_hash(record) != decision["expected_payload_sha256"]:
        raise ValueError("Correction source changed; recheck the annotation before applying it.")
    result = copy.deepcopy(record)
    ann = result["annotation"]
    if ann["status"] != "PROPOSED" or ann["author"]["kind"] != "ASSISTANT":
        raise ValueError("Only assistant proposals may be corrected by this preparation step.")
    by_id = {e["entity_id"]: e for e in ann["entities"]}
    exclusions = decision["exclude_entities"]
    ids = {x["entity_id"] for x in exclusions}
    if not ids or len(ids) != len(exclusions) or not ids <= by_id.keys():
        raise ValueError("Correction must name unique existing entity IDs.")
    if any(ids.intersection(s["anchor_entity_ids"]) for s in ann["subjects"]):
        raise ValueError("Removing an identity anchor needs a separate semantic review.")
    removed = []
    for item in exclusions:
        entity = by_id[item["entity_id"]]
        if ([s["text"] for s in entity["text_spans"]] != item["expected_text"]
                or entity["labels"] != item["expected_labels"] or not item["reason"].strip()):
            raise ValueError("Correction evidence does not match the named source entity.")
        edges = [r for r in ann["relations"] if r["entity_id"] == entity["entity_id"]]
        removed.append({"entity": copy.deepcopy(entity), "relations": copy.deepcopy(edges),
                        "reason": item["reason"]})
    removed_rel_ids = {r["relation_id"] for x in removed for r in x["relations"]}
    ann["entities"] = [e for e in ann["entities"] if e["entity_id"] not in ids]
    ann["relations"] = [r for r in ann["relations"] if r["relation_id"] not in removed_rel_ids]
    for warning in ann["warnings"]:
        warning["related_ids"] = [i for i in warning["related_ids"] if i not in ids | removed_rel_ids]
    # Do not claim complete coverage after removing a bad annotation. Preserve
    # the other fields' coverage, and preserve all original source evidence.
    affected = defaultdict(set)
    for item in removed:
        entity = item["entity"]
        pages = {s["page_id"] for s in entity["ocr_spans"]}
        pages.update(p["page_id"] for p in result["input"]["pages"]
                     if any(s["start"] < t["end"] and t["start"] < s["end"]
                            for s in entity["text_spans"] for t in p["text_ranges"]))
        for page in pages:
            affected[page].update(r["field_key"] for r in item["relations"])
    coverage = []
    for entry in ann["coverage"]:
        partial = set(entry["field_keys"]) & affected[entry["page_id"]]
        remaining = [f for f in entry["field_keys"] if f not in partial]
        if remaining:
            coverage.append({**entry, "field_keys": remaining})
        if partial:
            coverage.append({**entry, "field_keys": sorted(partial), "ser": "PARTIAL", "re": "PARTIAL"})
    ann["coverage"] = coverage
    ann["warnings"].append({"code": "QUALITY_CORRECTION_EXCLUDED_SOURCE_SPANS",
                            "message": decision["reason"], "related_ids": []})
    ann["parent_record_id"] = record["record_id"]
    ann["author"]["id"] = "codex-quality-correction"
    ann["reviewed_by"] = None
    result["record_id"] = str(uuid5(NAMESPACE_URL, "kie-quality-correction:" + record["record_id"]
                                    + ":" + payload_hash(decision)))
    issues = validate_record(result)
    result["validation"] = {"text_ready": False, "layout_ready": False, "re_ready": False,
                            "issues": sorted(set(issues) | {"PROPOSED_ASSISTANT_ANNOTATION"})}
    return result, removed


def grouped_records(records: list[dict], explicit_groups: list[list[str]]) -> list[list[dict]]:
    """Group split units, never merge applicants or their annotations.

    Shared explicit passport values are a conservative leakage guard, even if
    the letters differ. Missing/ambiguous passport values are not guessed.
    """
    ids = {r["record_id"] for r in records}
    parent = {i: i for i in ids}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[max(root(a), root(b))] = min(root(a), root(b))

    owners = {}
    case_records = defaultdict(list)
    for record in records:
        rid, src = record["record_id"], record["source"]
        case_records[src["case_id"]].append(rid)
        keys = [("case", src["case_id"]), ("document", src["document_id"]),
                ("text", src["text_sha256"])]
        keys += [("image", p["ocr_image"]["sha256"]) for p in record["input"]["pages"]
                 if p["ocr_image"].get("sha256")]
        entities = {e["entity_id"]: e for e in record["annotation"]["entities"]}
        for rel in record["annotation"]["relations"]:
            if rel["decision"] != "LINK" or rel["field_key"] != "applicant.passport_number":
                continue
            entity = entities[rel["entity_id"]]
            # Raw OCR and explicit verified normalizations are both leakage keys.
            values = ["".join(s["text"] for s in entity["text_spans"])]
            values += [n["value"] for n in entity["normalizations"]
                       if n["kind"] == "TEXT" and n["status"] == "VERIFIED"]
            for value in values:
                value = "".join(value.upper().split())
                if value:
                    keys.append(("passport", value))
        for key in keys:
            if key in owners:
                union(rid, owners[key])
            owners[key] = rid
    for cases in explicit_groups:
        members = [rid for case in cases for rid in case_records[case]]
        for member in members[1:]:
            union(members[0], member)
    groups = defaultdict(list)
    for record in records:
        groups[root(record["record_id"])].append(record)
    return [sorted(g, key=lambda r: r["record_id"]) for _, g in sorted(groups.items())]


def review_splits(groups: list[list[dict]], holdout_groups: int, seed: int) -> dict[str, str]:
    if holdout_groups < 2 or holdout_groups >= len(groups):
        raise ValueError("Holdout must reserve at least two groups and leave training groups.")
    rng = random.Random(seed)
    remaining = list(groups)
    rng.shuffle(remaining)
    coverage = Counter()
    result = {}

    def features(group):
        out = set()
        for record in group:
            ann = record["annotation"]
            people = sum(s["kind"] == "APPLICANT" for s in ann["subjects"])
            out.add("people:" + ("1" if people == 1 else "2-4" if people <= 4 else "5+"))
            out.add("pages:" + ("1" if len(record["input"]["pages"]) == 1 else "multiple"))
            out.add("issues:" + str(bool(validate_record(record))))
            for e in ann["entities"]:
                out.update("label:" + label for label in e["labels"])
                for n in e["normalizations"]:
                    if n["kind"] == "CATALOG" and n["catalog_key"] == "sender_organization":
                        out.add("sender:" + n["value"])
        return out

    feature_cache = {g[0]["record_id"]: features(g) for g in remaining}
    feature_totals = Counter(f for fs in feature_cache.values() for f in fs)
    # Keep scarce labels in training. A coverage-only greedy sampler would pull
    # most of the occupation/reference examples into the holdout pool.
    label_caps = {f: (max(2, total // 4) if total >= 3 else 0)
                  for f, total in feature_totals.items() if f.startswith("label:")}
    for index in range(holdout_groups):
        eligible = [g for g in remaining if all(coverage[f] < label_caps[f]
                    for f in feature_cache[g[0]["record_id"]] if f.startswith("label:"))]
        if not eligible:
            raise ValueError("Requested holdout would exhaust scarce training labels; reduce its size.")
        chosen = max(eligible, key=lambda g: sum(1 / (1 + coverage[f])
                     for f in feature_cache[g[0]["record_id"]]))
        for record in chosen:
            result[record["record_id"]] = "validation_candidate" if index % 2 == 0 else "test_candidate"
        coverage.update(feature_cache[chosen[0]["record_id"]])
        remaining.remove(chosen)
    for group in remaining:
        for record in group:
            result[record["record_id"]] = "train_candidate"
    return result


def supervision(record: dict, removed: list[dict]) -> dict:
    """Explicit silver positives/negatives only; unlabelled positions stay unknown."""
    ann = record["annotation"]
    entities = {e["entity_id"]: e for e in ann["entities"]}
    mask = {}
    occupied = []
    for entity in entities.values():
        eid = entity["entity_id"]
        if len(entity["labels"]) != 1:
            mask[eid] = "MULTI_LABEL"
        if (not entity["ocr_spans"] or entity["alignment_status"] not in
                {"EXACT", "WHITESPACE_EQUIVALENT", "MANUALLY_VERIFIED"}):
            mask[eid] = "ALIGNMENT_INCOMPLETE"
        for span in entity["text_spans"]:
            for start, end, other in occupied:
                if span["start"] < end and start < span["end"]:
                    mask[eid] = mask[other] = "OVERLAPPING_ENTITY"
            occupied.append((span["start"], span["end"], eid))
    unresolved = {s["subject_id"] for s in ann["subjects"] if s["identity_status"] != "CONFIRMED"}
    candidates = defaultdict(set)
    for rel in ann["relations"]:
        if rel["decision"] == "LINK":
            for n in entities[rel["entity_id"]]["normalizations"]:
                if n["status"] == "VERIFIED" and (n["kind"] == "DATE" or
                        (n["kind"] == "CATALOG" and n["catalog_key"] == rel["field_key"].split(".")[-1])):
                    candidates[rel["subject_id"], rel["field_key"]].add(n["value"])
    relations, excluded = [], []
    for rel in ann["relations"]:
        reason = ("UNRESOLVED" if rel["decision"] == "UNRESOLVED" else
                  "ENTITY_MASKED" if rel["entity_id"] in mask else
                  "IDENTITY_UNRESOLVED" if rel["subject_id"] in unresolved else
                  "CONFLICTING_CANDIDATES" if len(candidates[rel["subject_id"], rel["field_key"]]) > 1 else None)
        if reason:
            excluded.append({"relation_id": rel["relation_id"], "reason": reason})
        else:
            relations.append(rel)
    return {"record_id": record["record_id"], "case_id": record["source"]["case_id"],
            "annotation_quality": "SILVER_ASSISTANT_NOT_HUMAN_APPROVED",
            "unlabelled_token_policy": "IGNORE_LOSS_NOT_O",
            "unlisted_relation_policy": "UNKNOWN_NOT_NO_LINK",
            "entities": [e for e in entities.values() if e["entity_id"] not in mask],
            "masked_entities": [{"entity_id": eid, "reason": reason} for eid, reason in sorted(mask.items())],
            "excluded_source_spans": removed, "relations": relations, "masked_relations": excluded}


def prepare(records: list[dict], manifest: dict, *, holdout_groups: int = 40, seed: int = 20261203) -> dict:
    ids = [r["record_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate record IDs in input.")
    if len({r["source"]["case_id"] for r in records}) != len(records):
        raise ValueError("Select one current proposal per case before preparation.")
    corrections = {d["record_id"]: d for d in manifest["corrections"]}
    if len(corrections) != len(manifest["corrections"]) or not corrections.keys() <= set(ids):
        raise ValueError("Duplicate or unknown correction record IDs.")
    corrected, exclusions, original_ids = [], {}, {}
    for source in sorted(records, key=lambda r: r["record_id"]):
        validate_record(source)
        if source["annotation"]["status"] != "PROPOSED" or source["annotation"]["author"]["kind"] != "ASSISTANT":
            raise ValueError("This silver preparation accepts assistant proposals only, not human gold.")
        record, removed = (apply_correction(source, corrections[source["record_id"]])
                           if source["record_id"] in corrections else (copy.deepcopy(source), []))
        corrected.append(record)
        exclusions[record["record_id"]] = removed
        original_ids[record["record_id"]] = source["record_id"]
    groups = grouped_records(corrected, manifest.get("same_split_case_groups", []))
    splits = review_splits(groups, holdout_groups, seed)
    rows, review, targets = [], [], []
    for group in groups:
        gid = min(r["source"]["case_id"] for r in group)
        for record in group:
            rid = record["record_id"]
            issues = validate_record(record)
            row = {"record_id": rid, "base_record_id": original_ids[rid],
                   "case_id": record["source"]["case_id"], "split_group": gid,
                   "split": splits[rid], "technical_issues": issues,
                   "human_approved": False, "gold_eligible": False,
                   "removed_entities": len(exclusions[rid])}
            rows.append(row)
            if splits[rid] == "train_candidate":
                targets.append(supervision(record, exclusions[rid]))
            if splits[rid] != "train_candidate" or issues or exclusions[rid]:
                review.append({**row, "review_scope": "FULL_GOLD_REVIEW" if splits[rid] != "train_candidate"
                               else "TARGETED_ISSUES_ONLY", "warnings": record["annotation"]["warnings"],
                               "excluded_source_spans": exclusions[rid]})
    return {"records": corrected, "corrections": [r for r in corrected if r["record_id"] != original_ids[r["record_id"]]],
            "split_manifest": rows, "review_queue": review, "silver_supervision": targets,
            "summary": {"records": len(records), "corrected_proposals": len(corrections),
                        "removed_entities": sum(map(len, exclusions.values())),
                        "removed_relations": sum(len(x["relations"]) for xs in exclusions.values() for x in xs),
                        "split_groups": len(groups), "splits": dict(Counter(splits.values())),
                        "gold_eligible": 0, "seed": seed,
                        "holdout_groups": holdout_groups,
                        "holdout_label_policy": "retain scarce labels in training; group-cap max(2, n//4) for n>=3",
                        "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "manifest_sha256": payload_hash(manifest),
                        "source_sha256": payload_hash(sorted(records, key=lambda r: r["record_id"])),
                        "training_started": False, "db_modified": False}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--holdout-groups", default=40, type=int)
    parser.add_argument("--seed", default=20261203, type=int)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.records.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest = json.loads(args.decisions.read_text(encoding="utf-8"))
    result = prepare(records, manifest, holdout_groups=args.holdout_groups, seed=args.seed)
    # Never overwrite an existing dataset or accidentally mix different splits.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("records", "corrections", "split_manifest", "review_queue", "silver_supervision"):
        (args.output_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result[name]), encoding="utf-8")
    splits = {r["record_id"]: r["split"] for r in result["split_manifest"]}
    for name in ("train_candidate", "validation_candidate", "test_candidate"):
        (args.output_dir / f"{name}s.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result["records"]
                    if splits[r["record_id"]] == name), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(result["summary"], indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
