"""Export explicit annotation identity clusters and source-only mention pairs.

GET API or read saved review details; no DB writes, inferred approvals, model
downloads, synthetic examples, fuzzy labels, or changes to the v2 split.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import urllib.parse
import urllib.request

from tools.kie_coreference_data import (
    SPLITS, SPLIT_NAMES, digest, mention, pair_input, read_jsonl,
    validate_split_groups, write_jsonl,
)


def export_record(detail, frozen):
    record = detail.get("record", detail)
    ann = record["annotation"]
    source = record["source"]
    if source["case_id"] != frozen["case_id"]:
        raise ValueError("Frozen case and live annotation do not match.")
    subjects = {s["subject_id"]: s for s in ann["subjects"] if s["kind"] == "APPLICANT"}
    allowed_status = {"VERIFIED"} if SPLIT_NAMES[frozen["split"]] != "train" else {"VERIFIED", "PROPOSED"}
    if SPLIT_NAMES[frozen["split"]] != "train" and detail.get("status", ann["status"]) != "APPROVED":
        raise ValueError("Held-out annotations must retain their approved revision.")
    links, nonlinks = defaultdict(set), defaultdict(set)
    unresolved = set()
    for edge in ann["relations"]:
        if edge["field_key"] != "applicant.full_name" or edge["subject_id"] not in subjects:
            continue
        if edge["review_status"] not in allowed_status:
            continue
        eid, sid = edge["entity_id"], edge["subject_id"]
        if edge["decision"] == "LINK":
            links[eid].add(sid)
        elif edge["decision"] == "NO_LINK":
            nonlinks[eid].add(sid)
        else:
            unresolved.add(eid)
    names, skipped = {}, []
    for entity in ann["entities"]:
        if entity["labels"] != ["FULL_NAME"]:
            continue
        eid = entity["entity_id"]
        try:
            names[eid] = mention(record, entity)
        except ValueError as error:
            skipped.append({"entity_id": eid, "reason": str(error)})
    owners = {}
    for eid in names:
        sids = links[eid]
        if len(sids) == 1 and eid not in unresolved:
            sid = next(iter(sids))
            if sid not in nonlinks[eid] and subjects[sid].get("identity_status") == "CONFIRMED":
                owners[eid] = sid
    clusters = defaultdict(list)
    for eid, sid in owners.items():
        clusters[sid].append(eid)
    rid = frozen["record_id"]
    quality = "APPROVED_ANNOTATION" if detail.get("status", ann["status"]) == "APPROVED" else "SILVER_ASSISTANT"
    common = {"record_id": rid, "case_id": source["case_id"],
              "document_id": source["document_id"], "split_group": frozen["split_group"],
              "annotation_quality": quality, "source_payload_sha256": digest(record),
              "source_revision_id": detail.get("revision_id"),
              "source_text_sha256": digest(record["input"]["text"])}
    rows = []
    ordered = sorted(owners, key=lambda eid: (names[eid]["offset"], eid))
    for left_id, right_id in combinations(ordered, 2):
        left_owner, right_owner = owners[left_id], owners[right_id]
        target = int(left_owner == right_owner)
        row = {**common, "id": digest([rid, left_id, right_id]),
               "left_entity_id": left_id, "right_entity_id": right_id,
               "target": target, "decision": "SAME_PERSON" if target else "DIFFERENT_PERSON",
               "supervision_basis": "EXPLICIT_FULL_NAME_LINKS_TO_CONFIRMED_SUBJECTS",
               **pair_input(names[left_id], names[right_id])}
        rows.append(row)
    cluster_record = {**common, "filename": detail.get("filename"),
                      "clusters": [{"subject_id": sid, "mention_ids": sorted(ids)}
                                   for sid, ids in sorted(clusters.items())],
                      "mentions": list(names.values()),
                      "unknown_mention_ids": sorted(set(names) - set(owners)),
                      "skipped_mentions": skipped,
                      "scope": "ANNOTATED_APPLICANT_NAME_MENTIONS_ONLY_NOT_ALL_PERSON_ROLES"}
    return rows, cluster_record


def fetch_details(api_base, manifest):
    base = api_base.rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise ValueError("Expected an HTTP annotation review API base URL.")
    def get(item):
        rid = item["record_id"]
        url = f"{base}/records/{urllib.parse.quote(rid, safe='')}"
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=90) as response:
            value = json.load(response)
        if value["base_record_id"] != rid:
            raise ValueError("API returned another record.")
        return rid, value
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(get, manifest))


def export_dataset(manifest, details, output):
    validate_split_groups(manifest)
    if output.exists():
        raise FileExistsError("Output already exists; choose a NEW version directory.")
    all_rows, clusters, provenance = {s: [] for s in SPLITS}, {s: [] for s in SPLITS}, []
    for frozen in manifest:
        rid = frozen["record_id"]
        if rid not in details:
            raise ValueError(f"Missing detail for frozen record {rid}.")
        detail = details[rid]
        rows, cluster = export_record(detail, frozen)
        split = SPLIT_NAMES[frozen["split"]]
        all_rows[split].extend(rows)
        clusters[split].append(cluster)
        provenance.append({**frozen, "document_id": cluster["document_id"],
                           "source_payload_sha256": cluster["source_payload_sha256"],
                           "source_revision_id": cluster["source_revision_id"]})
    validate_split_groups(provenance)
    stats = {"schema_version": "kie-coreference-v1", "records": {}, "pairs": {},
             "candidate_scope": "ORACLE_NAME_MENTIONS_AND_EXPLICIT_APPLICANT_CLUSTERS",
             "role_supervision": "NOT_AVAILABLE_NOT_FABRICATED",
             "unknown_policy": "UNLINKED_AMBIGUOUS_AND_UNRESOLVED_NAMES_ARE_NOT_NEGATIVES",
             "label_policy": "EXPLICIT_SUBJECT_MEMBERSHIP_NOT_FUZZY_MATCHING",
             "frozen_split_sha256": digest(manifest)}
    for split in SPLITS:
        rows = all_rows[split]
        if set(r["target"] for r in rows) != {0, 1}:
            raise ValueError(f"Both classes required in {split}.")
        stats["records"][split] = len(clusters[split])
        stats["pairs"][split] = {
            "total": len(rows), "same_person": sum(r["target"] for r in rows),
            "different_person": sum(1-r["target"] for r in rows),
            "cross_page": sum(r["cross_page"] for r in rows),
            "same_person_different_text": sum(r["target"] and r["different_name_text"] for r in rows),
            "unknown_mentions": sum(len(c["unknown_mention_ids"]) for c in clusters[split]),
            "skipped_mentions": sum(len(c["skipped_mentions"]) for c in clusters[split]),
            "quality": dict(Counter(r["annotation_quality"] for r in rows)),
        }
    stats["dataset_fingerprint"] = digest({"rows": all_rows, "provenance": provenance})
    output.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        write_jsonl(output / f"coref_{split}.jsonl", all_rows[split])
        write_jsonl(output / f"clusters_{split}.jsonl", clusters[split])
    write_jsonl(output / "split_manifest.jsonl", provenance)
    (output / "dataset_statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    # File hashes verified after transfer; filenames only, no absolute server paths/credentials.
    import hashlib
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir()) if p.is_file()}
    (output / "checksums.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--review-api", help=".../api/v1/grounded-kie-review (GET only)")
    source.add_argument("--snapshot-dir", type=Path, help="Directory of saved review detail JSON files")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    manifest = read_jsonl(args.split_manifest)
    validate_split_groups(manifest)
    if args.output_dir.exists():
        parser.error("Choose a NEW output directory; v2 is never overwritten.")
    if args.review_api:
        details = fetch_details(args.review_api, manifest)
    else:
        details = {item["record_id"]: json.loads(
            (args.snapshot_dir / (item["record_id"] + ".json")).read_text(encoding="utf-8"))
                   for item in manifest}
    print(json.dumps(export_dataset(manifest, details, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
