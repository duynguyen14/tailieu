from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Purely note/case-level entity types that never belong to an individual applicant.
NOTE_ONLY_ENTITY_TYPES: frozenset[str] = frozenset(
    {
        "NOTE_NUMBER",
        "NOTE_ISSUE_DATE",
        "NOTE_ISSUE_PLACE",
        "SENDER_ORGANIZATION",
        "RECIPIENT_ORGANIZATION",
        "REFERENCE_NUMBER",
    }
)


def _union_box(boxes: list[list[int]]) -> list[int]:
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    return [int(x0), int(y0), int(x1), int(y1)]


def _extract_page_spans(
    words: list[str],
    boxes: list[list[int]],
    labels: list[str],
    source_segments: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract grounded entity spans on a page using source_segments.entity_id."""
    anomalies: Counter[str] = Counter()
    if len(words) != len(boxes) or len(words) != len(labels) or len(words) != len(source_segments):
        anomalies["length_mismatch"] += 1

    grouped: dict[str, dict[str, Any]] = {}
    for idx, (word, box, lab, seg) in enumerate(zip(words, boxes, labels, source_segments)):
        eid = seg.get("entity_id") if isinstance(seg, dict) else None
        if not eid or lab == "O":
            continue
        etype = lab[2:] if lab.startswith(("B-", "I-")) else lab
        if eid not in grouped:
            grouped[eid] = {
                "entity_id": eid,
                "entity_type": etype,
                "word_indices": [],
                "types_seen": set(),
            }
        grouped[eid]["word_indices"].append(idx)
        grouped[eid]["types_seen"].add(etype)

    spans: list[dict[str, Any]] = []
    for eid, info in grouped.items():
        if len(info["types_seen"]) > 1:
            anomalies["mixed_entity_types_in_eid"] += 1
        w_idxs = sorted(info["word_indices"])
        is_contiguous = all(b == a + 1 for a, b in zip(w_idxs, w_idxs[1:]))
        if not is_contiguous:
            anomalies["non_contiguous_span"] += 1
        span_boxes = [boxes[i] for i in w_idxs]
        span_text = " ".join(words[i] for i in w_idxs)
        spans.append(
            {
                "entity_id": eid,
                "entity_type": info["entity_type"],
                "word_indices": w_idxs,
                "start_word": w_idxs[0],
                "end_word": w_idxs[-1],
                "is_contiguous": is_contiguous,
                "bbox": _union_box(span_boxes),
                "text": span_text,
            }
        )

    spans.sort(key=lambda s: (s["start_word"], s["end_word"], s["entity_id"]))
    return spans, dict(anomalies)


def _load_re_index(re_path: Path) -> tuple[
    dict[tuple[str, str], set[str]],
    dict[tuple[str, str], set[str]],
    set[tuple[str, str]],
    dict[str, set[str]],
]:
    ent_to_app_pos: dict[tuple[str, str], set[str]] = defaultdict(set)
    ent_to_app_neg: dict[tuple[str, str], set[str]] = defaultdict(set)
    ent_to_case_pos: set[tuple[str, str]] = set()
    case_applicants: dict[str, set[str]] = defaultdict(set)

    with re_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            cid = str(row["case_id"])
            eid = str(row["entity_id"])
            sk = str(row["subject_kind"])
            sid = str(row["subject_id"])
            target = int(row["target"])
            if sk == "APPLICANT":
                case_applicants[cid].add(sid)
                if target == 1:
                    ent_to_app_pos[(cid, eid)].add(sid)
                else:
                    ent_to_app_neg[(cid, eid)].add(sid)
            elif sk == "CASE" and target == 1:
                ent_to_case_pos.add((cid, eid))

    return ent_to_app_pos, ent_to_app_neg, ent_to_case_pos, case_applicants


def export_split(
    v3_dir: Path,
    out_dir: Path,
    split: str,
) -> dict[str, Any]:
    ser_path = v3_dir / f"{split}.jsonl"
    re_path = v3_dir / f"re_{split}.jsonl"
    out_path = out_dir / f"pointer_{split}.jsonl"

    ent_to_app_pos, ent_to_app_neg, ent_to_case_pos, case_applicants = _load_re_index(re_path)

    stats: Counter[str] = Counter()
    anomalies: Counter[str] = Counter()
    target_mode_counts: Counter[str] = Counter()
    attr_type_target_counts: dict[str, Counter[str]] = defaultdict(Counter)
    note_only_linked_to_app: list[dict[str, Any]] = []
    case_ids: set[str] = set()
    image_hashes: set[str] = set()
    passports: set[str] = set()

    with ser_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            page = json.loads(line)
            cid = str(page["case_id"])
            case_ids.add(cid)
            if page.get("image_sha256"):
                image_hashes.add(str(page["image_sha256"]))
            stats["pages"] += 1

            words = page["words"]
            boxes = page["boxes"]
            labels = page["labels"]
            segs = page.get("source_segments", [])
            sup_mask = page.get("supervision_mask")

            spans, page_anom = _extract_page_spans(words, boxes, labels, segs)
            for k, v in page_anom.items():
                anomalies[k] += v

            # Separate FULL_NAME person mentions vs attribute mentions
            person_mentions: list[dict[str, Any]] = []
            raw_attrs: list[dict[str, Any]] = []
            for sp in spans:
                if sp["entity_type"] == "PASSPORT_NUMBER":
                    norm_pp = "".join(ch for ch in sp["text"].upper() if ch.isalnum())
                    if len(norm_pp) >= 5:
                        passports.add(norm_pp)

                if sp["entity_type"] == "FULL_NAME":
                    pos_sids = sorted(ent_to_app_pos.get((cid, sp["entity_id"]), set()))
                    is_app = 1 if pos_sids else 0
                    person_mentions.append(
                        {
                            "mention_idx": len(person_mentions),
                            "entity_id": sp["entity_id"],
                            "word_indices": sp["word_indices"],
                            "start_word": sp["start_word"],
                            "end_word": sp["end_word"],
                            "bbox": sp["bbox"],
                            "text": sp["text"],
                            "is_applicant": is_app,
                            "subject_ids": pos_sids,
                        }
                    )
                    stats["person_mentions_total"] += 1
                    stats["person_applicant" if is_app else "person_non_applicant"] += 1
                else:
                    raw_attrs.append(sp)

            # Index on-page applicant subject_ids -> person_mention indices
            sid_to_pidxs: dict[str, list[int]] = defaultdict(list)
            for pm in person_mentions:
                for sid in pm["subject_ids"]:
                    sid_to_pidxs[sid].append(pm["mention_idx"])

            num_persons = len(person_mentions)
            shared_slot = num_persons
            none_slot = num_persons + 1
            total_case_apps = len(case_applicants.get(cid, set()))
            on_page_app_sids = set(sid_to_pidxs.keys())

            attr_mentions: list[dict[str, Any]] = []
            for sp in raw_attrs:
                etype = sp["entity_type"]
                eid = sp["entity_id"]
                pos_sids = ent_to_app_pos.get((cid, eid), set())

                if etype in NOTE_ONLY_ENTITY_TYPES:
                    stats["note_only_spans_excluded_from_pointer"] += 1
                    if pos_sids:
                        anomalies["note_only_linked_to_applicant"] += 1
                        note_only_linked_to_app.append(
                            {"case_id": cid, "entity_id": eid, "entity_type": etype, "text": sp["text"]}
                        )
                    continue

                if not pos_sids:
                    target_mode = "NONE"
                    positive_targets = [none_slot]
                elif len(pos_sids) == 1:
                    only_sid = next(iter(pos_sids))
                    pidxs = sid_to_pidxs.get(only_sid, [])
                    if pidxs:
                        target_mode = "PERSON"
                        positive_targets = sorted(pidxs)
                    elif total_case_apps == 1:
                        # Single-applicant case where name is on another page: SHARED_ALL maps 1-to-1 to that applicant.
                        target_mode = "SHARED_ALL"
                        positive_targets = [shared_slot]
                    else:
                        # Multi-applicant case and this owner's name does not appear on this page -> mask loss cleanly.
                        target_mode = "IGNORE"
                        positive_targets = []
                else:
                    # Multi-owner entity
                    if (total_case_apps >= 2 and len(pos_sids) == total_case_apps) or (
                        len(on_page_app_sids) >= 2 and on_page_app_sids.issubset(pos_sids)
                    ):
                        target_mode = "SHARED_ALL"
                        positive_targets = [shared_slot]
                    else:
                        pidxs = sorted({idx for sid in pos_sids for idx in sid_to_pidxs.get(sid, [])})
                        if pidxs:
                            target_mode = "MULTI_PERSON"
                            positive_targets = pidxs
                        else:
                            target_mode = "IGNORE"
                            positive_targets = []

                target_mode_counts[target_mode] += 1
                attr_type_target_counts[etype][target_mode] += 1
                stats["attr_mentions_total"] += 1

                attr_mentions.append(
                    {
                        "attr_idx": len(attr_mentions),
                        "entity_id": eid,
                        "entity_type": etype,
                        "word_indices": sp["word_indices"],
                        "start_word": sp["start_word"],
                        "end_word": sp["end_word"],
                        "bbox": sp["bbox"],
                        "text": sp["text"],
                        "target_mode": target_mode,
                        "positive_targets": positive_targets,
                        "owner_subject_ids": sorted(pos_sids),
                    }
                )

            # Validate all word indices & boxes
            for w_idx, b in enumerate(boxes):
                if len(b) != 4 or b[0] < 0 or b[1] < 0 or b[2] > 1000 or b[3] > 1000 or b[0] > b[2] or b[1] > b[3]:
                    anomalies["invalid_box"] += 1

            out_record = {
                "id": page["id"],
                "record_id": page["record_id"],
                "case_id": cid,
                "document_id": page["document_id"],
                "page_id": page["page_id"],
                "page_number": page["page_number"],
                "image_path": page["image_path"],
                "image_width": page["image_width"],
                "image_height": page["image_height"],
                "image_sha256": page.get("image_sha256"),
                "split_group": page.get("split_group", split),
                "annotation_quality": page.get("annotation_quality"),
                "human_individually_audited": page.get("human_individually_audited"),
                "words": words,
                "boxes": boxes,
                "labels": labels,
                "supervision_mask": sup_mask,
                "num_persons": num_persons,
                "shared_slot_index": shared_slot,
                "none_slot_index": none_slot,
                "person_mentions": person_mentions,
                "attr_mentions": attr_mentions,
            }
            fout.write(json.dumps(out_record, ensure_ascii=False) + "\n")

    return {
        "split": split,
        "cases": len(case_ids),
        "case_ids": sorted(case_ids),
        "image_hashes": image_hashes,
        "passports": passports,
        "stats": dict(stats),
        "target_modes": dict(target_mode_counts),
        "anomalies": dict(anomalies),
        "note_only_linked_to_app_samples": note_only_linked_to_app[:5],
        "attr_type_target_counts": {k: dict(v) for k, v in sorted(attr_type_target_counts.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export page-level 2D Pointer dataset from kie_grounded_v3.")
    parser.add_argument("--v3-dir", type=Path, default=Path("output/kie_grounded_v3"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/kie_pointer_v1"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Copy labels.json
    (args.out_dir / "labels.json").write_text(
        (args.v3_dir / "labels.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    split_reports: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        split_reports[split] = export_split(args.v3_dir, args.out_dir, split)

    # Cross-split leakage audit
    leakage = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        case_overlap = sorted(set(split_reports[a]["case_ids"]) & set(split_reports[b]["case_ids"]))
        img_overlap = sorted(split_reports[a]["image_hashes"] & split_reports[b]["image_hashes"])
        pp_overlap = sorted(split_reports[a]["passports"] & split_reports[b]["passports"])
        leakage[f"{a}_vs_{b}"] = {
            "case_overlap": len(case_overlap),
            "image_hash_overlap": len(img_overlap),
            "passport_overlap": len(pp_overlap),
            "passport_overlap_samples": pp_overlap[:5],
        }

    # Content fingerprint across exported pointer jsonl files
    h = hashlib.sha256()
    for split in ("train", "val", "test"):
        h.update((args.out_dir / f"pointer_{split}.jsonl").read_bytes())

    audit_report = {
        "dataset_version": "kie-pointer-v1-from-v3",
        "source_v3_dir": str(args.v3_dir),
        "dataset_fingerprint": h.hexdigest(),
        "note_only_excluded_types": sorted(NOTE_ONLY_ENTITY_TYPES),
        "cross_split_leakage": leakage,
        "splits": {
            split: {
                "cases": rep["cases"],
                "stats": rep["stats"],
                "target_modes": rep["target_modes"],
                "anomalies": rep["anomalies"],
                "note_only_linked_to_app_samples": rep["note_only_linked_to_app_samples"],
            }
            for split, rep in split_reports.items()
        },
    }
    (args.out_dir / "pointer_audit_report.json").write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(audit_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
