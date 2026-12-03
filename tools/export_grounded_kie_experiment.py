"""Export the frozen silver split, with explicit unknown masks, for SER and RE.

This is mechanical projection of authored annotations, never semantic labelling.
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

from tools.export_kie_ser_dataset import ExportToken, EntitySpan, normalized_bbox, segment_ocr_token
from tools.prepare_grounded_kie_training import payload_hash, supervision


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def project_page(record, page, view):
    """Project only unambiguous OCR character spans; unspecified words stay masked."""
    allowed = {e["entity_id"]: e for e in view["entities"]}
    owners = defaultdict(set)
    for entity in record["annotation"]["entities"]:
        for span in entity["ocr_spans"]:
            if span["page_id"] == page["page_id"]:
                for offset in range(span["start"], span["end"]):
                    owners[span["ocr_review_token_id"], offset].add(entity["entity_id"])
    collisions = {eid for ids in owners.values() if len(ids) > 1 for eid in ids}
    allowed = {eid: e for eid, e in allowed.items() if eid not in collisions}
    spans = defaultdict(list)
    for entity in allowed.values():
        for span in entity["ocr_spans"]:
            if span["page_id"] == page["page_id"]:
                spans[span["ocr_review_token_id"]].append(EntitySpan(
                    entity["entity_id"], entity["labels"][0], "", None,
                    span["ocr_review_token_id"], span["start"], span["end"]))
    words, boxes, labels, mask, refs = [], [], [], [], []
    previous = None
    for token in sorted(page["tokens"], key=lambda t: t["order"]):
        if not token["include_in_extraction"]:
            continue
        export_token = ExportToken(token["ocr_review_token_id"], token["order"], token["text"], tuple(token["bbox"]))
        for segment in segment_ocr_token(export_token, spans[export_token.id]):
            eid = segment.entity_id
            words.append(segment.text)
            boxes.append(normalized_bbox(segment.pixel_bbox, page["ocr_image"]["width"], page["ocr_image"]["height"]))
            labels.append(("I-" if eid == previous else "B-") + allowed[eid]["labels"][0] if eid else "O")
            mask.append(eid is not None)
            refs.append({"token_id": token["ocr_review_token_id"], "char_start": segment.char_start,
                         "char_end": segment.char_end, "entity_id": eid,
                         "source_token_bbox": token["bbox"]})
            previous = eid
    return {"id": record["record_id"] + ":" + page["page_id"], "record_id": record["record_id"],
            "case_id": record["source"]["case_id"], "document_id": record["source"]["document_id"],
            "page_id": page["page_id"], "page_number": page["page_number"],
            "image_path": "images/" + page["ocr_image"]["sha256"] + ".png",
            "image_sha256": page["ocr_image"]["sha256"],
            "image_width": page["ocr_image"]["width"], "image_height": page["ocr_image"]["height"],
            "words": words, "boxes": boxes, "labels": labels, "supervision_mask": mask,
            "source_segments": refs, "annotation_quality": "SILVER_ASSISTANT",
            "bbox_projection": "linear_character_fraction_of_source_ocr_token",
            "ocr_collision_entities_masked": sorted(collisions)}


def relation_features(record, relation):
    """Source geometry/context only, never relation decisions or normalized target values."""
    ann, text = record["annotation"], record["input"]["text"]
    entities = {e["entity_id"]: e for e in ann["entities"]}
    subjects = {s["subject_id"]: s for s in ann["subjects"]}
    pages = {p["page_id"]: p for p in record["input"]["pages"]}
    entity, subject = entities[relation["entity_id"]], subjects[relation["subject_id"]]
    anchors = [entities[eid] for eid in subject["anchor_entity_ids"]]
    start = entity["text_spans"][0]["start"]
    features = {"field=" + relation["field_key"]: 1.0, "subject=" + subject["kind"]: 1.0,
                "anchor_self": float(entity["entity_id"] in subject["anchor_entity_ids"]),
                "entity_fragments": math.log1p(len(entity["text_spans"])),
                "entity_length": math.log1p(sum(s["end"] - s["start"] for s in entity["text_spans"])),
                "applicants": math.log1p(sum(s["kind"] == "APPLICANT" for s in ann["subjects"]))}
    features.update({"label=" + label: 1.0 for label in entity["labels"]})
    distances = [(start - a["text_spans"][0]["start"]) for a in anchors]
    nearest = min(distances, key=abs) if distances else len(text)
    features["anchor_text_distance"] = math.log1p(abs(nearest)) / 10
    features["anchor_precedes"] = float(nearest >= 0)

    def geometry(e):
        result = []
        for span in e["ocr_spans"]:
            p = pages[span["page_id"]]
            token = next(t for t in p["tokens"] if t["ocr_review_token_id"] == span["ocr_review_token_id"])
            x1,y1,x2,y2 = token["bbox"]
            result.append((p["case_page_order"], (x1+x2)/2/p["ocr_image"]["width"],
                           (y1+y2)/2/p["ocr_image"]["height"]))
        return result

    eg = geometry(entity)
    ag = [g for a in anchors for g in geometry(a)]
    pairs = [(e[0]-a[0],e[1]-a[1],e[2]-a[2]) for e in eg for a in ag]
    delta = min(pairs, key=lambda d: 3*abs(d[0])+abs(d[1])+abs(d[2])) if pairs else (20.,0.,0.)
    for name, value in zip(("page_delta", "x_delta", "y_delta"), delta):
        features[name] = float(value)
    features["same_page"] = float(bool(pairs) and delta[0] == 0)
    features["same_row"] = float(bool(pairs) and delta[0] == 0 and abs(delta[2]) < .025)
    # Hashed local source context is a feature, not an inferred label. Replacing
    # digits reduces memorization of passport/date values across training rows.
    context = re.sub(r"\d", "#", text[max(0,start-100):start+120].casefold())
    for word in re.findall(r"\w+", context):
        bucket = int(hashlib.sha256(word.encode()).hexdigest()[:8],16) % 128
        key = f"context_{bucket}"
        features[key] = features.get(key,0.) + .1
    return features


def export_dataset(prepared: Path, storage: Path, output: Path):
    records = read_jsonl(prepared / "records.jsonl")
    manifest = {r["record_id"]: r for r in read_jsonl(prepared / "split_manifest.jsonl")}
    if set(manifest) != {r["record_id"] for r in records}:
        raise ValueError("Frozen split and records differ.")
    removed = {r["record_id"]: r["excluded_source_spans"] for r in read_jsonl(prepared / "review_queue.jsonl")}
    group_splits = {}
    for item in manifest.values():
        group = item["split_group"]
        if group in group_splits and group_splits[group] != item["split"]:
            raise ValueError("Frozen split leaks a case group.")
        group_splits[group] = item["split"]
    split_names = {"train_candidate":"train", "validation_candidate":"val", "test_candidate":"test"}
    pages_by_split, rels_by_split = defaultdict(list), defaultdict(list)
    image_sources = {}
    for record in records:
        rid = record["record_id"]
        split = split_names[manifest[rid]["split"]]
        view = supervision(record, removed.get(rid, []))
        for page in record["input"]["pages"]:
            row = project_page(record,page,view)
            row["split_group"] = manifest[rid]["split_group"]
            if row["words"]:
                pages_by_split[split].append(row)
                source = (storage / page["ocr_image"]["path"]).resolve()
                if not source.is_relative_to(storage.resolve()):
                    raise ValueError("Image path leaves annotation storage.")
                if hashlib.sha256(source.read_bytes()).hexdigest() != row["image_sha256"]:
                    raise ValueError("Frozen image hash mismatch.")
                image_sources[row["image_path"]] = source
        for rel in view["relations"]:
            feats = relation_features(record,rel)
            rels_by_split[split].append({"id":rid+":"+rel["relation_id"], "record_id":rid,
                "case_id":record["source"]["case_id"], "document_id":record["source"]["document_id"],
                "split_group":manifest[rid]["split_group"], "subject_id":rel["subject_id"],
                "entity_id":rel["entity_id"], "field_key":rel["field_key"], "decision":rel["decision"],
                "target":int(rel["decision"] == "LINK"), "features":feats,
                "subject_kind":"APPLICANT" if rel["field_key"].startswith("applicant.") else "CASE",
                "multi_applicant":feats["applicants"]>math.log1p(1), "cross_page":not bool(feats["same_page"]),
                "annotation_quality":"SILVER_ASSISTANT", "candidate_scope":"EXPLICIT_ANNOTATED_EDGES_ONLY"})
    types = sorted({label[2:] for rows in pages_by_split.values() for r in rows for label,m in zip(r["labels"],r["supervision_mask"]) if m})
    bio = ["O"] + [prefix + label for label in types for prefix in ("B-","I-")]
    stats = {"dataset_version":"kie-grounded-silver-masked-v1", "annotation_quality":"SILVER_ASSISTANT",
             "dataset_fingerprint":payload_hash({"records":records,"split_manifest":list(manifest.values())}),
             "human_gold":False, "ser_evaluation_scope":"ANNOTATED_REGIONS_ONLY_NOT_END_TO_END",
             "re_evaluation_scope":"ORACLE_ENTITIES_AND_ANCHORS_EXPLICIT_EDGES_ONLY",
             "unlabelled_token_policy":"IGNORE_LOSS_NOT_O", "unlisted_relation_policy":"UNKNOWN_NOT_NO_LINK",
             "pages":{s:len(rows) for s,rows in pages_by_split.items()},
             "cases":dict(Counter(split_names[r["split"]] for r in manifest.values())),
             "relations":{s:len(rows) for s,rows in rels_by_split.items()},
             "supervised_words":{s:sum(sum(r["supervision_mask"]) for r in rows) for s,rows in pages_by_split.items()},
             "total_words":{s:sum(len(r["words"]) for r in rows) for s,rows in pages_by_split.items()},
             "image_bytes":sum(p.stat().st_size for p in image_sources.values()),
             "images":len(image_sources)}
    output.mkdir(parents=True,exist_ok=False)
    (output/'images').mkdir()
    for rel, source in image_sources.items():
        shutil.copyfile(source,output/rel)
    for split in ("train","val","test"):
        for name, rows in [(split,pages_by_split[split]),('re_'+split,rels_by_split[split])]:
            (output/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (output/'labels.json').write_text(json.dumps({'bio_labels':bio},indent=2),encoding='utf-8')
    (output/'dataset_statistics.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    (output/'split_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in manifest.values()),encoding='utf-8')
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared-dir',type=Path,required=True)
    p.add_argument('--storage-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(export_dataset(a.prepared_dir,a.storage_dir,a.output_dir),indent=2))


if __name__ == '__main__':main()
