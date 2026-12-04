"""Source-only mention pair representation; annotation owners are never features."""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from difflib import SequenceMatcher


COREF_GEOM_KEYS = (
    "same_page", "page_distance", "x_distance", "y_distance", "text_distance",
    "name_exact", "name_similarity", "name_token_overlap", "length_ratio",
)
SPLITS = ("train", "val", "test")
SPLIT_NAMES = {"train_candidate": "train", "validation_candidate": "val",
               "test_candidate": "test", **{s: s for s in SPLITS}}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def name_key(text):
    # This is an INPUT feature only, never used to assign a training target.
    return " ".join("".join(c if c.isalnum() else " " for c in
                            unicodedata.normalize("NFKC", text).casefold()).split())


def mention(record, entity):
    """Validate frozen source offsets and project a physical FULL_NAME mention."""
    text = record["input"]["text"]
    spans = sorted(entity["text_spans"], key=lambda s: s["start"])
    if not spans or entity["labels"] != ["FULL_NAME"]:
        raise ValueError("Expected a grounded FULL_NAME mention.")
    for span in spans:
        if not 0 <= span["start"] < span["end"] <= len(text):
            raise ValueError("Name offsets outside source text.")
        if text[span["start"]:span["end"]] != span["text"]:
            raise ValueError("Name offsets do not match frozen source text.")
    start, end = spans[0]["start"], spans[-1]["end"]
    if end - start > 600:
        raise ValueError("Discontinuous name spans require explicit review.")
    pages = {p["page_id"]: p for p in record["input"]["pages"]}
    source_positions = []
    for span in entity["ocr_spans"]:
        page = pages[span["page_id"]]
        token = next(t for t in page["tokens"]
                     if t["ocr_review_token_id"] == span["ocr_review_token_id"])
        if (not 0 <= span["start"] < span["end"] <= len(token["text"])
                or token["text"][span["start"]:span["end"]] != span["text"]):
            raise ValueError("OCR mention offsets do not match frozen token.")
        if not token["include_in_extraction"]:
            raise ValueError("Name belongs to an excluded OCR token.")
        width, height = page["ocr_image"]["width"], page["ocr_image"]["height"]
        x1, y1, x2, y2 = token["bbox"]
        if width <= 0 or height <= 0 or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Name bbox outside source image.")
        source_positions.append({"page_id": page["page_id"],
                                 "page_order": page["case_page_order"],
                                 "x": (x1 + x2) / (2 * width),
                                 "y": (y1 + y2) / (2 * height)})
    if not source_positions:
        raise ValueError("Missing grounded OCR position.")
    context = (text[max(0, start - 160):start] + " [MENTION] " + text[start:end]
               + " [/MENTION] " + text[end:min(len(text), end + 160)])
    return {"entity_id": entity["entity_id"], "text": " ".join(s["text"] for s in spans),
            "text_spans": spans, "ocr_spans": entity["ocr_spans"],
            "positions": source_positions, "context": " ".join(context.split()),
            "offset": start}


def pair_input(left, right):
    """No subject ID, gold owner/role, target value or applicant count is read here."""
    a, b = name_key(left["text"]), name_key(right["text"])
    at, bt = set(a.split()), set(b.split())
    pa, pb = min(((x, y) for x in left["positions"] for y in right["positions"]),
                 key=lambda xy: (abs(xy[0]["page_order"] - xy[1]["page_order"]),
                                 abs(xy[0]["y"] - xy[1]["y"])))
    same_page = pa["page_id"] == pb["page_id"]
    features = {
        "same_page": float(same_page),
        "page_distance": math.log1p(abs(pa["page_order"] - pb["page_order"])),
        "x_distance": abs(pa["x"] - pb["x"]), "y_distance": abs(pa["y"] - pb["y"]),
        "text_distance": math.log1p(abs(left["offset"] - right["offset"])),
        "name_exact": float(a == b), "name_similarity": SequenceMatcher(None, a, b).ratio(),
        "name_token_overlap": len(at & bt) / max(1, len(at | bt)),
        "length_ratio": min(len(a), len(b)) / max(1, len(a), len(b)),
    }
    return {"header_text": f"NAME_A: {left['text']} | CONTEXT_A: {left['context']}",
            "context_text": f"NAME_B: {right['text']} | CONTEXT_B: {right['context']}",
            "features": features, "cross_page": not same_page,
            "different_name_text": a != b}


def validate_split_groups(manifest):
    owners, records, cases, documents = {}, {}, {}, {}
    for item in manifest:
        split = SPLIT_NAMES[item["split"]]
        rid = item["record_id"]
        if rid in records:
            raise ValueError("Duplicate manifest base record.")
        records[rid] = split
        for value in (item["split_group"],):
            if value in owners and owners[value] != split:
                raise ValueError("Frozen split group leakage.")
            owners[value] = split
        for key, storage in (("case_id", cases), ("document_id", documents)):
            if value := item.get(key):
                if value in storage and storage[value] != split:
                    raise ValueError(f"Frozen {key} leakage.")
                storage[value] = split
    return records
