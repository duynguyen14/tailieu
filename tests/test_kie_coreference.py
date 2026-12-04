"""Small unit fixtures only; these are never exported as training documents."""
import copy
import json
import zipfile

import pytest

from tools.export_kie_coreference import export_dataset, export_record
from tools.kie_coreference_bundle import pack, unpack, verify
from tools.kie_coreference_data import mention, pair_input, validate_split_groups
from tools.kie_coreference_metrics import clusters_from_scores, cluster_metrics, select_threshold
from tools.train_kie_coreference import validate_data
from tools.calibrate_kie_coreference import calibrate


def fixture_record(suffix="train", status="PROPOSED"):
    text = "Alice Smith\nSmith\nBob Smith\nUnknown"
    tokens, entities, start = [], [], 0
    for index, name in enumerate(text.splitlines()):
        eid = f"e{index}"
        tokens.append({"ocr_review_token_id": eid, "text": name,
                       "bbox": [0, index*20, 80, index*20+15], "include_in_extraction": True})
        entities.append({"entity_id": eid, "labels": ["FULL_NAME"],
                         "text_spans": [{"start": start, "end": start+len(name), "text": name}],
                         "ocr_spans": [{"page_id": "page", "ocr_review_token_id": eid,
                                        "start": 0, "end": len(name), "text": name}]})
        start += len(name)+1
    record = {"record_id": suffix, "source": {"case_id": suffix, "document_id": suffix},
              "input": {"text": text, "pages": [{"page_id": "page", "case_page_order": 1,
                        "ocr_image": {"width": 100, "height": 100}, "tokens": tokens}]},
              "annotation": {"status": status, "entities": entities,
                             "subjects": [{"subject_id": sid, "kind": "APPLICANT",
                                           "identity_status": "CONFIRMED"} for sid in ("p1", "p2")],
                             "relations": [{"entity_id": f"e{i}", "subject_id": sid,
                                            "field_key": "applicant.full_name", "decision": "LINK",
                                            "review_status": "VERIFIED" if status == "APPROVED" else "PROPOSED"}
                                           for i, sid in ((0, "p1"), (1, "p1"), (2, "p2"))]}}
    detail = {"record": record, "status": status, "revision_id": suffix+"rev"}
    # A corrected frozen record has a different original base ID: it must still
    # join using record_id, exactly like the existing v2 exporter.
    frozen = {"record_id": suffix, "base_record_id": "original-"+suffix,
              "case_id": suffix, "document_id": suffix, "split_group": suffix, "split": suffix}
    return detail, frozen


def test_explicit_membership_not_name_similarity_and_unknown_not_negative():
    detail, frozen = fixture_record()
    rows, cluster = export_record(detail, frozen)
    assert len(rows) == 3
    assert sum(r["target"] for r in rows) == 1
    assert cluster["unknown_mention_ids"] == ["e3"]
    assert all("e3" not in (r["left_entity_id"], r["right_entity_id"]) for r in rows)
    assert rows[0]["record_id"] == "train"
    assert rows[0]["decision"] == "SAME_PERSON"
    # Sharing a surname is explicitly negative for Bob vs Alice in this fixture.
    assert rows[-1]["target"] == 0


def test_heldout_requires_approved_verified_links():
    detail, frozen = fixture_record("val")
    with pytest.raises(ValueError, match="approved"):
        export_record(detail, frozen)
    detail, frozen = fixture_record("val", "APPROVED")
    detail["record"]["annotation"]["relations"][1]["review_status"] = "PROPOSED"
    rows, clusters = export_record(detail, frozen)
    assert len(rows) == 1
    assert "e1" in clusters["unknown_mention_ids"]


def test_ambiguous_and_conflicting_names_are_not_used():
    detail, frozen = fixture_record()
    edge = detail["record"]["annotation"]["relations"][0]
    detail["record"]["annotation"]["relations"].append({**edge, "subject_id": "p2"})
    rows, clusters = export_record(detail, frozen)
    assert "e0" in clusters["unknown_mention_ids"]
    assert len(rows) == 1


def test_input_cannot_see_gold_subject_membership():
    detail, frozen = fixture_record()
    record = detail["record"]
    a, b = (mention(record, e) for e in record["annotation"]["entities"][:2])
    baseline = pair_input(a, b)
    record["annotation"]["subjects"] = []
    record["annotation"]["relations"] = []
    a2, b2 = (mention(record, e) for e in record["annotation"]["entities"][:2])
    assert pair_input(a2, b2) == baseline
    assert "subject_id" not in baseline["features"]


def test_stale_offsets_are_not_silently_repaired():
    detail, frozen = fixture_record()
    detail["record"]["annotation"]["entities"][0]["text_spans"][0]["text"] = "different"
    rows, clusters = export_record(detail, frozen)
    assert len(rows) == 1
    assert len(clusters["skipped_mentions"]) == 1


def test_no_connected_component_bridge_overmerge():
    scores = {("a", "b"): .99, ("b", "c"): .98, ("a", "c"): .1}
    result = clusters_from_scores(["a", "b", "c"], scores, .9)
    assert {frozenset(c) for c in result} == {frozenset(("a", "b")), frozenset(("c",))}
    assert clusters_from_scores(["a", "b"], {}, .9) == [["a"], ["b"]]


def test_threshold_and_oracle_cluster_metrics():
    selected = select_threshold([1, 1, 0, 0], [.99, .8, .85, .1], .98)
    assert selected["precision_requirement_met"]
    assert selected["validation"]["precision"] == 1
    assert selected["validation"]["recall"] == .5
    detail, frozen = fixture_record()
    rows, cluster = export_record(detail, frozen)
    metrics = cluster_metrics([cluster], rows, [float(r["target"]) for r in rows], .5)
    assert metrics["b3_f1"] == 1
    assert metrics["exact_cluster_documents"] == 1
    assert metrics["gold_clusters"] == metrics["predicted_clusters"] == 2


def test_threshold_preserves_near_one_operating_points_and_ties():
    selected = select_threshold([1, 1, 0, 0], [.9999999, .999999, .99999, .9], .98)
    assert selected["threshold"] == .999999
    assert selected["validation"]["recall"] == 1
    assert selected["validation"]["precision"] == 1
    tied = select_threshold([1, 0], [1., 1.], .98)
    assert not tied["precision_requirement_met"]
    assert tied["validation"]["precision"] == .5
    with pytest.raises(ValueError):
        select_threshold([1], [float("nan")])


def test_export_bundle_integrity_and_no_overwrite(tmp_path):
    manifest, details = [], {}
    for split in ("train", "val", "test"):
        detail, frozen = fixture_record(split, "PROPOSED" if split == "train" else "APPROVED")
        manifest.append(frozen); details[split] = detail
    dataset = tmp_path / "data"
    stats = export_dataset(manifest, details, dataset)
    assert stats["pairs"]["train"]["same_person"] == 1
    assert verify(dataset) == stats
    with pytest.raises(FileExistsError):
        export_dataset(manifest, details, dataset)
    archive = tmp_path / "data.zip"
    pack(dataset, archive)
    unpack(archive, tmp_path / "restored")
    assert verify(tmp_path / "restored") == stats
    (dataset / "coref_train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Checksum"):
        verify(dataset)


def test_rehearsal_split_mismatch_rejected(tmp_path):
    manifest, details = [], {}
    for split in ("train", "val", "test"):
        details[split], frozen = fixture_record(split, "PROPOSED" if split == "train" else "APPROVED")
        manifest.append(frozen)
        row = {"record_id": split, "case_id": split, "document_id": split,
               "split_group": "WRONG", "decision": "LINK", "target": 1}
        (tmp_path / f"re_{split}.jsonl").write_text(json.dumps(row)+"\n")
    export_dataset(manifest, details, tmp_path / "data")
    with pytest.raises(ValueError, match="split mismatch"):
        validate_data(tmp_path / "data", tmp_path)


def test_split_leakage_and_zip_path_traversal_rejected(tmp_path):
    _, first = fixture_record("train")
    _, second = fixture_record("test")
    second["split_group"] = first["split_group"]
    with pytest.raises(ValueError, match="leakage"):
        validate_split_groups([first, second])
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../outside.txt", "no")
    with pytest.raises(ValueError):
        unpack(archive, tmp_path / "restore")
    assert not (tmp_path / "restore").exists()


def test_calibration_does_not_select_on_test_or_modify_source(tmp_path):
    manifest, details = [], {}
    for split in ("train", "val", "test"):
        details[split], frozen = fixture_record(split, "PROPOSED" if split == "train" else "APPROVED")
        manifest.append(frozen)
    dataset, trained = tmp_path / "dataset", tmp_path / "trained"
    stats = export_dataset(manifest, details, dataset)
    trained.mkdir()
    (trained / "model.pt").write_bytes(b"unit-fixture-checkpoint")
    (trained / "config.json").write_text(json.dumps({"coref_threshold": .5}))
    (trained / "training_history.json").write_text("[]")
    for directory in ("encoder_config", "tokenizer"):
        (trained / directory).mkdir(); (trained / directory / "config.json").write_text("{}")
    summary = {"dataset_metadata": stats, "results": {"val": {}, "test": {}}, "v2_unchanged": True}
    (trained / "training_summary.json").write_text(json.dumps(summary))
    for split in ("val", "test"):
        rows = [json.loads(line) for line in (dataset / f"coref_{split}.jsonl").read_text().splitlines()]
        preds = [{**r, "same_person_probability": .999999 if r["target"] else .99999} for r in rows]
        (trained / f"coref_{split}_predictions.jsonl").write_text("\n".join(json.dumps(r) for r in preds))
        (trained / f"re_{split}_predictions.jsonl").write_text("")
    first = calibrate(trained, dataset, tmp_path / "cal1", .98)
    path = trained / "coref_test_predictions.jsonl"
    preds = [json.loads(line) for line in path.read_text().splitlines()]
    for p in preds:
        p["same_person_probability"] = 1-p["same_person_probability"]
    path.write_text("\n".join(json.dumps(r) for r in preds))
    second = calibrate(trained, dataset, tmp_path / "cal2", .98)
    assert first["threshold_selection"] == second["threshold_selection"]
    assert first["threshold_selection"]["threshold"] == .999999
    assert json.loads((trained / "config.json").read_text())["coref_threshold"] == .5
    assert (trained / "model.pt").read_bytes() == (tmp_path / "cal1/model.pt").read_bytes()
