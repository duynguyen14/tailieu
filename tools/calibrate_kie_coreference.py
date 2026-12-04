"""Recalibrate a fixed experimental checkpoint on validation only; keep source intact."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from tools.kie_coreference_bundle import verify
from tools.kie_coreference_data import read_jsonl
from tools.kie_coreference_metrics import cluster_metrics, evaluate_pairs, select_threshold
from tools.train_kie_coreference import file_hash


def aligned_probabilities(rows, predictions):
    lookup = {r["id"]: r for r in predictions}
    if len(lookup) != len(predictions) or set(lookup) != {r["id"] for r in rows}:
        raise ValueError("Prediction IDs must match the frozen split exactly.")
    for row in rows:
        if any(row[k] != lookup[row["id"]][k] for k in
               ("target", "record_id", "left_entity_id", "right_entity_id")):
            raise ValueError("Prediction provenance disagrees with the frozen dataset.")
    return [lookup[r["id"]]["same_person_probability"] for r in rows]


def calibrate(trained_dir, dataset_dir, output_dir, minimum_precision):
    if output_dir.exists() or output_dir.resolve().is_relative_to(trained_dir.resolve()):
        raise FileExistsError("Calibration requires a NEW output separate from its source.")
    summary = json.loads((trained_dir / "training_summary.json").read_text(encoding="utf-8"))
    statistics = verify(dataset_dir)
    if statistics["dataset_fingerprint"] != summary["dataset_metadata"]["dataset_fingerprint"]:
        raise ValueError("Calibration dataset differs from training.")
    val_rows = read_jsonl(dataset_dir / "coref_val.jsonl")
    val_probs = aligned_probabilities(val_rows, read_jsonl(trained_dir / "coref_val_predictions.jsonl"))
    selected = select_threshold([r["target"] for r in val_rows], val_probs, minimum_precision)
    # Lock the operating point BEFORE loading held-out test predictions.
    threshold = selected["threshold"]
    results = {}
    for split in ("val", "test"):
        rows = val_rows if split == "val" else read_jsonl(dataset_dir / "coref_test.jsonl")
        probs = val_probs if split == "val" else aligned_probabilities(
            rows, read_jsonl(trained_dir / "coref_test_predictions.jsonl"))
        results[split] = {**summary["results"][split],
                          "coreference": evaluate_pairs(rows, probs, threshold),
                          "clusters": cluster_metrics(read_jsonl(dataset_dir / f"clusters_{split}.jsonl"), rows, probs, threshold)}
    config = json.loads((trained_dir / "config.json").read_text(encoding="utf-8"))
    previous_threshold = config["coref_threshold"]
    config["coref_threshold"] = threshold
    source_model_sha256 = file_hash(trained_dir / "model.pt")
    output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("model.pt", "training_history.json", "coref_val_predictions.jsonl", "coref_test_predictions.jsonl",
                 "re_val_predictions.jsonl", "re_test_predictions.jsonl"):
        shutil.copy2(trained_dir / name, output_dir / name)
    for name in ("encoder_config", "tokenizer"):
        shutil.copytree(trained_dir / name, output_dir / name)
    if file_hash(output_dir / "model.pt") != source_model_sha256:
        raise RuntimeError("Copied checkpoint checksum differs.")
    summary.update(results=results, threshold_selection=selected,
                   calibration={"source_output": str(trained_dir), "source_model_sha256": source_model_sha256,
                                "source_threshold": previous_threshold, "selected_on": "VALIDATION_ONLY",
                                "method": "ALL_OBSERVED_SCORES_WITH_TIED_BUCKETS",
                                "checkpoint_retrained": False, "checkpoint_selection_unchanged": True})
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"output": str(output_dir), "threshold_selection": selected, "results": results,
            "v2_unchanged": summary["v2_unchanged"], "deployed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trained-dir", "dataset-dir", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--minimum-precision", type=float, default=.98)
    args = parser.parse_args()
    print(json.dumps(calibrate(args.trained_dir, args.dataset_dir, args.output_dir, args.minimum_precision), indent=2))


if __name__ == "__main__":
    main()
