"""Train an experimental shared-encoder RE+coreference extension from RE v2.

No model download or deployment. All assets local, fresh output required, v2
files hashed before/after, RE rehearsal and held-out v2 comparisons included.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

from tools.kie_coreference_bundle import verify
from tools.kie_coreference_data import COREF_GEOM_KEYS, SPLITS, digest, read_jsonl, write_jsonl
from tools.kie_coreference_metrics import (
    binary_metrics, cluster_metrics, evaluate_pairs, select_threshold,
)


def file_hash(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            result.update(block)
    return result.hexdigest()


def validate_data(dataset_dir, re_dataset_dir):
    statistics = verify(dataset_dir)
    coref = {s: read_jsonl(dataset_dir / f"coref_{s}.jsonl") for s in SPLITS}
    relation = {s: read_jsonl(re_dataset_dir / f"re_{s}.jsonl") for s in SPLITS}
    clusters = {s: read_jsonl(dataset_dir / f"clusters_{s}.jsonl") for s in SPLITS}
    manifest = read_jsonl(dataset_dir / "split_manifest.jsonl")
    from tools.kie_coreference_data import SPLIT_NAMES, validate_split_groups
    validate_split_groups(manifest)
    memberships = {x["record_id"]:
                   (SPLIT_NAMES[x["split"]], x["split_group"], x["case_id"], x["document_id"])
                   for x in manifest}
    groups = {}
    for split in SPLITS:
        if set(r["target"] for r in coref[split]) != {0, 1} or not relation[split]:
            raise ValueError("Nonempty splits with both coreference classes are required.")
        seen = set()
        for row in coref[split] + relation[split]:
            if memberships.get(row["record_id"]) != (split, row["split_group"], row["case_id"], row["document_id"]):
                raise ValueError("RE/coreference record or frozen split mismatch.")
            group = row["split_group"]
            if group in groups and groups[group] != split:
                raise ValueError("Cross-split leakage.")
            groups[group] = split
            if row["target"] not in (0, 1):
                raise ValueError("Expected binary explicit targets.")
        for row in coref[split]:
            key = row["record_id"], *sorted((row["left_entity_id"], row["right_entity_id"]))
            if key in seen or row["left_entity_id"] == row["right_entity_id"]:
                raise ValueError("Duplicate or self coreference pair.")
            seen.add(key)
            if row["decision"] != ("SAME_PERSON" if row["target"] else "DIFFERENT_PERSON"):
                raise ValueError("Coreference target inconsistent with decision.")
            if set(row["features"]) != set(COREF_GEOM_KEYS):
                raise ValueError("Unexpected coreference features; do not include owner labels.")
        for row in relation[split]:
            if row["decision"] != ("LINK" if row["target"] else "NO_LINK"):
                raise ValueError("RE target inconsistent with explicit decision.")
        # Explicit pair targets must agree with the cluster ground truth.
        by_record = {c["record_id"]: {eid: cluster["subject_id"] for cluster in c["clusters"]
                                    for eid in cluster["mention_ids"]} for c in clusters[split]}
        for row in coref[split]:
            owners = by_record[row["record_id"]]
            if int(owners[row["left_entity_id"]] == owners[row["right_entity_id"]]) != row["target"]:
                raise ValueError("Pair target disagrees with cluster ground truth.")
    return statistics, coref, relation, clusters


def make_model(v2_dir, encoder_config, coref_dim):
    import torch
    from torch import nn
    from transformers import AutoConfig, AutoModel
    cfg = json.loads((v2_dir / "config.json").read_text())
    if cfg["architecture"] != "transformer_layout_re_v2":
        raise ValueError("Expected the existing RE v2 Transformer checkpoint.")
    class JointModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(encoder_config, local_files_only=True))
            hidden = self.encoder.config.hidden_size
            def projection(dim):
                return nn.Sequential(nn.Linear(dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(.15))
            def head():
                return nn.Sequential(nn.Dropout(.15), nn.Linear(hidden+64, 128), nn.GELU(),
                                     nn.Dropout(.15), nn.Linear(128, 1))
            # Names intentionally match v2 exactly for strict warm-start validation.
            self.geom_proj = projection(len(cfg["geom_keys"]))
            self.classifier = head()
            self.coref_proj = projection(coref_dim)
            self.coref_classifier = head()

        def forward(self, input_ids, attention_mask, geom, task):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (out.last_hidden_state*mask).sum(1)/mask.sum(1).clamp(min=1e-6)
            return self.head_forward(pooled, geom, task)

        def head_forward(self, pooled, geom, task):
            logits = pooled.new_zeros(len(pooled))
            for index, projection, head, dim in ((0, self.coref_proj, self.coref_classifier, coref_dim),
                                               (1, self.geom_proj, self.classifier, len(cfg["geom_keys"]))):
                ids = task == index
                if ids.any():
                    logits[ids] = head(torch.cat((pooled[ids], projection(geom[ids, :dim])), dim=1)).squeeze(-1).to(logits.dtype)
            return logits
    model = JointModel()
    state = torch.load(v2_dir / "model.pt", map_location="cpu", weights_only=True)
    expected = {k for k in model.state_dict() if not k.startswith(("coref_proj.", "coref_classifier."))}
    if set(state) != expected:
        raise ValueError("v2 state keys do not exactly match encoder and RE heads.")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith(("coref_proj.", "coref_classifier.")) for k in missing):
        raise ValueError("Incomplete RE v2 warm start.")
    return model, cfg


def train(args):
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    statistics, coref, relation, clusters = validate_data(args.dataset_dir, args.re_dataset_dir)
    if args.output_dir.exists():
        raise FileExistsError("A NEW output directory is required; no existing model is overwritten.")
    for source in (args.v2_model_dir, args.re_dataset_dir, args.dataset_dir):
        if args.output_dir.resolve().is_relative_to(source.resolve()):
            raise ValueError("Output must be separate from all input assets.")
    hashes = {str(p): file_hash(p) for p in args.v2_model_dir.rglob("*") if p.is_file()}
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback.")
    model, cfg = make_model(args.v2_model_dir, str(args.encoder_config), len(COREF_GEOM_KEYS))
    tokenizer = AutoTokenizer.from_pretrained(args.v2_model_dir / "tokenizer", local_files_only=True)
    train_geometry = np.array([[row["features"][key] for key in COREF_GEOM_KEYS] for row in coref["train"]], dtype=np.float32)
    cmean, cstd = train_geometry.mean(0), train_geometry.std(0)
    cstd[cstd < 1e-5] = 1
    padded_dim = max(len(cfg["geom_keys"]), len(COREF_GEOM_KEYS))
    prepared = {}
    for task, data in ((0, coref), (1, relation)):
        keys = COREF_GEOM_KEYS if task == 0 else cfg["geom_keys"]
        mean = cmean if task == 0 else np.array(cfg["geom_mean"], dtype=np.float32)
        std = cstd if task == 0 else np.array(cfg["geom_std"], dtype=np.float32)
        for split, rows in data.items():
            enc = tokenizer([r["header_text"] for r in rows], [r["context_text"] for r in rows],
                            truncation=True, max_length=args.max_length if task == 0 else cfg["max_length"],
                            padding=False)
            normalized = (np.array([[r["features"].get(k, 0) for k in keys] for r in rows], dtype=np.float32)-mean)/std
            items = []
            for i, row in enumerate(rows):
                geometry = np.zeros(padded_dim, dtype=np.float32); geometry[:len(keys)] = normalized[i]
                items.append({"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
                              "geom": geometry, "target": row["target"], "task": task,
                              "weight": 1.0})
            prepared[task, split] = items

    def collate(items):
        enc = tokenizer.pad([{k: item[k] for k in ("input_ids", "attention_mask")} for item in items],
                            padding=True, return_tensors="pt")
        enc["geom"] = torch.tensor(np.stack([x["geom"] for x in items]), dtype=torch.float32)
        enc["task"] = torch.tensor([x["task"] for x in items], dtype=torch.long)
        enc["target"] = torch.tensor([x["target"] for x in items], dtype=torch.float32)
        enc["weight"] = torch.tensor([x["weight"] for x in items], dtype=torch.float32)
        return enc

    def loader(items, shuffle=False):
        return DataLoader(items, batch_size=args.batch_size if shuffle else args.eval_batch_size,
                          shuffle=shuffle, collate_fn=collate, num_workers=0)

    model.to(device)
    if args.freeze_encoder:
        for param in model.encoder.parameters():
            param.requires_grad_(False)
        # Exact v2 preservation experiment: train ONLY the new heads.
        for module in (model.geom_proj, model.classifier):
            for param in module.parameters():
                param.requires_grad_(False)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": args.lr},
        {"params": [p for name, p in model.named_parameters() if not name.startswith("encoder.") and p.requires_grad], "lr": args.head_lr}],
        weight_decay=.01)
    # Normalize tasks AND dossier contribution; a long name list must not dominate.
    train_items = []
    for task in (0, 1):
        rows = (coref if task == 0 else relation)["train"]
        sizes = Counter(r["record_id"] for r in rows)
        raw = [1/sizes[r["record_id"]] for r in rows]
        norm = len(raw)/sum(raw)
        balance = (len(prepared[0, "train"])+len(prepared[1, "train"]))/max(1, 2*len(raw))
        for item, value in zip(prepared[task, "train"], raw, strict=True):
            item["weight"] = value*norm*balance
        if not args.freeze_encoder or task == 0:
            train_items.extend(prepared[task, "train"])
    train_loader = loader(train_items, True)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(.1*len(train_loader)*args.epochs), len(train_loader)*args.epochs)
    class_weights = []
    for task, data in ((0, coref), (1, relation)):
        positives = sum(r["target"] for r in data["train"])
        class_weights.append((len(data["train"])-positives)/positives)
    pos_weights = torch.tensor(class_weights, device=device)
    amp = args.bf16 and device.type == "cuda"
    if amp and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 requested but unsupported on selected GPU.")

    def predict(task, split):
        model.eval(); probs = []
        with torch.inference_mode():
            for batch in loader(prepared[task, split]):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    logits = model(**{k: batch[k].to(device) for k in ("input_ids", "attention_mask", "geom", "task")})
                probs.extend(logits.float().sigmoid().cpu().tolist())
        return probs

    args.output_dir.mkdir(parents=True, exist_ok=False)
    model.encoder.config.save_pretrained(args.output_dir / "encoder_config")
    tokenizer.save_pretrained(args.output_dir / "tokenizer")
    started = time.perf_counter()
    print(json.dumps({"stage": "baseline_v2", "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                      "coref_pairs": {s: len(coref[s]) for s in SPLITS}, "re_edges": {s: len(relation[s]) for s in SPLITS}}), flush=True)
    baseline_probs = predict(1, "val")
    baseline_val = binary_metrics([r["target"] for r in relation["val"]], [int(p >= cfg["threshold"]) for p in baseline_probs])
    baseline_test_probs = predict(1, "test")
    baseline_test = binary_metrics([r["target"] for r in relation["test"]], [int(p >= cfg["threshold"]) for p in baseline_test_probs])
    best_score, best_epoch, best_selection, best_passed = -1., 0, None, False
    history = []
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    for epoch in range(1, args.epochs+1):
        model.train()
        if args.freeze_encoder:
            model.encoder.eval(); model.geom_proj.eval(); model.classifier.eval()
        loss_sum = 0.
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(**{k: batch[k] for k in ("input_ids", "attention_mask", "geom", "task")})
                weights = batch["weight"] * torch.where(batch["target"] == 1, pos_weights[batch["task"]], 1.)
                loss = (loss_fn(logits.float(), batch["target"])*weights).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step(); scheduler.step(); loss_sum += float(loss.detach())*len(logits)
            if step % args.log_steps == 0:
                print(json.dumps({"epoch": epoch, "step": step, "steps": len(train_loader),
                                  "loss": float(loss.detach()), "elapsed_s": time.perf_counter()-started}), flush=True)
        val_probs = predict(0, "val")
        selected = select_threshold([r["target"] for r in coref["val"]], val_probs, args.minimum_precision)
        threshold = selected["threshold"]
        re_probs = predict(1, "val")
        re_val = binary_metrics([r["target"] for r in relation["val"]], [int(p >= cfg["threshold"]) for p in re_probs])
        cluster_val = cluster_metrics(clusters["val"], coref["val"], val_probs, threshold)
        passed = re_val["f1"] >= baseline_val["f1"]-args.max_re_f1_drop
        score = cluster_val["b3_f1"] + .1*selected["validation"]["f1"]
        item = {"epoch": epoch, "train_loss": loss_sum/len(train_items), "coreference": selected,
                "clusters": cluster_val, "re_validation": re_val, "re_retention_passed": passed,
                "elapsed_s": time.perf_counter()-started}
        history.append(item); print(json.dumps(item), flush=True)
        previous_rank = (best_passed, bool(best_selection and best_selection["precision_requirement_met"]), best_score)
        if (passed, selected["precision_requirement_met"], score) > previous_rank:
            best_score, best_epoch, best_selection, best_passed = score, epoch, selected, passed
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, args.output_dir / "model.pt")
        (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if epoch-best_epoch >= args.patience:
            break
    model.load_state_dict(torch.load(args.output_dir / "model.pt", map_location=device, weights_only=True), strict=True)
    results = {}
    for split in ("val", "test"):
        probabilities = predict(0, split)
        re_probs = predict(1, split)
        results[split] = {"coreference": evaluate_pairs(coref[split], probabilities, best_selection["threshold"]),
                          "clusters": cluster_metrics(clusters[split], coref[split], probabilities, best_selection["threshold"]),
                          "relation": binary_metrics([r["target"] for r in relation[split]], [int(p >= cfg["threshold"]) for p in re_probs])}
        write_jsonl(args.output_dir / f"coref_{split}_predictions.jsonl", [
            {k: r[k] for k in ("id", "record_id", "left_entity_id", "right_entity_id", "target", "cross_page", "different_name_text")}
            | {"same_person_probability": p} for r, p in zip(coref[split], probabilities, strict=True)])
        write_jsonl(args.output_dir / f"re_{split}_predictions.jsonl", [
            {"id": r["id"], "target": r["target"], "link_probability": p}
            for r, p in zip(relation[split], re_probs, strict=True)])
    unchanged = all(file_hash(Path(p)) == h for p, h in hashes.items())
    if not unchanged:
        raise RuntimeError("v2 source checksum changed during training.")
    new_cfg = {"architecture": "transformer_layout_re_coref_v3_experimental", "re_config": cfg,
               "encoder_config": "encoder_config", "coref_geom_keys": list(COREF_GEOM_KEYS),
               "coref_geom_mean": cmean.tolist(), "coref_geom_std": cstd.tolist(),
               "coref_max_length": args.max_length, "coref_threshold": best_selection["threshold"],
               "seed": args.seed, "coref_cluster_policy": "COMPLETE_LINK_ALL_CROSS_PAIRS_REQUIRED",
               "role_head": None, "deployed": False}
    (args.output_dir / "config.json").write_text(json.dumps(new_cfg, indent=2), encoding="utf-8")
    summary = {"architecture": new_cfg["architecture"], "best_epoch": best_epoch,
               "epochs_run": len(history), "v2_unchanged": unchanged, "v2_file_sha256": hashes,
               "freeze_encoder": args.freeze_encoder, "threshold_selection": best_selection,
               "baseline_v2": {"validation": baseline_val, "test": baseline_test},
               "results": results, "dataset_metadata": statistics,
               "training_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "re_validation_retention_passed": best_passed,
               "test_re_f1_delta": results["test"]["relation"]["f1"]-baseline_test["f1"],
               "elapsed_seconds": time.perf_counter()-started,
               "scope": "ORACLE_LINKED_NAME_MENTIONS_AND_ORACLE_RE_ANCHORS_NOT_END_TO_END",
               "not_trained": ["applicant_role", "shared_group_scope", "unlinked_name_identity"],
               "deployed": False}
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-dir", "re-dataset-dir", "v2-model-dir", "encoder-config", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--minimum-precision", type=float, default=.98)
    parser.add_argument("--max-re-f1-drop", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log-steps", type=int, default=50)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--freeze-encoder", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.eval_batch_size, args.log_steps) < 1:
        parser.error("Epochs, patience, batch sizes and log steps must be positive.")
    train(args)


if __name__ == "__main__":
    main()
