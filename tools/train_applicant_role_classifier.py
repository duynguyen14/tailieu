"""Train a lightweight XLM-RoBERTa Applicant Role Classifier (APPLICANT=1 vs NON_APPLICANT=0).

Classifies each FULL_NAME or PASSPORT_NUMBER mention using its surrounding note context
and relative page/vertical position — cleanly filtering out signatories, hosts, and predecessors
before identity clustering and RE.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from tools.train_grounded_kie_re import binary_metrics, choose_threshold, read_rows


class RoleDataset(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        r = self.rows[idx]
        return {
            "header": r["header_text"],
            "context": r["context_text"],
            "target": float(r["target"]),
        }


def eval_subset(rows: list[dict], probs: list[float], threshold: float) -> dict:
    preds = [int(p >= threshold) for p in probs]
    targets = [int(r["target"]) for r in rows]
    res = {"overall": binary_metrics(targets, preds)}
    for et in ("FULL_NAME", "PASSPORT_NUMBER"):
        ids = [i for i, r in enumerate(rows) if r["entity_type"] == et]
        if ids:
            res[et] = binary_metrics([targets[i] for i in ids], [preds[i] for i in ids])
    ha_ids = [i for i, r in enumerate(rows) if r.get("human_individually_audited")]
    if ha_ids:
        res["human_audited_only"] = binary_metrics(
            [targets[i] for i in ha_ids], [preds[i] for i in ha_ids]
        )
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-name", type=str, default="xlm-roberta-base")
    p.add_argument("--max-length", type=int, default=192)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--bf16", action="store_true")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = {s: read_rows(a.dataset_dir / f"role_{s}.jsonl") for s in ("train", "val", "test")}
    tokenizer = AutoTokenizer.from_pretrained(a.model_name)

    def collate(batch: list[dict]) -> dict:
        enc = tokenizer(
            [b["header"] for b in batch],
            [b["context"] for b in batch],
            truncation=True,
            max_length=a.max_length,
            padding=True,
            return_tensors="pt",
        )
        enc["target"] = torch.tensor([b["target"] for b in batch], dtype=torch.float32)
        return enc

    loaders = {
        "train": DataLoader(RoleDataset(data["train"]), batch_size=a.batch_size, shuffle=True, collate_fn=collate),
        "val": DataLoader(RoleDataset(data["val"]), batch_size=64, shuffle=False, collate_fn=collate),
        "test": DataLoader(RoleDataset(data["test"]), batch_size=64, shuffle=False, collate_fn=collate),
    }

    model = AutoModelForSequenceClassification.from_pretrained(a.model_name, num_labels=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total_steps = len(loaders["train"]) * a.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    pos = sum(int(r["target"]) for r in data["train"])
    neg = len(data["train"]) - pos
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(neg / max(pos, 1), dtype=torch.float32, device=device)
    )
    amp_dtype = torch.bfloat16 if (a.bf16 and torch.cuda.is_available()) else torch.float32

    def predict(split: str) -> list[float]:
        model.eval()
        out = []
        with torch.no_grad():
            for b in loaders[split]:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype == torch.bfloat16):
                    logits = model(
                        input_ids=b["input_ids"].to(device),
                        attention_mask=b["attention_mask"].to(device),
                    ).logits.squeeze(-1)
                out.extend(logits.float().sigmoid().cpu().tolist())
        return out

    a.output_dir.mkdir(parents=True, exist_ok=True)
    best_state = None
    best_f1 = -1.0
    best_epoch = 0
    best_thr = 0.5
    history = []
    started = time.perf_counter()

    for epoch in range(1, a.epochs + 1):
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for b in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype == torch.bfloat16):
                logits = model(
                    input_ids=b["input_ids"].to(device),
                    attention_mask=b["attention_mask"].to(device),
                ).logits.squeeze(-1)
                loss = loss_fn(logits, b["target"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            bs = len(b["target"])
            loss_sum += float(loss.detach()) * bs
            n_seen += bs

        val_probs = predict("val")
        val_targets = [int(r["target"]) for r in data["val"]]
        thr = choose_threshold(val_targets, val_probs)
        val_m = binary_metrics(val_targets, [int(p >= thr) for p in val_probs])
        item = {"epoch": epoch, "train_loss": loss_sum / max(n_seen, 1), "threshold": thr, "validation": val_m}
        history.append(item)
        print(json.dumps(item), flush=True)
        if val_m["f1"] > best_f1 + 1e-6:
            best_f1 = val_m["f1"]
            best_epoch = epoch
            best_thr = thr
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_probs = predict("val")
    test_probs = predict("test")
    val_res = eval_subset(data["val"], val_probs, best_thr)
    test_res = eval_subset(data["test"], test_probs, best_thr)

    best_dir = a.output_dir / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)
    (a.output_dir / "role_config.json").write_text(
        json.dumps(
            {
                "architecture": "xlm_roberta_applicant_role_v1",
                "model_name": a.model_name,
                "max_length": a.max_length,
                "threshold": best_thr,
                "best_epoch": best_epoch,
                "seed": a.seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    summary = {
        "architecture": "xlm_roberta_applicant_role_v1",
        "best_epoch": best_epoch,
        "threshold": best_thr,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "validation": val_res,
        "test": test_res,
    }
    (a.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
