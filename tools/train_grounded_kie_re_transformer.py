"""Train a Transformer + Layout-Geometry RE model on explicit LINK/NO_LINK edges.

Fuses a pretrained multilingual Transformer (encoding marked [ANCHOR] / [ENTITY] text
windows from the diplomatic note) with standardized geometric/layout features
(page_delta, x_delta, y_delta, same_page, same_row, anchor distance, field/label).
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
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from tools.train_grounded_kie_re import binary_metrics, choose_threshold, read_rows

GEOM_KEYS = (
    "anchor_self",
    "entity_fragments",
    "entity_length",
    "applicants",
    "anchor_text_distance",
    "anchor_precedes",
    "page_delta",
    "x_delta",
    "y_delta",
    "same_page",
    "same_row",
)


class RePairDataset(Dataset):
    def __init__(self, rows: list[dict], geom_x: np.ndarray, weights: np.ndarray):
        self.rows = rows
        self.geom_x = geom_x
        self.weights = weights

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        r = self.rows[idx]
        return {
            "header": r["header_text"],
            "context": r["context_text"],
            "geom": self.geom_x[idx],
            "target": float(r["target"]),
            "weight": float(self.weights[idx]),
        }


class TransformerLayoutRE(nn.Module):
    def __init__(self, model_path: str, geom_dim: int, dropout: float = 0.15):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_path)
        self.encoder = AutoModel.from_pretrained(model_path, config=self.config)
        hidden = self.config.hidden_size
        self.geom_proj = nn.Sequential(
            nn.Linear(geom_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden + 64, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, input_ids, attention_mask, geom):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Masked mean pooling over token representations (robust across RoBERTa/DeBERTa/XLM-R)
        mask_f = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
        g = self.geom_proj(geom)
        logits = self.classifier(torch.cat([pooled, g], dim=-1)).squeeze(-1)
        return logits


def extract_geom_features(data: dict[str, list[dict]]) -> tuple[list[str], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    # Use core layout geometry + non-hashed structural keys (field=*, subject=*, label=*)
    keys = sorted(
        {
            k
            for row in data["train"]
            for k in row["features"]
            if k in GEOM_KEYS or k.startswith(("field=", "subject=", "label="))
        }
    )
    arrays = {
        s: np.array([[r["features"].get(k, 0.0) for k in keys] for r in rows], dtype=np.float32)
        for s, rows in data.items()
    }
    mean = arrays["train"].mean(axis=0)
    std = arrays["train"].std(axis=0)
    std[std < 1e-5] = 1.0
    normed = {s: (v - mean) / std for s, v in arrays.items()}
    return keys, normed, mean, std


def evaluate_split(rows: list[dict], probs: list[float], threshold: float) -> dict:
    preds = [int(p >= threshold) for p in probs]
    targets = [int(r["target"]) for r in rows]
    result = {
        "overall": binary_metrics(targets, preds),
        "always_link_baseline": binary_metrics(targets, [1] * len(rows)),
        "by_field": {},
    }
    for field in sorted({r["field_key"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r["field_key"] == field]
        result["by_field"][field] = binary_metrics(
            [targets[i] for i in ids], [preds[i] for i in ids]
        )
    for name, predicate in [
        ("applicant_edges", lambda r: r["subject_kind"] == "APPLICANT"),
        (
            "multi_applicant_edges",
            lambda r: r["subject_kind"] == "APPLICANT" and r["multi_applicant"],
        ),
        (
            "cross_page_applicant_edges",
            lambda r: r["subject_kind"] == "APPLICANT" and r["cross_page"],
        ),
        (
            "human_audited_only",
            lambda r: bool(r.get("human_individually_audited")),
        ),
    ]:
        ids = [i for i, r in enumerate(rows) if predicate(r)]
        if ids:
            result[name] = binary_metrics([targets[i] for i in ids], [preds[i] for i in ids])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-name", type=str, default="xlm-roberta-base")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head-lr", type=float, default=2e-4)
    p.add_argument("--cross-page-weight", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--bf16", action="store_true")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = {s: read_rows(a.dataset_dir / f"re_{s}.jsonl") for s in ("train", "val", "test")}
    if not all(data.values()):
        raise ValueError("All explicit-edge splits must be non-empty.")

    # Leak check
    owners = {}
    for split, rows in data.items():
        for row in rows:
            if row["decision"] not in ("LINK", "NO_LINK") or row["target"] != int(
                row["decision"] == "LINK"
            ):
                raise ValueError("RE only accepts explicit consistent decisions.")
            group = row["split_group"]
            if group in owners and owners[group] != split:
                raise ValueError("RE group leakage.")
            owners[group] = split

    geom_keys, geom_x, mean, std = extract_geom_features(data)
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
        enc["geom"] = torch.tensor(np.stack([b["geom"] for b in batch]), dtype=torch.float32)
        enc["target"] = torch.tensor([b["target"] for b in batch], dtype=torch.float32)
        enc["weight"] = torch.tensor([b["weight"] for b in batch], dtype=torch.float32)
        return enc

    train_weights = np.array(
        [a.cross_page_weight if r.get("cross_page") else 1.0 for r in data["train"]],
        dtype=np.float32,
    )
    loaders = {
        "train": DataLoader(
            RePairDataset(data["train"], geom_x["train"], train_weights),
            batch_size=a.batch_size,
            shuffle=True,
            collate_fn=collate,
            num_workers=2,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            RePairDataset(data["val"], geom_x["val"], np.ones(len(data["val"]), dtype=np.float32)),
            batch_size=a.eval_batch_size,
            shuffle=False,
            collate_fn=collate,
            num_workers=2,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            RePairDataset(
                data["test"], geom_x["test"], np.ones(len(data["test"]), dtype=np.float32)
            ),
            batch_size=a.eval_batch_size,
            shuffle=False,
            collate_fn=collate,
            num_workers=2,
            pin_memory=torch.cuda.is_available(),
        ),
    }

    model = TransformerLayoutRE(a.model_name, geom_dim=len(geom_keys)).to(device)
    encoder_params = list(model.encoder.parameters())
    head_params = list(model.geom_proj.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": a.lr, "weight_decay": 0.01},
            {"params": head_params, "lr": a.head_lr, "weight_decay": 0.01},
        ]
    )
    total_steps = len(loaders["train"]) * a.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    positives = sum(int(r["target"]) for r in data["train"])
    negatives = len(data["train"]) - positives
    pos_weight = torch.tensor(negatives / max(positives, 1), dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    amp_dtype = torch.bfloat16 if (a.bf16 and torch.cuda.is_available()) else torch.float32

    def predict(split: str) -> list[float]:
        model.eval()
        probs = []
        with torch.no_grad():
            for batch in loaders[split]:
                with torch.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=amp_dtype == torch.bfloat16
                ):
                    logits = model(
                        batch["input_ids"].to(device),
                        batch["attention_mask"].to(device),
                        batch["geom"].to(device),
                    )
                probs.extend(logits.float().sigmoid().cpu().tolist())
        return probs

    a.output_dir.mkdir(parents=True, exist_ok=True)
    best_state = None
    best_score = -1.0
    best_epoch = 0
    best_threshold = 0.5
    history = []
    started = time.perf_counter()

    for epoch in range(1, a.epochs + 1):
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for batch in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_dtype == torch.bfloat16
            ):
                logits = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["geom"].to(device),
                )
                per_item = loss_fn(logits, batch["target"].to(device))
                loss = (per_item * batch["weight"].to(device)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            bs = len(batch["target"])
            loss_sum += float(loss.detach()) * bs
            n_seen += bs

        val_probs = predict("val")
        val_targets = [int(r["target"]) for r in data["val"]]
        thr = choose_threshold(val_targets, val_probs)
        val_metrics = binary_metrics(val_targets, [int(p >= thr) for p in val_probs])
        val_full = evaluate_split(data["val"], val_probs, thr)
        cross_f1 = val_full.get("cross_page_applicant_edges", {}).get("f1", 0.0)
        item = {
            "epoch": epoch,
            "train_loss": loss_sum / max(n_seen, 1),
            "threshold": thr,
            "validation": val_metrics,
            "val_cross_page_f1": cross_f1,
        }
        history.append(item)
        print(json.dumps(item), flush=True)
        if val_metrics["f1"] > best_score + 1e-6:
            best_score = val_metrics["f1"]
            best_epoch = epoch
            best_threshold = thr
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_probs = predict("val")
    test_probs = predict("test")
    val_res = evaluate_split(data["val"], val_probs, best_threshold)
    test_res = evaluate_split(data["test"], test_probs, best_threshold)

    with (a.output_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row, prob in zip(data["test"], test_probs, strict=True):
            pred = int(prob >= best_threshold)
            out_row = {
                k: v
                for k, v in row.items()
                if k not in ("features", "header_text", "context_text")
            }
            out_row["link_probability"] = prob
            out_row["prediction"] = pred
            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    torch.save(best_state, a.output_dir / "model.pt")
    tokenizer.save_pretrained(a.output_dir / "tokenizer")
    config = {
        "architecture": "transformer_layout_re_v2",
        "model_name": a.model_name,
        "max_length": a.max_length,
        "geom_keys": geom_keys,
        "geom_mean": mean.tolist(),
        "geom_std": std.tolist(),
        "threshold": best_threshold,
        "cross_page_weight": a.cross_page_weight,
        "seed": a.seed,
    }
    (a.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary = {
        "architecture": "transformer_layout_re_v2",
        "model_name": a.model_name,
        "best_epoch": best_epoch,
        "epochs_run": a.epochs,
        "threshold": best_threshold,
        "counts": {s: len(r) for s, r in data.items()},
        "geom_features": len(geom_keys),
        "elapsed_seconds": time.perf_counter() - started,
        "dataset_metadata": json.loads((a.dataset_dir / "dataset_statistics.json").read_text()),
        "validation": val_res,
        "test": test_res,
    }
    (a.output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (a.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
