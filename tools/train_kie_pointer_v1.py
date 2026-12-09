from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, AutoProcessor, LayoutLMv3Model, LayoutLMv3ForTokenClassification


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _norm_box(box: list[int]) -> list[float]:
    x0, y0, x1, y1 = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in box]
    w = max(0.0, x1 - x0)
    h = max(0.0, y1 - y0)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    return [x0, y0, x1, y1, w, h, cx, cy]


def compute_pairwise_geo_features(
    attr_boxes: list[list[int]],
    person_boxes: list[list[int]],
    attr_starts: list[int],
    person_starts: list[int],
    num_words: int,
    person_role_probs: torch.Tensor,  # [P]
    device: torch.device,
) -> torch.Tensor:
    """Compute [A, P, 12] 2D geometric + reading-order + role features."""
    A = len(attr_boxes)
    P = len(person_boxes)
    if A == 0 or P == 0:
        return torch.zeros((A, P, 12), dtype=torch.float32, device=device)

    ab = torch.tensor([_norm_box(b) for b in attr_boxes], dtype=torch.float32, device=device)  # [A, 8]
    pb = torch.tensor([_norm_box(b) for b in person_boxes], dtype=torch.float32, device=device)  # [P, 8]

    ax0, ay0, ax1, ay1, aw, ah, acx, acy = [ab[:, i].unsqueeze(1) for i in range(8)]  # [A, 1]
    px0, py0, px1, py1, pw, ph, pcx, pcy = [pb[:, i].unsqueeze(0) for i in range(8)]  # [1, P]

    dx = acx - pcx
    dy = acy - pcy
    adx = dx.abs()
    ady = dy.abs()
    dist = torch.sqrt(dx * dx + dy * dy + 1e-8)

    y_inter = (torch.minimum(ay1, py1) - torch.maximum(ay0, py0)).clamp(min=0.0)
    y_min_h = torch.minimum(ah, ph).clamp(min=1e-4)
    same_row_iou = (y_inter / y_min_h).clamp(max=1.0)

    x_inter = (torch.minimum(ax1, px1) - torch.maximum(ax0, px0)).clamp(min=0.0)
    x_min_w = torch.minimum(aw, pw).clamp(min=1e-4)
    same_col_iou = (x_inter / x_min_w).clamp(max=1.0)

    a_below_p = (acy > pcy).float()
    a_right_of_p = (acx > pcx).float()

    denom = float(max(num_words, 1))
    a_st = torch.tensor(attr_starts, dtype=torch.float32, device=device).unsqueeze(1)
    p_st = torch.tensor(person_starts, dtype=torch.float32, device=device).unsqueeze(0)
    wdist = (a_st - p_st) / denom
    awdist = wdist.abs()

    rprob = person_role_probs.detach().unsqueeze(0).expand(A, P)

    feats = torch.stack(
        [dx, dy, adx, ady, same_row_iou, same_col_iou, dist, a_below_p, a_right_of_p, wdist, awdist, rprob],
        dim=-1,
    )  # [A, P, 12]
    return feats


class JointLayoutLMv3PointerModel(nn.Module):
    """Single-pass LayoutLMv3 model with 3 heads:
    1. SER BIO token classification head
    2. FULL_NAME Applicant Role head (binary)
    3. 2D Geometric + Biaffine Pointer head over [P person mentions, SHARED_ALL, NONE]
    """

    def __init__(
        self,
        backbone: LayoutLMv3Model,
        ser_classifier: nn.Module,
        num_entity_types: int,
        span_dim: int = 384,
        proj_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.ser_dropout = nn.Dropout(dropout)
        self.ser_classifier = ser_classifier
        hidden_size = backbone.config.hidden_size

        self.type_emb = nn.Embedding(num_entity_types, 64)
        self.box_mlp = nn.Sequential(
            nn.Linear(8, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        self.span_proj = nn.Sequential(
            nn.Linear(hidden_size + 64 + 64, span_dim),
            nn.LayerNorm(span_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Role head for FULL_NAME spans
        self.role_head = nn.Sequential(
            nn.Linear(span_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

        # Biaffine / Dot-product semantic pointer
        self.attr_q = nn.Linear(span_dim, proj_dim)
        self.person_k = nn.Linear(span_dim, proj_dim)
        self.scale = 1.0 / math.sqrt(proj_dim)

        # Explicit 2D geometric pairwise scorer
        self.geo_mlp = nn.Sequential(
            nn.Linear(12, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        # Special slot scorers: SHARED_ALL and NONE
        self.shared_k = nn.Parameter(torch.randn(proj_dim) * 0.02)
        self.none_k = nn.Parameter(torch.randn(proj_dim) * 0.02)
        self.shared_bias_mlp = nn.Sequential(
            nn.Linear(span_dim + 3, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self.none_bias_mlp = nn.Sequential(
            nn.Linear(span_dim + 3, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode_page_windows(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        bbox: torch.Tensor,
        pixel_values: torch.Tensor,
        word_ids_list: list[list[int | None]],
        num_words: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run LayoutLMv3 over 1..W windows of a page.
        Returns:
          - ser_logits: [W, L, num_bio_labels]
          - word_hidden: [num_words, hidden_size] (mean-pooled first-subword hidden per word across windows)
        """
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            bbox=bbox,
            pixel_values=pixel_values,
        )
        seq_len = input_ids.size(1)
        seq_out = outputs.last_hidden_state[:, :seq_len, :]  # [W, L, H] (exclude visual patch tokens)
        ser_logits = self.ser_classifier(self.ser_dropout(seq_out))

        hidden_size = seq_out.size(-1)
        device = seq_out.device
        word_sum = torch.zeros((num_words, hidden_size), dtype=seq_out.dtype, device=device)
        word_cnt = torch.zeros((num_words, 1), dtype=seq_out.dtype, device=device)

        for w_idx, wids in enumerate(word_ids_list):
            prev_wid = None
            tok_positions = []
            target_wids = []
            for t_idx, wid in enumerate(wids):
                if wid is None:
                    prev_wid = None
                    continue
                if wid != prev_wid and 0 <= wid < num_words:
                    tok_positions.append(t_idx)
                    target_wids.append(wid)
                prev_wid = wid
            if tok_positions:
                pos_t = torch.tensor(tok_positions, dtype=torch.long, device=device)
                wid_t = torch.tensor(target_wids, dtype=torch.long, device=device)
                vecs = seq_out[w_idx].index_select(0, pos_t)
                word_sum.index_add_(0, wid_t, vecs)
                ones = torch.ones((len(target_wids), 1), dtype=seq_out.dtype, device=device)
                word_cnt.index_add_(0, wid_t, ones)

        word_hidden = word_sum / word_cnt.clamp(min=1.0)
        return ser_logits, word_hidden

    def _encode_spans(
        self,
        word_hidden: torch.Tensor,
        spans: list[dict[str, Any]],
        type_to_id: dict[str, int],
    ) -> torch.Tensor:
        device = word_hidden.device
        dtype = word_hidden.dtype
        if not spans:
            return torch.zeros((0, self.span_proj[0].out_features), dtype=dtype, device=device)

        pooled = []
        type_ids = []
        box_feats = []
        num_words = word_hidden.size(0)
        for sp in spans:
            widxs = [i for i in sp["word_indices"] if 0 <= i < num_words]
            if not widxs:
                pooled.append(torch.zeros((word_hidden.size(-1),), dtype=dtype, device=device))
            else:
                idx_t = torch.tensor(widxs, dtype=torch.long, device=device)
                pooled.append(word_hidden.index_select(0, idx_t).mean(dim=0))
            type_ids.append(type_to_id.get(sp["entity_type"], 0))
            box_feats.append(_norm_box(sp["bbox"]))

        h_span = torch.stack(pooled, dim=0)  # [N, H]
        t_emb = self.type_emb(torch.tensor(type_ids, dtype=torch.long, device=device)).to(dtype)
        b_emb = self.box_mlp(torch.tensor(box_feats, dtype=dtype, device=device))
        return self.span_proj(torch.cat([h_span, t_emb, b_emb], dim=-1))

    def score_page_relations(
        self,
        word_hidden: torch.Tensor,
        person_mentions: list[dict[str, Any]],
        attr_mentions: list[dict[str, Any]],
        type_to_id: dict[str, int],
        num_words: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Role logits [P] and Pointer logits [A, P + 2] for one page."""
        device = word_hidden.device
        dtype = word_hidden.dtype
        P = len(person_mentions)
        A = len(attr_mentions)

        # Ensure person_mentions have entity_type = FULL_NAME
        p_spans = [{**pm, "entity_type": "FULL_NAME"} for pm in person_mentions]
        z_p = self._encode_spans(word_hidden, p_spans, type_to_id)  # [P, D]
        z_a = self._encode_spans(word_hidden, attr_mentions, type_to_id)  # [A, D]

        role_logits = self.role_head(z_p).squeeze(-1) if P > 0 else torch.zeros((0,), dtype=dtype, device=device)
        role_probs = torch.sigmoid(role_logits.float()) if P > 0 else torch.zeros((0,), dtype=torch.float32, device=device)

        if A == 0:
            return role_logits, torch.zeros((0, P + 2), dtype=dtype, device=device)

        q_a = self.attr_q(z_a)  # [A, proj]

        # Page-level context features for SHARED_ALL and NONE
        page_ctx = torch.tensor(
            [min(P / 10.0, 2.0), 1.0 if P >= 2 else 0.0, 1.0 if P == 0 else 0.0],
            dtype=dtype,
            device=device,
        ).unsqueeze(0).expand(A, 3)
        za_ctx = torch.cat([z_a, page_ctx], dim=-1)

        s_shared = (q_a @ self.shared_k.to(dtype)) * self.scale + self.shared_bias_mlp(za_ctx).squeeze(-1)  # [A]
        s_none = (q_a @ self.none_k.to(dtype)) * self.scale + self.none_bias_mlp(za_ctx).squeeze(-1)  # [A]

        if P > 0:
            k_p = self.person_k(z_p)  # [P, proj]
            s_sem = (q_a @ k_p.transpose(0, 1)) * self.scale  # [A, P]
            geo_feats = compute_pairwise_geo_features(
                attr_boxes=[a["bbox"] for a in attr_mentions],
                person_boxes=[p["bbox"] for p in person_mentions],
                attr_starts=[a["start_word"] for a in attr_mentions],
                person_starts=[p["start_word"] for p in person_mentions],
                num_words=num_words,
                person_role_probs=role_probs,
                device=device,
            ).to(dtype)
            s_geo = self.geo_mlp(geo_feats).squeeze(-1)  # [A, P]
            s_person = s_sem + s_geo  # [A, P]
            ptr_logits = torch.cat([s_person, s_shared.unsqueeze(1), s_none.unsqueeze(1)], dim=1)  # [A, P+2]
        else:
            ptr_logits = torch.stack([s_shared, s_none], dim=1)  # [A, 2]

        return role_logits, ptr_logits


def multi_positive_cross_entropy(logits: torch.Tensor, pos_indices_list: list[list[int]]) -> torch.Tensor:
    """Multi-positive log-softmax loss over rows with >= 1 positive target."""
    losses = []
    for row_idx, pos_idxs in enumerate(pos_indices_list):
        if not pos_idxs:
            continue
        row = logits[row_idx].float()
        log_denom = torch.logsumexp(row, dim=-1)
        pos_t = torch.tensor(pos_idxs, dtype=torch.long, device=row.device)
        log_num = torch.logsumexp(row.index_select(0, pos_t), dim=-1)
        losses.append(log_denom - log_num)
    if not losses:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    return torch.stack(losses).mean()


def extract_bio_spans(labels: list[str]) -> set[tuple[int, int, str]]:
    spans: set[tuple[int, int, str]] = set()
    cur_type: str | None = None
    cur_start = -1
    for i, lab in enumerate(labels):
        if lab.startswith("B-"):
            if cur_type is not None:
                spans.add((cur_start, i - 1, cur_type))
            cur_type = lab[2:]
            cur_start = i
        elif lab.startswith("I-"):
            etype = lab[2:]
            if cur_type == etype:
                continue
            if cur_type is not None:
                spans.add((cur_start, i - 1, cur_type))
            cur_type = etype
            cur_start = i
        else:
            if cur_type is not None:
                spans.add((cur_start, i - 1, cur_type))
            cur_type = None
            cur_start = -1
    if cur_type is not None:
        spans.add((cur_start, len(labels) - 1, cur_type))
    return spans


def resolve_image_path(raw_path: str, images_dir: Path) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    cand = images_dir / p.name
    if cand.exists():
        return cand
    raise FileNotFoundError(f"Image not found: {raw_path} (tried {cand})")


def prepare_page_inputs(
    record: dict[str, Any],
    processor: Any,
    images_dir: Path,
    label_to_id: dict[str, int],
    max_length: int = 512,
    stride: int = 128,
) -> dict[str, Any]:
    img_path = resolve_image_path(record["image_path"], images_dir)
    image = Image.open(img_path).convert("RGB")
    words = record["words"]
    boxes = [[max(0, min(1000, int(v))) for v in b] for b in record["boxes"]]
    labels = record["labels"]
    sup_mask = record.get("supervision_mask")
    if sup_mask is None:
        sup_mask = [True] * len(words)

    enc = processor(
        image,
        words,
        boxes=boxes,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        padding="max_length",
        return_tensors="pt",
    )

    num_windows = enc["input_ids"].size(0)
    word_ids_list: list[list[int | None]] = []
    ser_label_ids = torch.full((num_windows, enc["input_ids"].size(1)), -100, dtype=torch.long)
    seen_words: set[int] = set()

    for w_idx in range(num_windows):
        wids = enc.word_ids(batch_index=w_idx)
        word_ids_list.append(wids)
        prev_wid = None
        for t_idx, wid in enumerate(wids):
            if wid is None:
                prev_wid = None
                continue
            if wid != prev_wid and wid not in seen_words and 0 <= wid < len(words):
                seen_words.add(wid)
                if sup_mask[wid]:
                    ser_label_ids[w_idx, t_idx] = label_to_id.get(labels[wid], 0)
            prev_wid = wid

    pv = enc["pixel_values"]
    if isinstance(pv, list):
        pv = torch.stack([torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in pv], dim=0)
    else:
        pv = torch.as_tensor(pv, dtype=torch.float32)

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "bbox": enc["bbox"],
        "pixel_values": pv,
        "word_ids_list": word_ids_list,
        "ser_label_ids": ser_label_ids,
        "num_words": len(words),
        "record": record,
    }


@torch.no_grad()
def evaluate_split(
    model: JointLayoutLMv3PointerModel,
    prepared_pages: list[dict[str, Any]],
    id_to_label: dict[int, str],
    type_to_id: dict[str, int],
    device: torch.device,
    use_bf16: bool,
) -> dict[str, Any]:
    model.eval()
    ser_tp = ser_fp = ser_fn = 0
    role_tp = role_fp = role_fn = 0
    ptr_correct = ptr_total = 0
    mode_correct: Counter[str] = Counter()
    mode_total: Counter[str] = Counter()
    shared_tp = shared_fp = shared_fn = 0
    none_tp = none_fp = none_fn = 0
    person_tp = person_fp = person_fn = 0

    for item in prepared_pages:
        rec = item["record"]
        input_ids = item["input_ids"].to(device)
        attention_mask = item["attention_mask"].to(device)
        bbox = item["bbox"].to(device)
        pixel_values = item["pixel_values"].to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            ser_logits, word_hidden = model.encode_page_windows(
                input_ids, attention_mask, bbox, pixel_values, item["word_ids_list"], item["num_words"]
            )
            role_logits, ptr_logits = model.score_page_relations(
                word_hidden, rec["person_mentions"], rec["attr_mentions"], type_to_id, item["num_words"]
            )

        # 1. SER word-level predictions (full page)
        pred_word_labels = ["O"] * item["num_words"]
        seen = set()
        preds_cpu = ser_logits.argmax(dim=-1).cpu().tolist()
        for w_idx, wids in enumerate(item["word_ids_list"]):
            prev_wid = None
            for t_idx, wid in enumerate(wids):
                if wid is None:
                    prev_wid = None
                    continue
                if wid != prev_wid and wid not in seen and 0 <= wid < item["num_words"]:
                    seen.add(wid)
                    pred_word_labels[wid] = id_to_label[preds_cpu[w_idx][t_idx]]
                prev_wid = wid

        gold_spans = extract_bio_spans(rec["labels"])
        pred_spans = extract_bio_spans(pred_word_labels)
        ser_tp += len(gold_spans & pred_spans)
        ser_fp += len(pred_spans - gold_spans)
        ser_fn += len(gold_spans - pred_spans)

        # 2. Role metrics
        if rec["person_mentions"]:
            r_preds = (torch.sigmoid(role_logits.float()) >= 0.5).cpu().tolist()
            for pm, rp in zip(rec["person_mentions"], r_preds):
                g = int(pm["is_applicant"])
                p = int(rp)
                if g == 1 and p == 1:
                    role_tp += 1
                elif g == 0 and p == 1:
                    role_fp += 1
                elif g == 1 and p == 0:
                    role_fn += 1

        # 3. Pointer metrics
        if rec["attr_mentions"]:
            P = len(rec["person_mentions"])
            shared_slot = P
            none_slot = P + 1
            p_preds = ptr_logits.float().argmax(dim=-1).cpu().tolist()
            for attr, pred_slot in zip(rec["attr_mentions"], p_preds):
                mode = attr["target_mode"]
                pos = attr["positive_targets"]
                if mode == "IGNORE" or not pos:
                    continue
                ptr_total += 1
                mode_total[mode] += 1
                hit = pred_slot in pos
                if hit:
                    ptr_correct += 1
                    mode_correct[mode] += 1

                # Bucket F1s
                g_shared = shared_slot in pos
                p_shared = pred_slot == shared_slot
                if g_shared and p_shared: shared_tp += 1
                elif not g_shared and p_shared: shared_fp += 1
                elif g_shared and not p_shared: shared_fn += 1

                g_none = none_slot in pos
                p_none = pred_slot == none_slot
                if g_none and p_none: none_tp += 1
                elif not g_none and p_none: none_fp += 1
                elif g_none and not p_none: none_fn += 1

                g_person = any(idx < P for idx in pos)
                p_person = pred_slot < P
                if g_person and p_person and pred_slot in pos:
                    person_tp += 1
                else:
                    if p_person:
                        person_fp += 1
                    if g_person:
                        person_fn += 1

    def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return round(p, 4), round(r, 4), round(f, 4)

    ser_p, ser_r, ser_f1 = _f1(ser_tp, ser_fp, ser_fn)
    role_p, role_r, role_f1 = _f1(role_tp, role_fp, role_fn)
    per_p, per_r, per_f1 = _f1(person_tp, person_fp, person_fn)
    sh_p, sh_r, sh_f1 = _f1(shared_tp, shared_fp, shared_fn)
    no_p, no_r, no_f1 = _f1(none_tp, none_fp, none_fn)
    ptr_acc = round(ptr_correct / ptr_total, 4) if ptr_total else 0.0

    mode_acc = {
        m: round(mode_correct[m] / mode_total[m], 4) if mode_total[m] else 0.0
        for m in sorted(mode_total.keys())
    }
    composite = round(0.35 * ser_f1 + 0.20 * role_f1 + 0.45 * ptr_acc, 4)

    return {
        "composite": composite,
        "ser": {"precision": ser_p, "recall": ser_r, "f1": ser_f1, "tp": ser_tp, "fp": ser_fp, "fn": ser_fn},
        "role": {"precision": role_p, "recall": role_r, "f1": role_f1, "tp": role_tp, "fp": role_fp, "fn": role_fn},
        "pointer": {
            "accuracy": ptr_acc,
            "correct": ptr_correct,
            "total": ptr_total,
            "mode_accuracy": mode_acc,
            "person_slot_f1": {"p": per_p, "r": per_r, "f1": per_f1},
            "shared_slot_f1": {"p": sh_p, "r": sh_r, "f1": sh_f1},
            "none_slot_f1": {"p": no_p, "r": no_r, "f1": no_f1},
        },
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Joint LayoutLMv3 SER + Role + 2D Biaffine Pointer v1")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--init-ser-dir", type=Path, required=True, help="Trained SER v3 checkpoint dir")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--backbone-lr", type=float, default=1.5e-5)
    parser.add_argument("--head-lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ser-loss-weight", type=float, default=1.0)
    parser.add_argument("--role-loss-weight", type=float, default=0.5)
    parser.add_argument("--ptr-loss-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device={device}, bf16={args.bf16}, init_ser_dir={args.init_ser_dir}")

    labels_meta = json.loads((args.dataset_dir / "labels.json").read_text(encoding="utf-8"))
    bio_labels: list[str] = labels_meta["bio_labels"]
    label_to_id = {lab: i for i, lab in enumerate(bio_labels)}
    id_to_label = {i: lab for i, lab in enumerate(bio_labels)}

    entity_types = sorted({lab[2:] for lab in bio_labels if lab != "O"})
    type_to_id = {t: i for i, t in enumerate(entity_types)}

    # Load pretrained SER v3 backbone + classifier
    processor = AutoProcessor.from_pretrained(str(args.init_ser_dir), apply_ocr=False)
    ser_model = LayoutLMv3ForTokenClassification.from_pretrained(str(args.init_ser_dir))
    assert ser_model.config.num_labels == len(bio_labels), (
        f"SER checkpoint num_labels={ser_model.config.num_labels} != {len(bio_labels)}"
    )

    model = JointLayoutLMv3PointerModel(
        backbone=ser_model.layoutlmv3,
        ser_classifier=ser_model.classifier,
        num_entity_types=len(entity_types),
    ).to(device)

    print("Preparing tokenized page inputs (train / val / test)...")
    t0 = time.time()
    train_raw = load_jsonl(args.dataset_dir / "pointer_train.jsonl")
    val_raw = load_jsonl(args.dataset_dir / "pointer_val.jsonl")
    test_raw = load_jsonl(args.dataset_dir / "pointer_test.jsonl")

    train_pages = [prepare_page_inputs(r, processor, args.images_dir, label_to_id) for r in train_raw]
    val_pages = [prepare_page_inputs(r, processor, args.images_dir, label_to_id) for r in val_raw]
    test_pages = [prepare_page_inputs(r, processor, args.images_dir, label_to_id) for r in test_raw]
    print(f"Prepared train={len(train_pages)}, val={len(val_pages)}, test={len(test_pages)} in {time.time() - t0:.1f}s")

    # Differential LR optimizer
    backbone_params = list(model.backbone.parameters()) + list(model.ser_classifier.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr, "weight_decay": args.weight_decay},
            {"params": head_params, "lr": args.head_lr, "weight_decay": args.weight_decay},
        ]
    )

    total_updates = math.ceil(len(train_pages) / args.grad_accum) * args.epochs
    warmup_updates = max(1, int(0.08 * total_updates))

    def lr_lambda(step: int) -> float:
        if step < warmup_updates:
            return float(step + 1) / float(warmup_updates)
        progress = float(step - warmup_updates) / float(max(1, total_updates - warmup_updates))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Evaluate epoch 0 (before joint training, SER v3 baseline)
    init_val = evaluate_split(model, val_pages, id_to_label, type_to_id, device, args.bf16)
    print(f"[Epoch 00 init] val composite={init_val['composite']} ser_f1={init_val['ser']['f1']} role_f1={init_val['role']['f1']} ptr_acc={init_val['pointer']['accuracy']}")

    best_composite = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    best_dir = args.output_dir / "best_model"

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_pages)))
        random.shuffle(order)

        ep_ser = ep_role = ep_ptr = 0.0
        n_ser = n_role = n_ptr = 0
        optimizer.zero_grad(set_to_none=True)
        ep_t0 = time.time()

        for step_i, idx in enumerate(order, start=1):
            item = train_pages[idx]
            rec = item["record"]
            input_ids = item["input_ids"].to(device)
            attention_mask = item["attention_mask"].to(device)
            bbox = item["bbox"].to(device)
            pixel_values = item["pixel_values"].to(device)
            ser_label_ids = item["ser_label_ids"].to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16 and device.type == "cuda"):
                ser_logits, word_hidden = model.encode_page_windows(
                    input_ids, attention_mask, bbox, pixel_values, item["word_ids_list"], item["num_words"]
                )
                role_logits, ptr_logits = model.score_page_relations(
                    word_hidden, rec["person_mentions"], rec["attr_mentions"], type_to_id, item["num_words"]
                )

                # SER loss
                valid_ser = (ser_label_ids != -100).any()
                if valid_ser:
                    loss_ser = F.cross_entropy(
                        ser_logits.view(-1, ser_logits.size(-1)).float(),
                        ser_label_ids.view(-1),
                        ignore_index=-100,
                    )
                    ep_ser += float(loss_ser.item())
                    n_ser += 1
                else:
                    loss_ser = torch.tensor(0.0, device=device)

                # Role loss
                if rec["person_mentions"]:
                    role_targets = torch.tensor(
                        [float(pm["is_applicant"]) for pm in rec["person_mentions"]],
                        dtype=torch.float32,
                        device=device,
                    )
                    loss_role = F.binary_cross_entropy_with_logits(role_logits.float(), role_targets)
                    ep_role += float(loss_role.item())
                    n_role += 1
                else:
                    loss_role = torch.tensor(0.0, device=device)

                # Pointer loss (multi-positive cross-entropy)
                pos_lists = [
                    [] if a["target_mode"] == "IGNORE" else a["positive_targets"]
                    for a in rec["attr_mentions"]
                ]
                if any(pos_lists):
                    loss_ptr = multi_positive_cross_entropy(ptr_logits, pos_lists)
                    ep_ptr += float(loss_ptr.item())
                    n_ptr += 1
                else:
                    loss_ptr = torch.tensor(0.0, device=device)

                total_loss = (
                    args.ser_loss_weight * loss_ser
                    + args.role_loss_weight * loss_role
                    + args.ptr_loss_weight * loss_ptr
                ) / args.grad_accum

            if total_loss.requires_grad:
                total_loss.backward()

            if step_i % args.grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_m = evaluate_split(model, val_pages, id_to_label, type_to_id, device, args.bf16)
        dt = time.time() - ep_t0
        log_row = {
            "epoch": epoch,
            "time_s": round(dt, 1),
            "train_loss_ser": round(ep_ser / max(n_ser, 1), 4),
            "train_loss_role": round(ep_role / max(n_role, 1), 4),
            "train_loss_ptr": round(ep_ptr / max(n_ptr, 1), 4),
            "val": val_m,
        }
        history.append(log_row)
        print(
            f"[Epoch {epoch:02d}/{args.epochs}] {dt:.1f}s | "
            f"loss(ser={log_row['train_loss_ser']:.4f}, role={log_row['train_loss_role']:.4f}, ptr={log_row['train_loss_ptr']:.4f}) | "
            f"VAL comp={val_m['composite']:.4f} ser_f1={val_m['ser']['f1']:.4f} "
            f"role_f1={val_m['role']['f1']:.4f} ptr_acc={val_m['pointer']['accuracy']:.4f} "
            f"(per={val_m['pointer']['person_slot_f1']['f1']:.4f}, sh={val_m['pointer']['shared_slot_f1']['f1']:.4f}, no={val_m['pointer']['none_slot_f1']['f1']:.4f})",
            flush=True,
        )

        if val_m["composite"] > best_composite:
            best_composite = val_m["composite"]
            best_epoch = epoch
            best_dir.mkdir(parents=True, exist_ok=True)
            model.backbone.save_pretrained(str(best_dir / "backbone"))
            processor.save_pretrained(str(best_dir / "backbone"))
            torch.save(
                {
                    "ser_classifier": model.ser_classifier.state_dict(),
                    "type_emb": model.type_emb.state_dict(),
                    "box_mlp": model.box_mlp.state_dict(),
                    "span_proj": model.span_proj.state_dict(),
                    "role_head": model.role_head.state_dict(),
                    "attr_q": model.attr_q.state_dict(),
                    "person_k": model.person_k.state_dict(),
                    "geo_mlp": model.geo_mlp.state_dict(),
                    "shared_k": model.shared_k.detach().cpu(),
                    "none_k": model.none_k.detach().cpu(),
                    "shared_bias_mlp": model.shared_bias_mlp.state_dict(),
                    "none_bias_mlp": model.none_bias_mlp.state_dict(),
                },
                str(best_dir / "heads.pt"),
            )
            (best_dir / "pointer_config.json").write_text(
                json.dumps(
                    {
                        "bio_labels": bio_labels,
                        "entity_types": entity_types,
                        "span_dim": 384,
                        "proj_dim": 256,
                        "best_epoch": best_epoch,
                        "best_val": val_m,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

    # Load best weights and evaluate on Test
    print(f"\nLoading best checkpoint from epoch {best_epoch} (val composite={best_composite})...")
    best_backbone = LayoutLMv3Model.from_pretrained(str(best_dir / "backbone")).to(device)
    model.backbone = best_backbone
    heads = torch.load(str(best_dir / "heads.pt"), map_location=device)
    model.ser_classifier.load_state_dict(heads["ser_classifier"])
    model.type_emb.load_state_dict(heads["type_emb"])
    model.box_mlp.load_state_dict(heads["box_mlp"])
    model.span_proj.load_state_dict(heads["span_proj"])
    model.role_head.load_state_dict(heads["role_head"])
    model.attr_q.load_state_dict(heads["attr_q"])
    model.person_k.load_state_dict(heads["person_k"])
    model.geo_mlp.load_state_dict(heads["geo_mlp"])
    model.shared_k.data.copy_(heads["shared_k"].to(device))
    model.none_k.data.copy_(heads["none_k"].to(device))
    model.shared_bias_mlp.load_state_dict(heads["shared_bias_mlp"])
    model.none_bias_mlp.load_state_dict(heads["none_bias_mlp"])

    final_val = evaluate_split(model, val_pages, id_to_label, type_to_id, device, args.bf16)
    final_test = evaluate_split(model, test_pages, id_to_label, type_to_id, device, args.bf16)

    summary = {
        "best_epoch": best_epoch,
        "best_val": final_val,
        "test": final_test,
        "history": history,
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n=== FINAL TEST METRICS ===")
    print(json.dumps(final_test, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
