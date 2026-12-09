from __future__ import annotations

import argparse
import json
import math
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
from transformers import AutoProcessor, LayoutLMv3ForTokenClassification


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
    """Compute [A, P, 14] 2D geometric + reading-order + nearest-rank + role features."""
    A = len(attr_boxes)
    P = len(person_boxes)
    if A == 0 or P == 0:
        return torch.zeros((A, P, 14), dtype=torch.float32, device=device)

    ab = torch.tensor([_norm_box(b) for b in attr_boxes], dtype=torch.float32, device=device)  # [A, 8]
    pb = torch.tensor([_norm_box(b) for b in person_boxes], dtype=torch.float32, device=device)  # [P, 8]

    ax0, ay0, ax1, ay1, aw, ah, acx, acy = [ab[:, i].unsqueeze(1) for i in range(8)]
    px0, py0, px1, py1, pw, ph, pcx, pcy = [pb[:, i].unsqueeze(0) for i in range(8)]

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

    # Relative closeness indicators (is p the closest person in 2D / in Y?)
    min_dist = dist.min(dim=1, keepdim=True).values.clamp(min=1e-4)
    is_closest_2d = (dist <= min_dist * 1.05).float()
    min_ady = ady.min(dim=1, keepdim=True).values.clamp(min=1e-4)
    is_closest_y = (ady <= min_ady * 1.05).float()

    rprob = person_role_probs.detach().unsqueeze(0).expand(A, P)

    return torch.stack(
        [
            dx, dy, adx, ady,
            same_row_iou, same_col_iou, dist,
            a_below_p, a_right_of_p,
            wdist, awdist,
            is_closest_2d, is_closest_y,
            rprob,
        ],
        dim=-1,
    )


class FrozenBackbonePointerHead(nn.Module):
    """Lightweight Role + 2D Geometric Biaffine Pointer heads sitting on top of frozen SER v3 word_hidden.
    Zero degradation to SER v3 (Test F1 = 0.8709) and 100% compatible with a single OpenVINO SER pass.
    """

    def __init__(
        self,
        hidden_size: int,
        num_entity_types: int,
        span_dim: int = 384,
        proj_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.span_dim = span_dim
        self.proj_dim = proj_dim

        self.word_norm = nn.LayerNorm(hidden_size)
        self.type_emb = nn.Embedding(num_entity_types, 64)
        self.box_mlp = nn.Sequential(
            nn.Linear(8, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
        )
        self.span_proj = nn.Sequential(
            nn.Linear(hidden_size + 64 + 64, span_dim),
            nn.LayerNorm(span_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Role head for FULL_NAME spans (with page-level context: num_persons_norm, y_pos)
        self.role_head = nn.Sequential(
            nn.Linear(span_dim + 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

        # Semantic Biaffine pointer
        self.attr_q = nn.Linear(span_dim, proj_dim)
        self.person_k = nn.Linear(span_dim, proj_dim)
        self.scale = 1.0 / math.sqrt(proj_dim)

        # 2D pairwise geometry scorer (14-d)
        self.geo_mlp = nn.Sequential(
            nn.Linear(14, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        # Soft role gate weight (learns to penalize pointing to non-applicant signers)
        self.role_gate_weight = nn.Parameter(torch.tensor(1.0))

        # Special slots: SHARED_ALL and NONE
        # Page/type context for each attr: [P/10, P>=2, P==0, attr_type_count_on_page/5, attr_type_is_singleton_with_multi_p, mean_min_y_dist]
        self.shared_k = nn.Parameter(torch.randn(proj_dim) * 0.02)
        self.none_k = nn.Parameter(torch.randn(proj_dim) * 0.02)
        self.shared_bias_mlp = nn.Sequential(
            nn.Linear(span_dim + 6, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self.none_bias_mlp = nn.Sequential(
            nn.Linear(span_dim + 6, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def _encode_spans(
        self,
        word_hidden: torch.Tensor,
        spans: list[dict[str, Any]],
        type_to_id: dict[str, int],
    ) -> torch.Tensor:
        device = word_hidden.device
        if not spans:
            return torch.zeros((0, self.span_dim), dtype=torch.float32, device=device)

        h_norm = self.word_norm(word_hidden.float())
        num_words = h_norm.size(0)
        pooled = []
        type_ids = []
        box_feats = []
        for sp in spans:
            widxs = [i for i in sp["word_indices"] if 0 <= i < num_words]
            if not widxs:
                pooled.append(torch.zeros((self.hidden_size,), dtype=torch.float32, device=device))
            else:
                idx_t = torch.tensor(widxs, dtype=torch.long, device=device)
                pooled.append(h_norm.index_select(0, idx_t).mean(dim=0))
            type_ids.append(type_to_id.get(sp["entity_type"], 0))
            box_feats.append(_norm_box(sp["bbox"]))

        h_span = torch.stack(pooled, dim=0)
        t_emb = self.type_emb(torch.tensor(type_ids, dtype=torch.long, device=device))
        b_emb = self.box_mlp(torch.tensor(box_feats, dtype=torch.float32, device=device))
        return self.span_proj(torch.cat([h_span, t_emb, b_emb], dim=-1))

    def forward(
        self,
        word_hidden: torch.Tensor,
        person_mentions: list[dict[str, Any]],
        attr_mentions: list[dict[str, Any]],
        type_to_id: dict[str, int],
        num_words: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = word_hidden.device
        P = len(person_mentions)
        A = len(attr_mentions)

        p_spans = [{**pm, "entity_type": "FULL_NAME"} for pm in person_mentions]
        z_p = self._encode_spans(word_hidden, p_spans, type_to_id)
        z_a = self._encode_spans(word_hidden, attr_mentions, type_to_id)

        if P > 0:
            p_ctx = torch.tensor(
                [[min(P / 10.0, 2.0), _norm_box(pm["bbox"])[7]] for pm in person_mentions],
                dtype=torch.float32,
                device=device,
            )
            role_logits = self.role_head(torch.cat([z_p, p_ctx], dim=-1)).squeeze(-1)
            role_probs = torch.sigmoid(role_logits)
        else:
            role_logits = torch.zeros((0,), dtype=torch.float32, device=device)
            role_probs = torch.zeros((0,), dtype=torch.float32, device=device)

        if A == 0:
            return role_logits, torch.zeros((0, P + 2), dtype=torch.float32, device=device)

        q_a = self.attr_q(z_a)
        type_counts = Counter(a["entity_type"] for a in attr_mentions)

        if P > 0:
            k_p = self.person_k(z_p)
            s_sem = (q_a @ k_p.transpose(0, 1)) * self.scale
            geo_feats = compute_pairwise_geo_features(
                attr_boxes=[a["bbox"] for a in attr_mentions],
                person_boxes=[p["bbox"] for p in person_mentions],
                attr_starts=[a["start_word"] for a in attr_mentions],
                person_starts=[p["start_word"] for p in person_mentions],
                num_words=num_words,
                person_role_probs=role_probs,
                device=device,
            )
            s_geo = self.geo_mlp(geo_feats).squeeze(-1)
            # Soft log-role-prob gate: strongly suppresses pointing to non-applicant signers
            role_log_gate = torch.log(role_probs.clamp(min=1e-4)).unsqueeze(0) * F.softplus(self.role_gate_weight)
            s_person = s_sem + s_geo + role_log_gate
            min_y_dists = geo_feats[:, :, 3].min(dim=1).values  # [A]
        else:
            s_person = None
            min_y_dists = torch.ones((A,), dtype=torch.float32, device=device)

        # Rich 6-d context for SHARED_ALL and NONE
        est_apps = float((role_probs >= 0.5).sum().item()) if P > 0 else 0.0
        attr_ctx_rows = []
        for idx, a in enumerate(attr_mentions):
            tc = type_counts[a["entity_type"]]
            singleton_multi = 1.0 if (tc == 1 and est_apps >= 2.0) else 0.0
            attr_ctx_rows.append(
                [
                    min(P / 10.0, 2.0),
                    1.0 if P >= 2 else 0.0,
                    1.0 if P == 0 else 0.0,
                    min(tc / 5.0, 2.0),
                    singleton_multi,
                    float(min_y_dists[idx].item()),
                ]
            )
        attr_ctx = torch.tensor(attr_ctx_rows, dtype=torch.float32, device=device)
        za_ctx = torch.cat([z_a, attr_ctx], dim=-1)

        s_shared = (q_a @ self.shared_k) * self.scale + self.shared_bias_mlp(za_ctx).squeeze(-1)
        s_none = (q_a @ self.none_k) * self.scale + self.none_bias_mlp(za_ctx).squeeze(-1)

        if s_person is not None:
            ptr_logits = torch.cat([s_person, s_shared.unsqueeze(1), s_none.unsqueeze(1)], dim=1)
        else:
            ptr_logits = torch.stack([s_shared, s_none], dim=1)

        return role_logits, ptr_logits


def weighted_multi_positive_ce(
    logits: torch.Tensor,
    pos_indices_list: list[list[int]],
    target_modes: list[str],
    shared_weight: float = 2.0,
    none_weight: float = 1.5,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    losses = []
    weights = []
    for row_idx, (pos_idxs, mode) in enumerate(zip(pos_indices_list, target_modes)):
        if mode == "IGNORE" or not pos_idxs:
            continue
        row = logits[row_idx].float()
        K = row.size(0)
        log_probs = F.log_softmax(row, dim=-1)
        pos_t = torch.tensor(pos_idxs, dtype=torch.long, device=row.device)
        pos_loss = -torch.logsumexp(log_probs.index_select(0, pos_t), dim=-1)
        if label_smoothing > 0.0 and K > 1:
            smooth_loss = -log_probs.mean()
            loss = (1.0 - label_smoothing) * pos_loss + label_smoothing * smooth_loss
        else:
            loss = pos_loss

        w = 1.0
        if mode == "SHARED_ALL":
            w = shared_weight
        elif mode == "NONE":
            w = none_weight
        losses.append(loss * w)
        weights.append(w)

    if not losses:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    return torch.stack(losses).sum() / sum(weights)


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


@torch.no_grad()
def precompute_frozen_features(
    records: list[dict[str, Any]],
    ser_model: LayoutLMv3ForTokenClassification,
    processor: Any,
    images_dir: Path,
    id_to_label: dict[int, str],
    device: torch.device,
    use_bf16: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run frozen SER v3 ONCE per page to extract word_hidden [num_words, 768] + SER predictions."""
    ser_model.eval()
    cached: list[dict[str, Any]] = []
    ser_tp = ser_fp = ser_fn = 0

    for rec in records:
        img_path = resolve_image_path(rec["image_path"], images_dir)
        image = Image.open(img_path).convert("RGB")
        words = rec["words"]
        boxes = [[max(0, min(1000, int(v))) for v in b] for b in rec["boxes"]]
        num_words = len(words)

        enc = processor(
            image,
            words,
            boxes=boxes,
            truncation=True,
            max_length=512,
            stride=128,
            return_overflowing_tokens=True,
            padding="max_length",
            return_tensors="pt",
        )
        pv = enc["pixel_values"]
        if isinstance(pv, list):
            pv = torch.stack([torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in pv], dim=0)
        else:
            pv = torch.as_tensor(pv, dtype=torch.float32)

        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        bbox = enc["bbox"].to(device)
        pixel_values = pv.to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            out = ser_model.layoutlmv3(
                input_ids=input_ids,
                attention_mask=attention_mask,
                bbox=bbox,
                pixel_values=pixel_values,
            )
            seq_len = input_ids.size(1)
            seq_out = out.last_hidden_state[:, :seq_len, :]
            ser_logits = ser_model.classifier(seq_out)

        hidden_size = seq_out.size(-1)
        word_sum = torch.zeros((num_words, hidden_size), dtype=torch.float32, device=device)
        word_cnt = torch.zeros((num_words, 1), dtype=torch.float32, device=device)
        pred_labels = ["O"] * num_words
        seen_words: set[int] = set()
        preds_cpu = ser_logits.argmax(dim=-1).cpu().tolist()

        for w_idx in range(input_ids.size(0)):
            wids = enc.word_ids(batch_index=w_idx)
            prev_wid = None
            tok_pos = []
            tgt_wids = []
            for t_idx, wid in enumerate(wids):
                if wid is None:
                    prev_wid = None
                    continue
                if wid != prev_wid and 0 <= wid < num_words:
                    tok_pos.append(t_idx)
                    tgt_wids.append(wid)
                    if wid not in seen_words:
                        seen_words.add(wid)
                        pred_labels[wid] = id_to_label[preds_cpu[w_idx][t_idx]]
                prev_wid = wid
            if tok_pos:
                pos_t = torch.tensor(tok_pos, dtype=torch.long, device=device)
                wid_t = torch.tensor(tgt_wids, dtype=torch.long, device=device)
                vecs = seq_out[w_idx].index_select(0, pos_t).float()
                word_sum.index_add_(0, wid_t, vecs)
                word_cnt.index_add_(0, wid_t, torch.ones((len(tgt_wids), 1), dtype=torch.float32, device=device))

        word_hidden = (word_sum / word_cnt.clamp(min=1.0)).cpu()

        gold_spans = extract_bio_spans(rec["labels"])
        pred_spans = extract_bio_spans(pred_labels)
        ser_tp += len(gold_spans & pred_spans)
        ser_fp += len(pred_spans - gold_spans)
        ser_fn += len(gold_spans - pred_spans)

        cached.append(
            {
                "word_hidden": word_hidden,
                "pred_labels": pred_labels,
                "num_words": num_words,
                "record": rec,
            }
        )

    p = ser_tp / (ser_tp + ser_fp) if (ser_tp + ser_fp) else 0.0
    r = ser_tp / (ser_tp + ser_fn) if (ser_tp + ser_fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return cached, {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


@torch.no_grad()
def evaluate_head(
    head: FrozenBackbonePointerHead,
    cached_pages: list[dict[str, Any]],
    type_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    head.eval()
    role_tp = role_fp = role_fn = 0
    ptr_correct = ptr_total = 0
    mode_correct: Counter[str] = Counter()
    mode_total: Counter[str] = Counter()
    shared_tp = shared_fp = shared_fn = 0
    none_tp = none_fp = none_fn = 0
    person_tp = person_fp = person_fn = 0

    for item in cached_pages:
        rec = item["record"]
        wh = item["word_hidden"].to(device)
        role_logits, ptr_logits = head(wh, rec["person_mentions"], rec["attr_mentions"], type_to_id, item["num_words"])

        if rec["person_mentions"]:
            r_preds = (torch.sigmoid(role_logits) >= 0.5).cpu().tolist()
            for pm, rp in zip(rec["person_mentions"], r_preds):
                g, p = int(pm["is_applicant"]), int(rp)
                if g == 1 and p == 1: role_tp += 1
                elif g == 0 and p == 1: role_fp += 1
                elif g == 1 and p == 0: role_fn += 1

        if rec["attr_mentions"]:
            P = len(rec["person_mentions"])
            shared_slot = P
            none_slot = P + 1
            p_preds = ptr_logits.argmax(dim=-1).cpu().tolist()
            for attr, pred_slot in zip(rec["attr_mentions"], p_preds):
                mode = attr["target_mode"]
                pos = attr["positive_targets"]
                if mode == "IGNORE" or not pos:
                    continue
                ptr_total += 1
                mode_total[mode] += 1
                if pred_slot in pos:
                    ptr_correct += 1
                    mode_correct[mode] += 1

                g_sh, p_sh = (shared_slot in pos), (pred_slot == shared_slot)
                if g_sh and p_sh: shared_tp += 1
                elif not g_sh and p_sh: shared_fp += 1
                elif g_sh and not p_sh: shared_fn += 1

                g_no, p_no = (none_slot in pos), (pred_slot == none_slot)
                if g_no and p_no: none_tp += 1
                elif not g_no and p_no: none_fp += 1
                elif g_no and not p_no: none_fn += 1

                g_per = any(idx < P for idx in pos)
                p_per = pred_slot < P
                if g_per and p_per and pred_slot in pos:
                    person_tp += 1
                else:
                    if p_per: person_fp += 1
                    if g_per: person_fn += 1

    def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return round(p, 4), round(r, 4), round(f, 4)

    role_p, role_r, role_f1 = _f1(role_tp, role_fp, role_fn)
    per_p, per_r, per_f1 = _f1(person_tp, person_fp, person_fn)
    sh_p, sh_r, sh_f1 = _f1(shared_tp, shared_fp, shared_fn)
    no_p, no_r, no_f1 = _f1(none_tp, none_fp, none_fn)
    ptr_acc = round(ptr_correct / ptr_total, 4) if ptr_total else 0.0
    macro_slot_f1 = round((per_f1 + sh_f1 + no_f1) / 3.0, 4)
    composite = round(0.25 * role_f1 + 0.45 * ptr_acc + 0.30 * macro_slot_f1, 4)

    return {
        "composite": composite,
        "role": {"precision": role_p, "recall": role_r, "f1": role_f1, "tp": role_tp, "fp": role_fp, "fn": role_fn},
        "pointer": {
            "accuracy": ptr_acc,
            "macro_slot_f1": macro_slot_f1,
            "correct": ptr_correct,
            "total": ptr_total,
            "mode_accuracy": {m: round(mode_correct[m] / mode_total[m], 4) for m in sorted(mode_total)},
            "person_slot_f1": {"p": per_p, "r": per_r, "f1": per_f1},
            "shared_slot_f1": {"p": sh_p, "r": sh_r, "f1": sh_f1},
            "none_slot_f1": {"p": no_p, "r": no_r, "f1": no_f1},
        },
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train kie_pointer_v2 (Frozen SER v3 backbone + regularized Role & 2D Pointer)")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--ser-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--shared-weight", type=float, default=2.0)
    parser.add_argument("--none-weight", type=float, default=1.5)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels_meta = json.loads((args.dataset_dir / "labels.json").read_text(encoding="utf-8"))
    bio_labels: list[str] = labels_meta["bio_labels"]
    id_to_label = {i: lab for i, lab in enumerate(bio_labels)}
    entity_types = sorted({lab[2:] for lab in bio_labels if lab != "O"})
    type_to_id = {t: i for i, t in enumerate(entity_types)}

    print(f"Loading frozen SER v3 from {args.ser_dir} on {device}...", flush=True)
    processor = AutoProcessor.from_pretrained(str(args.ser_dir), apply_ocr=False)
    ser_model = LayoutLMv3ForTokenClassification.from_pretrained(str(args.ser_dir)).to(device)
    hidden_size = ser_model.config.hidden_size

    t0 = time.time()
    train_raw = load_jsonl(args.dataset_dir / "pointer_train.jsonl")
    val_raw = load_jsonl(args.dataset_dir / "pointer_val.jsonl")
    test_raw = load_jsonl(args.dataset_dir / "pointer_test.jsonl")

    train_cached, ser_train_m = precompute_frozen_features(train_raw, ser_model, processor, args.images_dir, id_to_label, device, args.bf16)
    val_cached, ser_val_m = precompute_frozen_features(val_raw, ser_model, processor, args.images_dir, id_to_label, device, args.bf16)
    test_cached, ser_test_m = precompute_frozen_features(test_raw, ser_model, processor, args.images_dir, id_to_label, device, args.bf16)
    print(f"Precomputed frozen SER v3 features in {time.time() - t0:.1f}s", flush=True)
    print(f"Frozen SER v3 F1: val={ser_val_m['f1']}, test={ser_test_m['f1']} (100% preserved!)", flush=True)

    # Free SER backbone from GPU during head training
    del ser_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    head = FrozenBackbonePointerHead(
        hidden_size=hidden_size,
        num_entity_types=len(entity_types),
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_updates = math.ceil(len(train_cached) / args.grad_accum) * args.epochs
    warmup_updates = max(1, int(0.1 * total_updates))

    def lr_lambda(step: int) -> float:
        if step < warmup_updates:
            return float(step + 1) / float(warmup_updates)
        prog = float(step - warmup_updates) / float(max(1, total_updates - warmup_updates))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_comp = -1.0
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        head.train()
        order = list(range(len(train_cached)))
        random.shuffle(order)
        ep_role = ep_ptr = 0.0
        n_role = n_ptr = 0
        optimizer.zero_grad(set_to_none=True)
        et0 = time.time()

        for step_i, idx in enumerate(order, start=1):
            item = train_cached[idx]
            rec = item["record"]
            wh = item["word_hidden"].to(device)
            role_logits, ptr_logits = head(wh, rec["person_mentions"], rec["attr_mentions"], type_to_id, item["num_words"])

            if rec["person_mentions"]:
                role_targets = torch.tensor(
                    [float(pm["is_applicant"]) for pm in rec["person_mentions"]],
                    dtype=torch.float32,
                    device=device,
                )
                # Mild label smoothing on role (0.03)
                smooth_targets = role_targets * 0.94 + 0.03
                loss_role = F.binary_cross_entropy_with_logits(role_logits, smooth_targets)
                ep_role += float(loss_role.item())
                n_role += 1
            else:
                loss_role = torch.tensor(0.0, device=device)

            pos_lists = [a["positive_targets"] for a in rec["attr_mentions"]]
            modes = [a["target_mode"] for a in rec["attr_mentions"]]
            if any(m != "IGNORE" and p for m, p in zip(modes, pos_lists)):
                loss_ptr = weighted_multi_positive_ce(
                    ptr_logits, pos_lists, modes,
                    shared_weight=args.shared_weight,
                    none_weight=args.none_weight,
                    label_smoothing=args.label_smoothing,
                )
                ep_ptr += float(loss_ptr.item())
                n_ptr += 1
            else:
                loss_ptr = torch.tensor(0.0, device=device)

            total_loss = (0.5 * loss_role + 1.0 * loss_ptr) / args.grad_accum
            if total_loss.requires_grad:
                total_loss.backward()

            if step_i % args.grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_m = evaluate_head(head, val_cached, type_to_id, device)
        dt = time.time() - et0
        row = {
            "epoch": epoch,
            "time_s": round(dt, 2),
            "train_loss_role": round(ep_role / max(n_role, 1), 4),
            "train_loss_ptr": round(ep_ptr / max(n_ptr, 1), 4),
            "val": val_m,
        }
        history.append(row)
        p = val_m["pointer"]
        print(
            f"[E{epoch:02d}/{args.epochs}] {dt:.1f}s | loss(role={row['train_loss_role']:.4f}, ptr={row['train_loss_ptr']:.4f}) | "
            f"VAL comp={val_m['composite']:.4f} role={val_m['role']['f1']:.4f} ptr={p['accuracy']:.4f} "
            f"macro={p['macro_slot_f1']:.4f} (per={p['person_slot_f1']['f1']:.4f}, sh={p['shared_slot_f1']['f1']:.4f}, no={p['none_slot_f1']['f1']:.4f})",
            flush=True,
        )
        if val_m["composite"] > best_comp:
            best_comp = val_m["composite"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    assert best_state is not None
    head.load_state_dict(best_state)
    final_val = evaluate_head(head, val_cached, type_to_id, device)
    final_test = evaluate_head(head, test_cached, type_to_id, device)

    best_dir = args.output_dir / "best_head"
    best_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, str(best_dir / "pointer_head.pt"))
    (best_dir / "pointer_config.json").write_text(
        json.dumps(
            {
                "version": "kie-pointer-v2-frozen-ser-v3",
                "ser_dir": str(args.ser_dir),
                "hidden_size": hidden_size,
                "bio_labels": bio_labels,
                "entity_types": entity_types,
                "span_dim": 384,
                "proj_dim": 256,
                "dropout": args.dropout,
                "best_epoch": best_epoch,
                "ser_val": ser_val_m,
                "ser_test": ser_test_m,
                "best_val": final_val,
                "test": final_test,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "ser_val": ser_val_m,
                "ser_test": ser_test_m,
                "best_val": final_val,
                "test": final_test,
                "history": history,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n=== FINAL TEST (Best Epoch {best_epoch}) ===", flush=True)
    print(f"SER v3 (frozen): {ser_test_m}", flush=True)
    print(json.dumps(final_test, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
