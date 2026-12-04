"""Validation-only operating point selection and constrained oracle-mention scoring."""
from __future__ import annotations

from collections import defaultdict
import math


def binary_metrics(targets, predictions):
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for target, pred in zip(targets, predictions, strict=True):
        counts[{(1, 1): "tp", (0, 1): "fp", (1, 0): "fn", (0, 0): "tn"}[target, pred]] += 1
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    return {"count": len(targets), **counts, "precision": tp/max(1, tp+fp),
            "recall": tp/max(1, tp+fn), "f1": 2*tp/max(1, 2*tp+fp+fn),
            "accuracy": (tp+tn)/max(1, len(targets))}


def select_threshold(targets, probabilities, minimum_precision=0.98):
    if not targets or len(targets) != len(probabilities) or not 0 < minimum_precision <= 1:
        raise ValueError("Nonempty aligned validation data and a valid precision floor are required.")
    if any(t not in (0, 1) for t in targets) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Expected binary validation targets and finite probabilities.")
    # A fixed 0.001 grid loses valid operating points when scores approach 1.
    # Sweep every observed score, treating ties as one indivisible group.
    buckets = defaultdict(lambda: [0, 0])
    for target, probability in zip(targets, probabilities, strict=True):
        buckets[probability][target] += 1
    options = []
    tp = fp = 0
    positives, negatives = sum(targets), len(targets)-sum(targets)
    for threshold in sorted(buckets, reverse=True):
        neg, pos = buckets[threshold]
        tp += pos; fp += neg
        fn, tn = positives-tp, negatives-fp
        metrics = {"count": len(targets), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                   "precision": tp/max(1, tp+fp), "recall": tp/max(1, tp+fn),
                   "f1": 2*tp/max(1, 2*tp+fp+fn), "accuracy": (tp+tn)/len(targets)}
        options.append((threshold, metrics))
    feasible = [v for v in options if v[1]["precision"] >= minimum_precision]
    if feasible:
        threshold, metrics = max(feasible, key=lambda v: (v[1]["recall"], v[1]["precision"], v[0]))
    else:
        threshold, metrics = max(options, key=lambda v: (v[1]["precision"], v[1]["f1"], v[0]))
    return {"threshold": threshold, "minimum_precision": minimum_precision,
            "precision_requirement_met": bool(feasible), "validation": metrics}


def clusters_from_scores(mention_ids, pair_scores, threshold):
    """A merge needs evidence for EVERY cross-cluster pair, not just one bridge."""
    groups = {eid: {eid} for eid in mention_ids}
    owner = {eid: eid for eid in mention_ids}
    for (left, right), score in sorted(pair_scores.items(), key=lambda item: (-item[1], item[0])):
        a, b = owner[left], owner[right]
        if a == b or score < threshold:
            continue
        if not all(pair_scores.get(tuple(sorted((x, y))), -1) >= threshold
                   for x in groups[a] for y in groups[b]):
            continue
        merged = groups[a] | groups.pop(b)
        groups[a] = merged
        for eid in merged:
            owner[eid] = a
    return [sorted(group) for group in groups.values()]


def cluster_metrics(records, rows, probabilities, threshold):
    by_record = defaultdict(dict)
    for row, probability in zip(rows, probabilities, strict=True):
        by_record[row["record_id"]][tuple(sorted((row["left_entity_id"], row["right_entity_id"])))] = probability
    b_precision = b_recall = 0.0
    mentions = exact = over = under = true_count = predicted_count = 0
    for record in records:
        gold = [set(cluster["mention_ids"]) for cluster in record["clusters"]]
        ids = set().union(*gold) if gold else set()
        predicted = [set(c) for c in clusters_from_scores(ids, by_record[record["record_id"]], threshold)]
        gm = {eid: c for c in gold for eid in c}
        pm = {eid: c for c in predicted for eid in c}
        for eid in ids:
            overlap = len(gm[eid] & pm[eid])
            b_precision += overlap/len(pm[eid]); b_recall += overlap/len(gm[eid])
        mentions += len(ids)
        true_count += len(gold); predicted_count += len(predicted)
        exact += int({frozenset(c) for c in gold} == {frozenset(c) for c in predicted})
        gold_owner = {eid: i for i, c in enumerate(gold) for eid in c}
        pred_owner = {eid: i for i, c in enumerate(predicted) for eid in c}
        over += sum(len({gold_owner[e] for e in c}) > 1 for c in predicted)
        under += sum(len({pred_owner[e] for e in c}) > 1 for c in gold)
    precision, recall = b_precision/max(1, mentions), b_recall/max(1, mentions)
    return {"scope": "ORACLE_LINKED_NAME_MENTIONS_NOT_END_TO_END_APPLICANT_DETECTION",
            "documents": len(records), "mentions": mentions, "gold_clusters": true_count,
            "predicted_clusters": predicted_count, "exact_cluster_documents": exact,
            "overmerged_predicted_clusters": over, "split_gold_clusters": under,
            "b3_precision": precision, "b3_recall": recall,
            "b3_f1": 2*precision*recall/max(1e-12, precision+recall)}


def evaluate_pairs(rows, probabilities, threshold):
    def subset(predicate):
        ids = [i for i, row in enumerate(rows) if predicate(row)]
        return binary_metrics([rows[i]["target"] for i in ids],
                              [int(probabilities[i] >= threshold) for i in ids])
    return {"overall": subset(lambda r: True),
            "cross_page": subset(lambda r: r["cross_page"]),
            "different_name_text": subset(lambda r: r["different_name_text"]),
            "exact_name_baseline": binary_metrics([r["target"] for r in rows],
                                                  [int(r["features"]["name_exact"]) for r in rows])}
