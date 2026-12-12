"""
Outcome reward utilities for FactAgent (Paper Section 5.1).

Computes answer-level Exact Match (EM) and token-level F1 score, and exposes
`precomputed_reward_fn` for VERL's `PrecomputedRewardManager`.
"""

from __future__ import annotations

import os
import re
import string
from typing import Any, List, Optional, Tuple

import torch


def normalize_answer(s: str) -> str:
    """Standard SQuAD/HotpotQA answer normalization (lowercase, strip punctuation & articles)."""
    s = "" if s is None else str(s)
    s = s.strip().lower()
    exclude = set(string.punctuation)
    s = "".join(ch for ch in s if ch not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def to_gold_list(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [str(v) for v in x if v is not None and str(v).strip()]
    if isinstance(x, dict):
        for k in ("target", "answers", "answer", "gold_answer", "gold_answers", "ground_truth"):
            if k in x:
                return to_gold_list(x.get(k))
        return []
    s = str(x).strip()
    return [s] if s else []


def compute_em_f1(student_answer: str, gold_answer: Any) -> Tuple[float, float]:
    """Return `(em, f1)` maximized over all reference answers."""
    gold_list = to_gold_list(gold_answer)
    if not gold_list:
        return 0.0, 0.0

    pred = normalize_answer(student_answer)
    if not pred:
        return 0.0, 0.0

    gold_norm = [normalize_answer(g) for g in gold_list if normalize_answer(g)]
    if not gold_norm:
        return 0.0, 0.0

    em = 1.0 if any(g == pred for g in gold_norm) else 0.0
    pred_toks = pred.split()

    f1s: List[float] = []
    for g in gold_norm:
        gold_toks = g.split()
        counts: dict[str, int] = {}
        for t in pred_toks:
            counts[t] = counts.get(t, 0) + 1
        overlap = 0
        for t in gold_toks:
            if counts.get(t, 0) > 0:
                overlap += 1
                counts[t] -= 1
        if overlap == 0:
            f1s.append(0.0)
            continue
        prec = overlap / len(pred_toks)
        rec = overlap / len(gold_toks)
        f1s.append(2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return float(em), float(max(f1s)) if f1s else 0.0


def calculate_final_answer_reward(
    student_answer: str,
    gold_answer: Any,
    em_weight: Optional[float] = None,
    f1_weight: Optional[float] = None,
) -> float:
    """
    Outcome reward R_outcome(tau).
    Paper Section 5.1 uses answer-level F1 score (em_weight=0.0, f1_weight=1.0).
    """
    if em_weight is None:
        em_weight = float(os.environ.get("FACTAGENT_OUTCOME_EM_WEIGHT", "0.0"))
    if f1_weight is None:
        f1_weight = float(os.environ.get("FACTAGENT_OUTCOME_F1_WEIGHT", "1.0"))
    em, f1 = compute_em_f1(student_answer, gold_answer)
    return float(em_weight) * em + float(f1_weight) * f1


def precomputed_reward_fn(data_proto: Any) -> torch.Tensor:
    """Return rollout-precomputed token-level rewards for VERL's PrecomputedRewardManager."""
    if "precomputed_rewards" in data_proto.batch:
        return data_proto.batch["precomputed_rewards"]
    batch_size = data_proto.batch["input_ids"].shape[0]
    device = data_proto.batch["input_ids"].device
    if "responses" in data_proto.batch:
        return torch.zeros((batch_size, data_proto.batch["responses"].shape[1]), device=device)
    return torch.zeros((batch_size, data_proto.batch["input_ids"].shape[1]), device=device)


def compute_score(solution_str: str, ground_truth: Any, **kwargs: Any) -> float:
    """VERL custom reward adapter."""
    return calculate_final_answer_reward(solution_str, ground_truth)
