"""
Two-Stage Semantic Fact Clustering (Paper Section 4.2 & Appendix C).

Partitions asserted semantic triples F(tau) across a GRPO rollout group into
equivalence classes C = {C_1, ..., C_M} using:
  Stage 1 (High-recall): E5 embedding cosine similarity >= sim_threshold (0.95)
  Stage 2 (Strict-filtering):
    1) Negation consistency: never merge negated vs. non-negated relations
    2) Exact numeric consistency: if either triple contains numbers, numeric
       tokens must match exactly
    3) Relation similarity: surface-form match or relation embedding sim >= threshold
    4) Bidirectional subject-object test: handles passive/active inversions
       (e.g., "A founded B" vs. "B was founded by A")
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

Triple = Tuple[str, str, str]

_NEGATION_TOKENS = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "neither",
        "nor",
        "without",
        "cannot",
    }
)


def normalize_em(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def normalize_alnum(text: str) -> str:
    s = re.sub(r"[^a-z0-9\s]+", " ", str(text or "").strip().lower())
    return re.sub(r"\s+", " ", s).strip()


def triple_to_key(t: Triple) -> str:
    return f"{normalize_em(t[0])}\t{normalize_em(t[1])}\t{normalize_em(t[2])}"


def triple_to_text(t: Triple) -> str:
    return f"({t[0]}) [{t[1]}] ({t[2]})"


def relation_has_negation(relation: str) -> bool:
    """Return True if a relation phrase contains an explicit negation cue."""
    low = str(relation or "").lower()
    if "n't" in low:
        return True
    tokens = normalize_alnum(low).split()
    return any(tok in _NEGATION_TOKENS for tok in tokens)


def extract_numbers(text: str) -> List[str]:
    """Extract numeric literals (integers and decimals) from text."""
    return re.findall(r"\d+(?:\.\d+)?", str(text or ""))


def component_surface_match(a: str, b: str) -> bool:
    na = normalize_alnum(a)
    nb = normalize_alnum(b)
    if not na or not nb:
        return False
    return na == nb or (na in nb) or (nb in na)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


class FactClusterer:
    """Two-stage semantic equivalence clusterer for structured triples."""

    def __init__(
        self,
        encoder: Any = None,
        sim_threshold: float = 0.95,
    ):
        self.encoder = encoder
        self.sim_threshold = float(sim_threshold)
        self._triple_emb_cache: Dict[str, np.ndarray] = {}
        self._text_emb_cache: Dict[str, np.ndarray] = {}

    def _encode_single(self, text: str) -> Optional[np.ndarray]:
        if self.encoder is None:
            return None
        try:
            vec = self.encoder.encode([text], is_query=False)[0]
            if hasattr(vec, "detach"):
                vec = vec.detach().float().cpu().numpy()
            return np.asarray(vec, dtype=np.float32)
        except Exception:
            return None

    def _get_triple_emb(self, t: Triple) -> Optional[np.ndarray]:
        key = triple_to_key(t)
        if key not in self._triple_emb_cache:
            vec = self._encode_single(triple_to_text(t))
            if vec is None:
                return None
            self._triple_emb_cache[key] = vec
        return self._triple_emb_cache[key]

    def _get_text_emb(self, text: str) -> Optional[np.ndarray]:
        key = normalize_em(text)
        if not key:
            return None
        if key not in self._text_emb_cache:
            vec = self._encode_single(key)
            if vec is None:
                return None
            self._text_emb_cache[key] = vec
        return self._text_emb_cache[key]

    def _component_equivalent(self, a: str, b: str) -> bool:
        if component_surface_match(a, b):
            return True
        ea = self._get_text_emb(a)
        eb = self._get_text_emb(b)
        if ea is None or eb is None:
            return False
        return cosine_sim(ea, eb) >= self.sim_threshold

    def are_equivalent(self, a: Triple, b: Triple) -> bool:
        """Determine whether two triples represent the same semantic fact (f_i ~ f_j)."""
        # Fast path: exact normalized match
        if triple_to_key(a) == triple_to_key(b):
            return True
        if self.encoder is None:
            return False

        a_s, a_r, a_o = a
        b_s, b_r, b_o = b

        # Stage 1: coarse embedding similarity gate (bidirectional: original & S/O swapped)
        ea = self._get_triple_emb(a)
        eb_direct = self._get_triple_emb(b)
        eb_swapped = self._get_triple_emb((b_o, b_r, b_s))
        if ea is None or eb_direct is None:
            return False

        direct_gate = cosine_sim(ea, eb_direct) >= self.sim_threshold
        swapped_gate = (eb_swapped is not None) and (cosine_sim(ea, eb_swapped) >= self.sim_threshold)
        if not (direct_gate or swapped_gate):
            return False

        # Stage 2a: Negation consistency
        if relation_has_negation(a_r) != relation_has_negation(b_r):
            return False

        # Stage 2b: Exact numeric consistency
        a_nums = sorted(extract_numbers(f"{a_s} {a_r} {a_o}"))
        b_nums = sorted(extract_numbers(f"{b_s} {b_r} {b_o}"))
        if (a_nums or b_nums) and (a_nums != b_nums):
            return False

        # Stage 2c: Relation-level similarity
        if not self._component_equivalent(a_r, b_r):
            return False

        # Stage 2d: Subject-Object consistency (direct or swapped)
        if direct_gate and self._component_equivalent(a_s, b_s) and self._component_equivalent(a_o, b_o):
            return True
        if swapped_gate and self._component_equivalent(a_s, b_o) and self._component_equivalent(a_o, b_s):
            return True
        return False

    def cluster(self, triples: List[Triple]) -> List[Dict[str, Any]]:
        """Partition a list of unique triples into equivalence classes C_k = {f | f ~ f_rep}."""
        uniq: Dict[str, Triple] = {}
        for t in triples:
            uniq[triple_to_key(t)] = t

        clusters: List[Dict[str, Any]] = []
        for t in uniq.values():
            placed = False
            for c in clusters:
                if self.are_equivalent(t, c["rep"]):
                    c["members"].append(t)
                    placed = True
                    break
            if not placed:
                clusters.append({"rep": t, "members": [t]})
        return clusters

    def assign_cluster_id(self, t: Triple, clusters: List[Dict[str, Any]]) -> Optional[int]:
        """Find the cluster index containing triple `t`."""
        tk = triple_to_key(t)
        for ci, c in enumerate(clusters):
            if triple_to_key(c["rep"]) == tk:
                return ci
        for ci, c in enumerate(clusters):
            if self.are_equivalent(t, c["rep"]):
                return ci
        return None
