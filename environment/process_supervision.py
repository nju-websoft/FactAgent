"""
Bayesian Fact Utility Estimation & Dense Process Supervision (Paper Sections 4.2 & 4.3).

Implements the FactAgent group-level process supervision pipeline:
  1. Group-level two-stage semantic clustering over asserted triples (via FactClusterer)
  2. Bayesian posterior utility estimation (Eq. 9-12)
  3. Potential-Based Reward Shaping (Eq. 13-14):
       Phi(s_t) = tanh(sum_{C in U_t} V(C))
       r_shape_t = Phi(s_t) - Phi(s_{t-1})
  4. Credit redistribution between Assert and causal first Search for that query (Eq. 15-16):
       r_proc_t  += (1 - alpha) * r_shape_t
       r_proc_t' += alpha * r_shape_t
  5. Auxiliary step-level penalties & premature answer hard constraint (Section 4.2, Table 3):
       - Format violation: parse_error_penalty (-0.1)
       - Duplicate search: dup_search_penalty (-0.01)
       - Premature answer: R_outcome(tau) = 0 and trace truncation at that step
  6. Hybrid action-level GRPO advantage (Eq. 17-18):
       A_outcome_i = (R(tau_i) - mean) / (std + eta)
       A_total_{i,j} = A_outcome_i + Omega * r_proc_{i,j}
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from environment.fact_clustering import FactClusterer, Triple, triple_to_key


@dataclass
class ProcessSupervisionConfig:
    """Hyperparameters matching Paper Table 3."""

    omega: float = 0.5                         # Aggregation weight \Omega (Eq. 18)
    alpha: float = 0.2                         # Search-Assert credit attribution \alpha (Eq. 15-16)
    beta_eps: float = 0.5                      # Beta prior smoothing \epsilon (Eq. 10)
    success_threshold: float = 1.0             # Threshold to binarize trajectory outcome
    parse_error_penalty: float = -0.1          # Format / JSON parse violation penalty (Table 3)
    dup_search_penalty: float = -0.01          # Repetitive search query penalty (Table 3)
    prior_center_at_group: bool = True         # Center Beta prior at group baseline P_group
    new_fact_bonus: float = 0.0                # Optional exploration bonus (0.0 = pure PBRS)
    new_fact_bonus_cap: int = 3
    enforce_nonempty_fact_store: bool = False  # Require non-empty fact store before Answer


@dataclass
class StepRecord:
    action_type: str                           # "search" | "assert" | "answer" | "unknown"
    parse_ok: bool = True
    assert_format_error: bool = False
    search_query: str = ""                     # Normalized search query (if action == "search")
    search_failed: bool = False
    observation_empty: bool = True
    fact_store_size_before: int = 0
    asserted_triples: List[Triple] = field(default_factory=list)
    answer_empty: bool = False


@dataclass
class TraceRecord:
    trace_id: str
    prompt_uid: str
    raw_outcome_reward: float                  # Answer-level F1 score
    outcome_em: float                          # Exact Match (0.0 or 1.0) for diagnostics
    steps: List[StepRecord]
    gold_facts: Optional[List[Triple]] = None


def parse_gold_facts(raw: Any) -> List[Triple]:
    """Parse optional reference triples for diagnostic recall tracking (Figure 2b)."""
    if raw is None:
        return []
    items = list(raw) if isinstance(raw, (list, tuple)) else [raw]
    out: Dict[str, Triple] = {}
    for g in items:
        if isinstance(g, (list, tuple)) and len(g) >= 3:
            t: Triple = (str(g[0]).strip(), str(g[1]).strip(), str(g[2]).strip())
        elif isinstance(g, str):
            parts = [p.strip() for p in g.split(",")]
            if len(parts) < 3:
                continue
            t = (parts[0], ",".join(parts[1:-1]).strip(), parts[-1])
        else:
            continue
        if all(t):
            out[triple_to_key(t)] = t
    return list(out.values())


def _find_causal_search_step(
    steps: List[StepRecord],
    assert_idx: int,
    first_search_idx_by_query: Dict[str, int],
) -> Optional[int]:
    """
    Find the causal preceding SEARCH step t' < t that yielded the observation for `assert_idx`.
    Maps repeated queries back to their first occurrence to prevent duplicate-search reward hacking.
    """
    qkey = ""
    for k in range(assert_idx - 1, -1, -1):
        if steps[k].action_type == "search" and not steps[k].search_failed:
            qkey = steps[k].search_query.strip()
            if qkey:
                break
    if qkey and qkey in first_search_idx_by_query:
        return first_search_idx_by_query[qkey]
    for k in range(assert_idx - 1, -1, -1):
        if steps[k].action_type == "search":
            return k
    return None


def compute_group_advantages(
    traces: List[TraceRecord],
    clusterer: FactClusterer,
    cfg: ProcessSupervisionConfig,
) -> Tuple[Dict[str, List[float]], Dict[str, float], Dict[str, int], Dict[str, float]]:
    """
    Compute per-step total advantages A_total_{i,j} for all trajectories grouped by `prompt_uid`.

    Returns:
      - step_advantages_by_trace : trace_id -> list of A_total for each kept step j
      - effective_outcomes       : trace_id -> outcome reward after hard constraints
      - trunc_lengths            : trace_id -> effective step count (truncated on premature answer)
      - metrics                  : aggregated group/rollout diagnostics
    """
    groups: Dict[str, List[TraceRecord]] = {}
    for tr in traces:
        groups.setdefault(tr.prompt_uid, []).append(tr)

    step_advantages_by_trace: Dict[str, List[float]] = {}
    effective_outcomes: Dict[str, float] = {}
    trunc_lengths: Dict[str, int] = {}

    # Diagnostics
    group_sizes: List[int] = []
    cluster_counts: List[int] = []
    trace_outcomes: List[float] = []
    trace_ems: List[float] = []
    trace_final_potentials: List[float] = []
    trace_proc_adv_means: List[float] = []
    trace_assert_triple_cnts: List[float] = []
    trace_precisions: List[float] = []
    trace_recalls: List[float] = []
    total_steps = 0
    format_error_steps = 0
    dup_search_steps = 0
    premature_answer_traces = 0

    for _prompt_uid, group_traces in groups.items():
        group_sizes.append(len(group_traces))

        # Step 1: Apply premature-answer hard constraint & determine effective trace length
        outcomes: List[float] = []
        successes: List[float] = []
        for tr in group_traces:
            r_out = float(tr.raw_outcome_reward)
            trunc_len = len(tr.steps)
            premature = False
            for si, st in enumerate(tr.steps):
                if st.action_type == "answer":
                    bad_ans = st.answer_empty or st.observation_empty
                    if cfg.enforce_nonempty_fact_store and st.fact_store_size_before == 0:
                        bad_ans = True
                    if bad_ans:
                        premature = True
                        trunc_len = si + 1
                        break
            if premature:
                r_out = 0.0
                premature_answer_traces += 1

            effective_outcomes[tr.trace_id] = r_out
            trunc_lengths[tr.trace_id] = trunc_len
            outcomes.append(r_out)
            successes.append(1.0 if r_out >= cfg.success_threshold else 0.0)
            trace_outcomes.append(r_out)
            trace_ems.append(float(tr.outcome_em))

        # Step 2: Outcome advantage A_outcome_i (Eq. 17) & group baseline P_group
        if len(outcomes) <= 1:
            mean_r, std_r = 0.0, 1.0
        else:
            arr = np.asarray(outcomes, dtype=np.float32)
            mean_r = float(np.mean(arr))
            std_r = float(np.std(arr, ddof=0))
        eta = 1e-6

        n_group = float(len(successes))
        s_group = float(sum(successes))
        p_group = (s_group / n_group) if n_group > 0 else 0.0
        has_group_variance = (0.0 < s_group < n_group)

        outcome_advs = {
            tr.trace_id: float((r_out - mean_r) / (std_r + eta))
            for tr, r_out in zip(group_traces, outcomes)
        }

        # Step 3: Two-stage semantic clustering over all valid asserted facts in the group
        all_group_triples: List[Triple] = []
        for tr in group_traces:
            n_keep = trunc_lengths[tr.trace_id]
            for st in tr.steps[:n_keep]:
                if st.action_type == "assert" and not st.observation_empty and st.asserted_triples:
                    all_group_triples.extend(st.asserted_triples)
        clusters = clusterer.cluster(all_group_triples)
        cluster_counts.append(len(clusters))

        # Map each trace to the set of semantic clusters present in its Fact Store
        trace_cluster_sets: Dict[str, set[int]] = {}
        for tr in group_traces:
            n_keep = trunc_lengths[tr.trace_id]
            cset: set[int] = set()
            for st in tr.steps[:n_keep]:
                if st.action_type == "assert" and not st.observation_empty:
                    for t in st.asserted_triples:
                        cid = clusterer.assign_cluster_id(t, clusters)
                        if cid is not None:
                            cset.add(cid)
            trace_cluster_sets[tr.trace_id] = cset

        # Step 4: Bayesian cluster utility V(C_k) = P(C_k) - P_group (Eq. 10-12)
        vk_by_cluster: Dict[int, float] = {}
        if has_group_variance:
            for ci in range(len(clusters)):
                n_k = 0
                s_k = 0.0
                for tr, succ in zip(group_traces, successes):
                    if ci in trace_cluster_sets[tr.trace_id]:
                        n_k += 1
                        s_k += succ
                if n_k == 0:
                    continue
                if cfg.prior_center_at_group:
                    # Empirical-Bayes Beta(2*eps*P_group, 2*eps*(1-P_group)) prior:
                    # identical to Eq. (10) at P_group=0.5, strictly sign-consistent for all P_group.
                    p_ck = (s_k + 2.0 * cfg.beta_eps * p_group) / (float(n_k) + 2.0 * cfg.beta_eps)
                else:
                    p_ck = (s_k + cfg.beta_eps) / (float(n_k) + 2.0 * cfg.beta_eps)
                vk_by_cluster[ci] = float(p_ck - p_group)

        # Step 5: PBRS potential shaping (Eq. 13-14), Search-Assert redistribution (Eq. 15-16), & penalties
        for tr in group_traces:
            n_steps = trunc_lengths[tr.trace_id]
            kept_steps = tr.steps[:n_steps]
            total_steps += n_steps
            proc_rewards = [0.0] * n_steps
            seen_clusters: set[int] = set()
            seen_queries: set[str] = set()
            seen_triples_bonus: set[str] = set()
            phi_prev = 0.0
            raw_triple_cnt = 0

            first_search_idx_by_query: Dict[str, int] = {}
            for si, st in enumerate(kept_steps):
                if st.action_type == "search" and not st.search_failed and st.search_query:
                    if st.search_query not in first_search_idx_by_query:
                        first_search_idx_by_query[st.search_query] = si

            for si, st in enumerate(kept_steps):
                # PBRS on Assert actions
                if st.action_type == "assert" and not st.observation_empty and st.asserted_triples:
                    raw_triple_cnt += len(st.asserted_triples)
                    for t in st.asserted_triples:
                        cid = clusterer.assign_cluster_id(t, clusters)
                        if cid is not None:
                            seen_clusters.add(cid)
                    sum_v = sum(vk_by_cluster.get(cid, 0.0) for cid in seen_clusters)
                    phi_new = math.tanh(sum_v)
                    r_shape = phi_new - phi_prev
                    phi_prev = phi_new

                    # Optional exploration bonus for first `new_fact_bonus_cap` unique triples
                    step_bonus = 0.0
                    if cfg.new_fact_bonus > 0.0 and cfg.new_fact_bonus_cap > 0:
                        remaining = max(0, cfg.new_fact_bonus_cap - len(seen_triples_bonus))
                        new_cnt = 0
                        for t in st.asserted_triples:
                            tk = triple_to_key(t)
                            if tk not in seen_triples_bonus:
                                seen_triples_bonus.add(tk)
                                new_cnt += 1
                        if remaining > 0 and new_cnt > 0:
                            step_bonus = cfg.new_fact_bonus * min(remaining, new_cnt)

                    total_assert_signal = r_shape + step_bonus
                    # Eq. (15) & (16): redistribute alpha to causal Search, (1 - alpha) to Assert
                    proc_rewards[si] += (1.0 - cfg.alpha) * total_assert_signal
                    search_idx = _find_causal_search_step(kept_steps, si, first_search_idx_by_query)
                    if search_idx is not None:
                        proc_rewards[search_idx] += cfg.alpha * total_assert_signal

                # Auxiliary penalty (1): Format violations
                if (not st.parse_ok) or st.assert_format_error:
                    proc_rewards[si] += cfg.parse_error_penalty
                    format_error_steps += 1

                # Auxiliary penalty (2): Repetitive searches
                if st.action_type == "search" and not st.search_failed and st.search_query:
                    if st.search_query in seen_queries:
                        proc_rewards[si] += cfg.dup_search_penalty
                        dup_search_steps += 1
                    else:
                        seen_queries.add(st.search_query)

            # Step 6: Hybrid total advantage A_total_{i,j} = A_outcome_i + Omega * r_proc_{i,j} (Eq. 18)
            a_out = outcome_advs[tr.trace_id]
            step_advantages_by_trace[tr.trace_id] = [
                float(a_out + cfg.omega * r_proc) for r_proc in proc_rewards
            ]

            trace_final_potentials.append(float(phi_prev))
            trace_proc_adv_means.append(float(np.mean(proc_rewards)) if proc_rewards else 0.0)
            trace_assert_triple_cnts.append(float(raw_triple_cnt))

            # Optional reference fact precision/recall diagnostics (Figure 2b)
            if tr.gold_facts:
                pred_tris = [clusters[cid]["rep"] for cid in sorted(seen_clusters)]
                if pred_tris:
                    matched_p = sum(
                        1 for pt in pred_tris if any(clusterer.are_equivalent(pt, gt) for gt in tr.gold_facts)
                    )
                    trace_precisions.append(matched_p / len(pred_tris))
                else:
                    trace_precisions.append(0.0)
                matched_g = sum(
                    1 for gt in tr.gold_facts if any(clusterer.are_equivalent(pt, gt) for pt in pred_tris)
                )
                trace_recalls.append(matched_g / len(tr.gold_facts))

    denom_steps = float(max(total_steps, 1))
    denom_traces = float(max(len(traces), 1))
    metrics = {
        "factagent/outcome_f1_mean": float(np.mean(trace_outcomes)) if trace_outcomes else 0.0,
        "factagent/outcome_em_mean": float(np.mean(trace_ems)) if trace_ems else 0.0,
        "factagent/final_potential_mean": float(np.mean(trace_final_potentials)) if trace_final_potentials else 0.0,
        "factagent/process_reward_mean": float(np.mean(trace_proc_adv_means)) if trace_proc_adv_means else 0.0,
        "factagent/assert_triples_per_trace": float(np.mean(trace_assert_triple_cnts)) if trace_assert_triple_cnts else 0.0,
        "factagent/cluster_cnt_mean": float(np.mean(cluster_counts)) if cluster_counts else 0.0,
        "factagent/format_error_frac": float(format_error_steps) / denom_steps,
        "factagent/dup_search_frac": float(dup_search_steps) / denom_steps,
        "factagent/premature_answer_frac": float(premature_answer_traces) / denom_traces,
        "factagent/prompt_group_size_mean": float(np.mean(group_sizes)) if group_sizes else 0.0,
        "factagent/triple_precision_mean": float(np.mean(trace_precisions)) if trace_precisions else 0.0,
        "factagent/triple_recall_mean": float(np.mean(trace_recalls)) if trace_recalls else 0.0,
    }
    return step_advantages_by_trace, effective_outcomes, trunc_lengths, metrics
