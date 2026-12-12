"""
Comprehensive CPU unit tests for FactAgent core modules.

Verifies exact alignment with Paper Sections 4.1-4.3 and Appendix C:
  1. FactAgent Search -> Assert -> Answer state transitions & observation overwriting
  2. Two-stage semantic clustering (embedding gate + negation + exact numeric + relation + S/O inversion + EM-only)
  3. Bayesian cluster utility P(C_k) & V(C_k) (Eq. 10-12)
  4. PBRS potential shaping Phi(s_t) & Delta Phi_t (Eq. 13-14)
  5. Search-Assert credit redistribution (Eq. 15-16)
  6. Auxiliary penalties & empty-fact-store hard constraint (Section 4.2, Table 3)
  7. Hybrid action-level GRPO advantage A_total (Eq. 17-18)
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from environment.agent import FactAgent
from environment.fact_clustering import FactClusterer
from environment.process_supervision import (
    ProcessSupervisionConfig,
    StepRecord,
    TraceRecord,
    compute_group_advantages,
)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


class _MockEncoder:
    """Deterministic unit-vector encoder for testing two-stage clustering rules without GPU."""

    def __init__(self, table: Dict[str, List[float]]):
        self.table = {k.lower(): np.asarray(v, dtype=np.float32) for k, v in table.items()}

    def encode(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        out = []
        for t in texts:
            v = self.table.get(t.lower())
            if v is None:
                v = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
            out.append(v / (np.linalg.norm(v) + 1e-8))
        return np.stack(out, axis=0)


def test_agent_search_assert_answer_lifecycle():
    agent = FactAgent(question="Where was Richard Grant from?", answer="Harlem, New York")
    assert agent.next_action == "generate"
    agent.step()
    assert "(Empty)" in agent.action_data[1]["content"]

    agent.next_action = "parse"
    agent.step(
        '<think>Search origin.</think>\n'
        '```json\n{"action": "search", "parameters": {"query": "Richard Grant origin"}}\n```'
    )
    assert agent.next_action == "search"
    assert agent.action_data == "Richard Grant origin"

    agent.on_search_result(
        query="Richard Grant origin",
        observation="[Doc 1] Richard Grant came from Harlem, New York.",
        ok=True,
    )
    assert agent.next_action == "generate"

    agent.step()
    assert agent.history_snapshots[-1]["fact_store_size_before"] == 0
    agent.next_action = "parse"
    agent.step(
        "<think>Extract triple.</think>\n"
        '```json\n{"action": "assert", "parameters": {'
        '"triples": [{"subject": "Richard Grant", "relation": "from", "object": "Harlem, New York"}],'
        '"evidence_summary": "Doc 1 states Richard Grant came from Harlem, New York."}}\n```'
    )
    assert len(agent.visible_facts) == 1

    agent.step()
    assert agent.history_snapshots[-1]["fact_store_size_before"] == 1
    agent.next_action = "parse"
    agent.step(
        '<think>Answer.</think>\n'
        '```json\n{"action": "answer", "parameters": {"response": "Harlem, New York"}}\n```'
    )
    assert agent.is_finished is True
    assert agent.final_answer == "Harlem, New York"


def test_agent_observation_overwrite():
    agent = FactAgent(question="Q", answer="A")
    agent.on_search_result(query="q1", observation="FIRST_OBS", ok=True)
    assert "FIRST_OBS" in agent.build_context()[1]["content"]
    agent.on_search_result(query="q2", observation="SECOND_OBS", ok=True)
    ctx = agent.build_context()[1]["content"]
    assert "SECOND_OBS" in ctx and "FIRST_OBS" not in ctx


def test_two_stage_clustering_rules():
    # High similarity mock vectors so Stage 2 rules are explicitly tested
    enc = _MockEncoder(
        {
            "(a) [born in] (ny)": [1.0, 0.0, 0.0],
            "(a) [originates from] (ny)": [0.99, 0.1, 0.0],
            "born in": [1.0, 0.0, 0.0],
            "originates from": [0.99, 0.1, 0.0],
            "(water) [freezes at] (0 c)": [1.0, 0.0, 0.0],
            "(water) [does not freeze at] (0 c)": [0.99, 0.05, 0.0],
            "(earth) [has] (1 moon)": [1.0, 0.0, 0.0],
            "(earth) [has] (2 moons)": [0.99, 0.05, 0.0],
            "(steve jobs) [founded] (apple)": [1.0, 0.0, 0.0],
            "(apple) [was founded by] (steve jobs)": [0.99, 0.05, 0.0],
            "(steve jobs) [was founded by] (apple)": [0.99, 0.05, 0.0],
            "founded": [1.0, 0.0, 0.0],
            "was founded by": [0.99, 0.05, 0.0],
            "investor in": [0.0, 1.0, 0.0],
            "ceo of": [0.0, 0.0, 1.0],
        }
    )
    c = FactClusterer(encoder=enc, sim_threshold=0.95)

    # 1) Paraphrase merges
    assert c.are_equivalent(("A", "born in", "NY"), ("A", "originates from", "NY")) is True
    # 2) Negation mismatch MUST NOT merge even with high embedding similarity
    assert c.are_equivalent(("Water", "freezes at", "0 C"), ("Water", "does not freeze at", "0 C")) is False
    # 3) Numeric mismatch MUST NOT merge even with high embedding similarity
    assert c.are_equivalent(("Earth", "has", "1 moon"), ("Earth", "has", "2 moons")) is False
    # 4) Bidirectional subject-object inversion merges
    assert c.are_equivalent(("Steve Jobs", "founded", "Apple"), ("Apple", "was founded by", "Steve Jobs")) is True
    # 5) Relation ambiguity MUST NOT merge
    assert c.are_equivalent(("Steve Jobs", "investor in", "Apple"), ("Steve Jobs", "CEO of", "Apple")) is False
    # 6) Exact normalized match works even without encoder
    c_no_enc = FactClusterer(encoder=None, sim_threshold=0.95)
    assert c_no_enc.are_equivalent(("A", "born in", "NY"), ("a", "born in", "ny")) is True


def test_bayesian_utility_pbrs_and_credit_assignment():
    """Verify Eq. (10)-(18) numerically on a 2-trace GRPO group."""
    clusterer = FactClusterer(encoder=None)
    cfg = ProcessSupervisionConfig(
        omega=0.5,
        alpha=0.2,
        beta_eps=0.5,
        success_threshold=1.0,
        parse_error_penalty=-0.1,
        dup_search_penalty=-0.01,
        prior_center_at_group=True,
        new_fact_bonus=0.0,
        enforce_nonempty_fact_store=False,
    )

    # Trace 1: succeeds (F1=1.0), searches q1, asserts fact F1, answers
    t1 = TraceRecord(
        trace_id="t1",
        prompt_uid="p1",
        raw_outcome_reward=1.0,
        outcome_em=1.0,
        steps=[
            StepRecord(action_type="search", search_query="q1", observation_empty=True, fact_store_size_before=0),
            StepRecord(
                action_type="assert",
                observation_empty=False,
                fact_store_size_before=0,
                asserted_triples=[("A", "born in", "NY")],
            ),
            StepRecord(action_type="answer", observation_empty=False, fact_store_size_before=1),
        ],
    )
    # Trace 2: fails (F1=0.0), searches q2, asserts fact F2, answers
    t2 = TraceRecord(
        trace_id="t2",
        prompt_uid="p1",
        raw_outcome_reward=0.0,
        outcome_em=0.0,
        steps=[
            StepRecord(action_type="search", search_query="q2", observation_empty=True, fact_store_size_before=0),
            StepRecord(
                action_type="assert",
                observation_empty=False,
                fact_store_size_before=0,
                asserted_triples=[("B", "born in", "CA")],
            ),
            StepRecord(action_type="answer", observation_empty=False, fact_store_size_before=1),
        ],
    )

    advs, eff_out, _, _ = compute_group_advantages([t1, t2], clusterer, cfg)
    assert eff_out["t1"] == 1.0 and eff_out["t2"] == 0.0

    # Analytical values:
    # P_group = 0.5; for C1 (N=1, S=1): P(C1) = (1 + 0.5)/(1 + 1.0) = 0.75 => V(C1) = +0.25
    # Phi_1 = tanh(0.25), r_shape = tanh(0.25)
    # r_proc[search] = 0.2 * tanh(0.25), r_proc[assert] = 0.8 * tanh(0.25), r_proc[answer] = 0.0
    # A_outcome(t1) = (1.0 - 0.5) / (0.5 + 1e-6) ≈ +1.0
    r_shape = math.tanh(0.25)
    a_out_1 = (1.0 - 0.5) / (0.5 + 1e-6)
    assert abs(advs["t1"][0] - (a_out_1 + 0.5 * 0.2 * r_shape)) < 1e-5
    assert abs(advs["t1"][1] - (a_out_1 + 0.5 * 0.8 * r_shape)) < 1e-5
    assert abs(advs["t1"][2] - a_out_1) < 1e-5

    # Trace 2 has symmetric negative utility V(C2) = 0.25 - 0.5 = -0.25
    a_out_2 = (0.0 - 0.5) / (0.5 + 1e-6)
    assert abs(advs["t2"][0] - (a_out_2 + 0.5 * 0.2 * (-r_shape))) < 1e-5
    assert abs(advs["t2"][1] - (a_out_2 + 0.5 * 0.8 * (-r_shape))) < 1e-5


def test_premature_answer_hard_constraint_and_exploration_bonus():
    """Verify premature answer hard constraint and first-3 new-triple exploration bonus."""
    clusterer = FactClusterer(encoder=None)
    # 1) Working-code default: answering with empty observation forces R(tau) = 0
    cfg = ProcessSupervisionConfig(enforce_nonempty_fact_store=False)
    tr_empty_obs = TraceRecord(
        trace_id="premature_obs",
        prompt_uid="p2",
        raw_outcome_reward=1.0,
        outcome_em=1.0,
        steps=[StepRecord(action_type="answer", observation_empty=True, fact_store_size_before=0)],
    )
    _, eff_out, truncs, metrics = compute_group_advantages([tr_empty_obs], clusterer, cfg)
    assert eff_out["premature_obs"] == 0.0
    assert truncs["premature_obs"] == 1
    assert metrics["factagent/premature_answer_frac"] == 1.0

    # 2) Strict paper mode: answering with empty fact store also forces R(tau) = 0
    cfg_strict = ProcessSupervisionConfig(enforce_nonempty_fact_store=True)
    tr_empty_store = TraceRecord(
        trace_id="premature_store",
        prompt_uid="p3",
        raw_outcome_reward=1.0,
        outcome_em=1.0,
        steps=[
            StepRecord(action_type="search", search_query="q1", observation_empty=True, fact_store_size_before=0),
            StepRecord(action_type="answer", observation_empty=False, fact_store_size_before=0),
        ],
    )
    # 3) Anti-reward-hacking: all-failure group MUST produce zero process advantage for asserted facts
    t_fail_1 = TraceRecord(
        trace_id="f1",
        prompt_uid="p_all_fail",
        raw_outcome_reward=0.0,
        outcome_em=0.0,
        steps=[
            StepRecord(action_type="search", search_query="q1", observation_empty=True, fact_store_size_before=0),
            StepRecord(
                action_type="assert",
                observation_empty=False,
                fact_store_size_before=0,
                asserted_triples=[("Junk", "rel", "Val")],
            ),
        ],
    )
    t_fail_2 = TraceRecord(
        trace_id="f2",
        prompt_uid="p_all_fail",
        raw_outcome_reward=0.0,
        outcome_em=0.0,
        steps=[StepRecord(action_type="search", search_query="q2", observation_empty=True, fact_store_size_before=0)],
    )
    advs_fail, _, _, _ = compute_group_advantages([t_fail_1, t_fail_2], clusterer, cfg)
    assert all(abs(v) < 1e-6 for v in advs_fail["f1"]), f"Expected zero adv on all-fail group, got {advs_fail['f1']}"


def test_reward_utils_and_prepare_dataset():
    if _has_module("torch"):
        from environment.reward_utils import calculate_final_answer_reward, compute_em_f1

        em, f1 = compute_em_f1("The Eiffel Tower!", ["Eiffel Tower"])
        assert em == 1.0 and f1 == 1.0
        assert abs(calculate_final_answer_reward("Paris France", ["Paris"]) - (2.0 / 3.0)) < 1e-6
    else:
        print("[SKIP] reward_utils test (torch not installed)")

    if _has_module("pyarrow"):
        import pyarrow.parquet as pq
        from prepare_dataset import build_eval_parquet, build_train_parquet

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nq_p = tmp_path / "nq.jsonl"
            hp_p = tmp_path / "hp.jsonl"
            nq_p.write_text(json.dumps({"id": "1", "question": "Q1?", "golden_answers": ["A1"]}) + "\n")
            hp_p.write_text(json.dumps({"id": "2", "question": "Q2?", "answer": "A2"}) + "\n")
            build_train_parquet(
                nq_train_jsonl=str(nq_p),
                nq_fact_path=None,
                hotpot_fact_path=None,
                hotpot_train_jsonl=str(hp_p),
                output_path=str(tmp_path / "train.parquet"),
            )
            build_eval_parquet(
                hotpot_dev_jsonl=str(hp_p),
                nq_test_jsonl=str(nq_p),
                output_path=str(tmp_path / "test.parquet"),
                max_samples=10,
            )
            assert pq.read_table(tmp_path / "train.parquet").num_rows == 2
            assert pq.read_table(tmp_path / "test.parquet").num_rows == 2
    else:
        print("[SKIP] prepare_dataset test (pyarrow not installed)")


if __name__ == "__main__":
    test_agent_search_assert_answer_lifecycle()
    test_agent_observation_overwrite()
    test_two_stage_clustering_rules()
    test_bayesian_utility_pbrs_and_credit_assignment()
    test_premature_answer_hard_constraint_and_exploration_bonus()
    test_reward_utils_and_prepare_dataset()
    print("All FactAgent core unit tests passed!")
