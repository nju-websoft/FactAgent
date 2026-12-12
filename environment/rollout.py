"""
Custom VERL Rollout for FactAgent (Multi-Turn Search-Assert-Answer + Trace-Splitting).

Orchestrates:
  1. Batched multi-turn vLLM generation and HTTP dense retrieval over FactAgent instances.
  2. Group-level Bayesian fact utility estimation & PBRS process supervision
     (via `environment/fact_clustering.py` and `environment/process_supervision.py`).
  3. Action-level trace-splitting into VERL `DataProto` with precomputed step advantages.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
from vllm import SamplingParams

from verl import DataProto
from verl.workers.rollout.vllm_rollout import vLLMRollout

from environment.agent import FactAgent
from environment.fact_clustering import FactClusterer, Triple
from environment.process_supervision import (
    ProcessSupervisionConfig,
    StepRecord,
    TraceRecord,
    compute_group_advantages,
    parse_gold_facts,
)
from environment.reward_utils import calculate_final_answer_reward, compute_em_f1


class HTTPRetrieverClient:
    """Lightweight HTTP client for `environment/retriever_server.py` (/search)."""

    def __init__(
        self,
        *,
        url: str,
        batch_size: int = 32,
        max_retries: int = 8,
        timeout_connect_s: float = 5.0,
        timeout_read_s: float = 180.0,
    ):
        self.url = str(url)
        self.batch_size = max(1, int(batch_size))
        self.max_retries = max(1, int(max_retries))
        self.timeout_connect_s = float(timeout_connect_s)
        self.timeout_read_s = float(timeout_read_s)
        self._session = requests.Session()
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats: Dict[str, Any] = {
            "req_cnt": 0,
            "req_ok": 0,
            "req_fail": 0,
            "req_timeout": 0,
            "subq_cnt": 0,
            "subq_fail": 0,
            "t_req_sum_s": 0.0,
            "last_error": "",
        }

    def search(self, queries: List[str], num: int = 3) -> Tuple[List[List[Dict[str, str]]], List[Any]]:
        all_results: List[List[Dict[str, str]]] = []
        all_scores: List[Any] = []
        for i in range(0, len(queries), self.batch_size):
            sub_queries = queries[i : i + self.batch_size]
            self.stats["subq_cnt"] += len(sub_queries)
            ok = False
            for attempt in range(self.max_retries):
                try:
                    t0 = time.time()
                    self.stats["req_cnt"] += 1
                    resp = self._session.post(
                        self.url,
                        json={"queries": sub_queries, "topk": int(num)},
                        timeout=(self.timeout_connect_s, self.timeout_read_s),
                    )
                    self.stats["t_req_sum_s"] += time.time() - t0
                    resp.raise_for_status()
                    data = resp.json()
                    if "result" not in data:
                        raise ValueError("Missing 'result' in retriever response")
                    for res_str in data["result"]:
                        all_results.append([{"contents": res_str}])
                    raw_scores = data.get("raw_scores")
                    all_scores.extend(raw_scores if raw_scores else [None] * len(sub_queries))
                    self.stats["req_ok"] += 1
                    ok = True
                    break
                except requests.exceptions.Timeout as e:
                    self.stats["req_timeout"] += 1
                    self.stats["last_error"] = f"timeout: {e}"
                except Exception as e:
                    self.stats["req_fail"] += 1
                    self.stats["last_error"] = str(e)
                if attempt < self.max_retries - 1:
                    time.sleep(min(10.0, float(2**attempt)))

            if not ok:
                self.stats["subq_fail"] += len(sub_queries)
                all_results.extend([[{"contents": ""}] for _ in sub_queries])
                all_scores.extend([None] * len(sub_queries))
        return all_results, all_scores


def _cfg_bool(engine_kwargs: Dict[str, Any], key: str, env_key: str, default: bool) -> bool:
    if key in engine_kwargs and engine_kwargs[key] is not None:
        v = engine_kwargs[key]
        return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "y")
    env_val = os.environ.get(env_key)
    if env_val is not None:
        return str(env_val).strip().lower() in ("1", "true", "yes", "y")
    return default


def _cfg_float(engine_kwargs: Dict[str, Any], key: str, env_key: str, default: float) -> float:
    if key in engine_kwargs and engine_kwargs[key] is not None:
        return float(engine_kwargs[key])
    env_val = os.environ.get(env_key)
    if env_val is not None:
        return float(env_val)
    return float(default)


class FactAgentRollout(vLLMRollout):
    """VERL rollout implementing FactAgent multi-turn interaction & dense process supervision."""

    def __init__(self, config, model_config, device_mesh):
        super().__init__(config, model_config, device_mesh)
        engine_kwargs = getattr(self.config, "engine_kwargs", {}) or {}

        # Retriever HTTP client
        url = os.environ.get("FACT_STORE_RETRIEVER_URL")
        if not url:
            host = str(engine_kwargs.get("fact_store_retriever_host", "127.0.0.1"))
            port = int(engine_kwargs.get("fact_store_retriever_base_port", 8085))
            url = f"http://{host}:{port}/search"

        self.retriever = HTTPRetrieverClient(
            url=url,
            batch_size=int(engine_kwargs.get("fact_store_retriever_batch_size", 32)),
            max_retries=int(engine_kwargs.get("fact_store_retriever_max_retries", 8)),
            timeout_connect_s=float(engine_kwargs.get("fact_store_retriever_timeout_connect_s", 5.0)),
            timeout_read_s=float(engine_kwargs.get("fact_store_retriever_timeout_read_s", 180.0)),
        )

        # E5 semantic clustering encoder
        self.reward_encoder = None
        encoder_path = (
            engine_kwargs.get("fact_store_reward_encoder_path")
            or os.environ.get("E5_MODEL_PATH")
        )
        if encoder_path:
            try:
                from simple_retrieval import Encoder

                self.reward_encoder = Encoder(
                    model_name="e5",
                    model_path=str(encoder_path),
                    pooling_method="mean",
                    max_length=512,
                    use_fp16=True,
                )
            except Exception as e:
                print(
                    f"[FactAgentRollout] WARNING: Failed to load E5 encoder ({e}); semantic clustering disabled.",
                    flush=True,
                )
        else:
            print(
                "[FactAgentRollout] WARNING: No E5 encoder path provided "
                "(set fact_store_reward_encoder_path or E5_MODEL_PATH); semantic clustering disabled.",
                flush=True,
            )

        self._rollout_step = 0

    def _get_tokenizer(self):
        if hasattr(self.inference_engine, "tokenizer"):
            return self.inference_engine.tokenizer
        if hasattr(self.inference_engine, "get_tokenizer"):
            return self.inference_engine.get_tokenizer()
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.model_config.path, trust_remote_code=True)

    @staticmethod
    def _extract_non_tensor_fields(
        prompts: DataProto,
        prompts_text: List[str],
    ) -> Tuple[List[str], List[Any], List[Any]]:
        non_tensor = getattr(prompts, "non_tensor_batch", {}) or {}
        mi = non_tensor.get("meta_info", None)
        rm = non_tensor.get("reward_model", None)
        n = len(prompts_text)

        questions: List[str] = []
        answers: List[Any] = []
        gold_facts_list: List[Any] = []

        for i in range(n):
            # Question
            q = ""
            for k in ("question", "questions", "query", "prompt_text"):
                if k in non_tensor and non_tensor[k][i]:
                    q = str(non_tensor[k][i]).strip()
                    break
            if not q and mi is not None and isinstance(mi[i], dict) and mi[i].get("question"):
                q = str(mi[i]["question"]).strip()
            questions.append(q or str(prompts_text[i]))

            # Ground-truth answer(s)
            ans: Any = ""
            if rm is not None and isinstance(rm[i], dict) and rm[i].get("ground_truth"):
                ans = rm[i]["ground_truth"]
            else:
                for k in ("answer", "answers", "gold_answer", "gold_answers", "ground_truth"):
                    if k in non_tensor and non_tensor[k][i] is not None:
                        ans = non_tensor[k][i]
                        break
                if not ans and mi is not None and isinstance(mi[i], dict):
                    for kk in ("answer", "gold_answer", "gold_answers", "ground_truth"):
                        if mi[i].get(kk):
                            ans = mi[i][kk]
                            break
            answers.append(ans)

            # Optional reference facts (diagnostic only)
            gf = None
            if "gold_facts" in non_tensor:
                gf = non_tensor["gold_facts"][i]
            elif mi is not None and isinstance(mi[i], dict) and "gold_facts" in mi[i]:
                gf = mi[i].get("gold_facts")
            gold_facts_list.append(gf)

        return questions, answers, gold_facts_list

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        self._rollout_step += 1
        engine_kwargs = getattr(self.config, "engine_kwargs", {}) or {}
        self.retriever.reset_stats()

        tokenizer = self._get_tokenizer()
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else pad_token_id

        input_ids = prompts.batch["input_ids"]
        prompts_text = tokenizer.batch_decode(input_ids, skip_special_tokens=True)
        questions, answers, gold_facts_list = self._extract_non_tensor_fields(prompts, prompts_text)

        prompt_uids = [hashlib.md5(q.strip().encode("utf-8")).hexdigest() for q in questions]
        non_tensor = getattr(prompts, "non_tensor_batch", {}) or {}
        in_uids = non_tensor.get("uid", None)
        if in_uids is None or len(in_uids) == 0:
            in_uids = np.array(prompt_uids, dtype=object)

        # Sampling & rollout parameters
        max_rounds = int(engine_kwargs.get("fact_store_max_rounds", 8))
        agent_max_steps = int(engine_kwargs.get("fact_store_agent_max_steps", max_rounds))
        step_max_tokens = int(engine_kwargs.get("fact_store_step_max_tokens", getattr(self.config, "response_length", 768)))
        vllm_gen_batch_size = max(1, int(engine_kwargs.get("fact_store_vllm_gen_batch_size", 64)))
        topk = int(engine_kwargs.get("fact_store_retriever_topk", 3))
        max_total_samples = engine_kwargs.get("fact_store_max_total_samples", None)
        if max_total_samples is not None:
            max_total_samples = int(max_total_samples)

        sampling_params = SamplingParams(
            temperature=float(getattr(self.config, "temperature", 0.7)),
            top_p=float(getattr(self.config, "top_p", 0.8)),
            max_tokens=step_max_tokens,
        )

        # Process supervision config (Paper Section 4.2 & Table 3)
        ps_cfg = ProcessSupervisionConfig(
            omega=_cfg_float(engine_kwargs, "fact_store_scheme6_omega", "FACTAGENT_OMEGA", 0.5),
            alpha=_cfg_float(engine_kwargs, "fact_store_scheme6_assert_to_search_ratio", "FACTAGENT_ALPHA", 0.2),
            beta_eps=_cfg_float(engine_kwargs, "fact_store_scheme6_winrate_eps", "FACTAGENT_BETA_EPS", 0.5),
            success_threshold=_cfg_float(engine_kwargs, "fact_store_scheme6_success_threshold", "FACTAGENT_SUCCESS_THRESHOLD", 1.0),
            parse_error_penalty=_cfg_float(engine_kwargs, "fact_store_scheme6_parse_error_proc_adv", "FACTAGENT_PARSE_ERROR_PENALTY", -0.1),
            dup_search_penalty=_cfg_float(engine_kwargs, "fact_store_scheme6_dup_search_penalty", "FACTAGENT_DUP_SEARCH_PENALTY", -0.01),
            prior_center_at_group=_cfg_bool(engine_kwargs, "fact_store_prior_center_at_group", "FACTAGENT_PRIOR_CENTER_AT_GROUP", True),
            new_fact_bonus=_cfg_float(engine_kwargs, "fact_store_new_fact_bonus", "FACTAGENT_NEW_FACT_BONUS", 0.0),
            new_fact_bonus_cap=int(engine_kwargs.get("fact_store_new_fact_bonus_cap", 3)),
            enforce_nonempty_fact_store=_cfg_bool(
                engine_kwargs, "fact_store_enforce_nonempty_fact_store", "FACTAGENT_ENFORCE_NONEMPTY_FACT_STORE", False
            ),
        )
        cluster_sim_threshold = _cfg_float(
            engine_kwargs, "fact_store_cluster_sim_threshold", "FACT_STORE_CLUSTER_SIM_THRESHOLD", 0.95
        )
        clusterer = FactClusterer(
            encoder=self.reward_encoder,
            sim_threshold=cluster_sim_threshold,
        )

        # -------- 1. Multi-turn Agent Rollout Loop --------
        agents = [
            FactAgent(
                question=q,
                answer=answers[i],
                gold_facts=gold_facts_list[i],
                max_steps=agent_max_steps,
            )
            for i, q in enumerate(questions)
        ]

        for _ in range(max_rounds):
            if all(a.is_finished for a in agents):
                break

            # Batched LLM generation
            gen_indices: List[int] = []
            batch_prompts: List[str] = []
            for i, a in enumerate(agents):
                if (not a.is_finished) and a.next_action == "generate":
                    a.step()
                    prompt_str = tokenizer.apply_chat_template(
                        a.action_data, tokenize=False, add_generation_prompt=True
                    )
                    batch_prompts.append(str(prompt_str))
                    gen_indices.append(i)

            if batch_prompts:
                responses_all: List[str] = []
                for st in range(0, len(batch_prompts), vllm_gen_batch_size):
                    outs = self.inference_engine.generate(
                        prompts=batch_prompts[st : st + vllm_gen_batch_size],
                        sampling_params=sampling_params,
                    )
                    for o in outs:
                        responses_all.append(o.outputs[0].text if hasattr(o, "outputs") else str(o))
                for idx, resp in zip(gen_indices, responses_all):
                    agents[idx].next_action = "parse"
                    agents[idx].step(resp)

            # Batched retrieval
            search_indices: List[int] = []
            queries: List[str] = []
            for i, a in enumerate(agents):
                if (not a.is_finished) and a.next_action == "search":
                    queries.append(str(a.action_data))
                    search_indices.append(i)

            if queries:
                results_batch, _ = self.retriever.search(queries, num=topk)
                last_err = str(self.retriever.stats.get("last_error", ""))
                for idx, q, docs in zip(search_indices, queries, results_batch):
                    if len(docs) == 1 and isinstance(docs[0], dict):
                        obs = str(docs[0].get("contents", "") or "")
                    else:
                        obs = "\n\n".join(f"[Doc {k + 1}] {d.get('contents', '')}" for k, d in enumerate(docs))
                    ok = bool(obs.strip())
                    agents[idx].on_search_result(query=q, observation=obs, ok=ok, reason=last_err)

        # -------- 2. Bayesian Fact Utility & Process Supervision --------
        trace_records: List[TraceRecord] = []
        for idx, agent in enumerate(agents):
            trace_id = f"{prompt_uids[idx]}::trace{idx}"
            raw_f1 = calculate_final_answer_reward(agent.final_answer or "", agent.answer)
            em_val, _ = compute_em_f1(agent.final_answer or "", agent.answer)

            steps: List[StepRecord] = []
            for snap in agent.history_snapshots:
                triples: List[Triple] = []
                for t in snap.get("assert_triples_raw", []) or []:
                    if isinstance(t, dict):
                        s_ = str(t.get("subject", "")).strip()
                        r_ = str(t.get("relation", "")).strip()
                        o_ = str(t.get("object", "")).strip()
                        if s_ and r_ and o_:
                            triples.append((s_, r_, o_))
                steps.append(
                    StepRecord(
                        action_type=str(snap.get("parsed_action", "unknown")),
                        parse_ok=bool(snap.get("parse_ok", True)),
                        assert_format_error=bool(snap.get("assert_format_error", False)),
                        search_query=str(snap.get("search_query", "")),
                        search_failed=bool(snap.get("search_failed", False)),
                        observation_empty=not bool(str(snap.get("observation", "")).strip()),
                        fact_store_size_before=int(snap.get("fact_store_size_before", 0)),
                        asserted_triples=triples,
                        answer_empty=bool(snap.get("answer_empty", False)),
                    )
                )

            trace_records.append(
                TraceRecord(
                    trace_id=trace_id,
                    prompt_uid=prompt_uids[idx],
                    raw_outcome_reward=float(raw_f1),
                    outcome_em=float(em_val),
                    steps=steps,
                    gold_facts=parse_gold_facts(agent.gold_facts),
                )
            )

        step_advs, effective_outcomes, trunc_lengths, ps_metrics = compute_group_advantages(trace_records, clusterer, ps_cfg)

        # -------- 3. Action-Level Trace Splitting into VERL DataProto --------
        device = prompts.batch["input_ids"].device
        prompt_length = int(getattr(self.config, "prompt_length", 6144))
        response_length = int(getattr(self.config, "response_length", 768))

        samples: List[Dict[str, Any]] = []
        action_counts = {"search": 0, "assert": 0, "answer": 0, "total": 0}

        for idx, agent in enumerate(agents):
            trace_id = f"{prompt_uids[idx]}::trace{idx}"
            adv_list = step_advs.get(trace_id, [])
            eff_out = effective_outcomes.get(trace_id, 0.0)
            input_uid = str(in_uids[idx]) if idx < len(in_uids) else prompt_uids[idx]
            kept_snaps = agent.history_snapshots[: trunc_lengths.get(trace_id, len(agent.history_snapshots))]

            for step_idx, snap in enumerate(kept_snaps):
                prompt_str = tokenizer.apply_chat_template(
                    snap["prompt_messages"], tokenize=False, add_generation_prompt=True
                )
                prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
                response_ids = tokenizer.encode(snap.get("response_text") or "", add_special_tokens=False)
                if not response_ids or response_ids[-1] != eos_token_id:
                    response_ids.append(eos_token_id)

                act = str(snap.get("parsed_action", "unknown"))
                action_counts["total"] += 1
                if act in action_counts:
                    action_counts[act] += 1

                samples.append(
                    {
                        "orig_uid": prompt_uids[idx],
                        "input_uid": input_uid,
                        "trace_id": trace_id,
                        "step_idx": step_idx,
                        "trace_steps_taken": len(agent.history_snapshots),
                        "trace_finished": agent.is_finished,
                        "prompt_ids": prompt_ids,
                        "response_ids": response_ids,
                        "advantage": float(adv_list[step_idx]) if step_idx < len(adv_list) else 0.0,
                        "outcome_reward": float(eff_out),
                    }
                )
                if max_total_samples is not None and len(samples) >= max_total_samples:
                    break
            if max_total_samples is not None and len(samples) >= max_total_samples:
                break

        if not samples:
            samples.append(
                {
                    "orig_uid": prompt_uids[0] if prompt_uids else "empty",
                    "input_uid": str(in_uids[0]) if len(in_uids) else "empty",
                    "trace_id": "empty::trace0",
                    "step_idx": 0,
                    "trace_steps_taken": 0,
                    "trace_finished": False,
                    "prompt_ids": [pad_token_id],
                    "response_ids": [eos_token_id],
                    "advantage": 0.0,
                    "outcome_reward": 0.0,
                }
            )

        bsz = len(samples)
        prompts_tensor = torch.full((bsz, prompt_length), pad_token_id, dtype=torch.long, device=device)
        prompt_attn = torch.zeros((bsz, prompt_length), dtype=torch.long, device=device)
        responses_tensor = torch.full((bsz, response_length), pad_token_id, dtype=torch.long, device=device)
        precomputed_rewards = torch.zeros((bsz, response_length), dtype=torch.float32, device=device)

        uids: List[str] = []
        response_lens: List[int] = []
        for i, s in enumerate(samples):
            p = s["prompt_ids"][-prompt_length:]
            r = s["response_ids"][:response_length]
            prompts_tensor[i, -len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
            prompt_attn[i, -len(p) :] = 1
            responses_tensor[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
            response_lens.append(len(r))

            # Unique UID prevents VERL trainer from re-normalizing precomputed hybrid advantages
            uids.append(f"{s['trace_id']}::step{s['step_idx']}::{uuid.uuid4()}")
            precomputed_rewards[i, max(len(r) - 1, 0)] = float(s["advantage"])

        rl = torch.tensor(response_lens, dtype=torch.long, device=device).clamp(min=0, max=response_length)
        response_mask = (torch.arange(response_length, device=device).unsqueeze(0) < rl.unsqueeze(1)).to(torch.long)
        attention_mask = torch.cat([prompt_attn, response_mask], dim=-1)
        out_input_ids = torch.cat([prompts_tensor, responses_tensor], dim=-1)
        position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0).to(torch.long)

        # Diagnostics exposed to RayPPOTrainer (averaged and logged automatically)
        denom_act = float(max(action_counts["total"], 1))
        rq = float(max(self.retriever.stats["subq_cnt"], 1))
        metrics = {
            **ps_metrics,
            "factagent/action_search_frac": action_counts["search"] / denom_act,
            "factagent/action_assert_frac": action_counts["assert"] / denom_act,
            "factagent/action_answer_frac": action_counts["answer"] / denom_act,
            "retriever/subq_fail_frac": self.retriever.stats["subq_fail"] / rq,
            "retriever/req_cnt": float(self.retriever.stats["req_cnt"]),
        }
        fs_metric_non_tensors = {
            "fs_metric__" + k.replace("/", "__"): np.full((bsz,), float(v), dtype=np.float32)
            for k, v in metrics.items()
        }

        # Optional lightweight trace dump for inspection
        trace_dir = engine_kwargs.get("fact_store_trace_dir") or os.environ.get("FACT_STORE_TRACE_DIR")
        if trace_dir:
            try:
                os.makedirs(str(trace_dir), exist_ok=True)
                fn = os.path.join(str(trace_dir), f"trace_step{self._rollout_step}.jsonl")
                with open(fn, "a", encoding="utf-8") as f:
                    for idx, agent in enumerate(agents):
                        tid = f"{prompt_uids[idx]}::trace{idx}"
                        f.write(
                            json.dumps(
                                {
                                    "trace_id": tid,
                                    "question": agent.question,
                                    "gold_answer": agent.answer,
                                    "final_answer": agent.final_answer,
                                    "outcome_reward": effective_outcomes.get(tid, 0.0),
                                    "steps_taken": agent.steps_taken,
                                    "visible_facts": agent.visible_facts,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
            except Exception:
                pass

        return DataProto.from_dict(
            tensors={
                "prompts": prompts_tensor,
                "responses": responses_tensor,
                "input_ids": out_input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "response_mask": response_mask,
                "precomputed_rewards": precomputed_rewards,
            },
            non_tensors={
                "uid": np.array(uids, dtype=object),
                "__step_idx__": np.array([s["step_idx"] for s in samples], dtype=object),
                "__orig_uid__": np.array([s["orig_uid"] for s in samples], dtype=object),
                "__input_uid__": np.array([s["input_uid"] for s in samples], dtype=object),
                "__trace_id__": np.array([s["trace_id"] for s in samples], dtype=object),
                "__trace_steps_taken__": np.array([s["trace_steps_taken"] for s in samples], dtype=np.int32),
                "__trace_num_actions__": np.array([s["trace_steps_taken"] for s in samples], dtype=np.int32),
                "__trace_finished__": np.array([s["trace_finished"] for s in samples], dtype=object),
                "__outcome_reward__": np.array([s["outcome_reward"] for s in samples], dtype=np.float32),
                **fs_metric_non_tensors,
            },
            meta_info={},
        )


# Backward-compatible alias
FactStoreRolloutV1 = FactAgentRollout
