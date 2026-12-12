#!/usr/bin/env python3
"""
FactAgent Evaluation Script (Exact Match on FlashRAG QA Benchmarks).

Evaluates a base HuggingFace model or a VERL-trained checkpoint (with automatic
FSDP/Megatron -> HuggingFace merging) on single-hop and multi-hop QA benchmarks:
  - Single-hop: nq, triviaqa, popqa
  - Multi-hop:  hotpotqa, 2wikimultihopqa, musique, bamboogle

Usage:
  python3 scripts/evaluate.py \
      --datasets nq,triviaqa,popqa,hotpotqa,2wikimultihopqa,musique,bamboogle \
      --local_data_path /path/to/FlashRAG_datasets \
      --model_path /path/to/Qwen2.5-7B-Instruct \
      --retriever_url http://127.0.0.1:8085/search \
      --tp 4 \
      --output_dir results/eval_7b
"""

import argparse
import json
import multiprocessing
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from tqdm import tqdm

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from environment.agent import FactAgent


def _set_default_env(offline: bool = False) -> None:
    os.environ.setdefault("RAY_DISABLE_OPENTELEMETRY", "1")
    os.environ.setdefault("MS_ENABLE_HF_COMPATIBILITY", "0")
    os.environ.setdefault("no_proxy", "localhost,127.0.0.1")
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def normalize_answer(s: str) -> str:
    """SQuAD-style answer normalization for Exact Match."""
    if s is None:
        return ""
    s = str(s).lower()
    s = re.sub(r"[^0-9a-z\u4e00-\u9fff\s]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split()).strip()


def exact_match(pred: str, golds: List[str]) -> int:
    """Max Exact Match over multiple gold answers."""
    p = normalize_answer(pred)
    if not golds:
        return 0
    for g in golds:
        if p == normalize_answer(g):
            return 1
    return 0


def coerce_gold_answers(item: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Extract question and gold answer list from a FlashRAG JSONL record."""
    q = item.get("question") or item.get("query") or item.get("input") or item.get("prompt")
    cand = (
        item.get("golden_answers")
        or item.get("answers")
        or item.get("answer")
        or item.get("output")
        or item.get("gold")
    )
    if cand is None:
        golds: List[str] = []
    elif isinstance(cand, list):
        golds = [str(x) for x in cand if x is not None]
    else:
        golds = [str(cand)]
    return (str(q) if q is not None else ""), golds


def resolve_split(name: str, preferred_split: str, local_path: str) -> str:
    """Resolve an available local JSONL split for a FlashRAG dataset."""
    candidates = [preferred_split, "test", "dev", "validation", "val", "train"]
    if not local_path or not os.path.exists(local_path):
        raise RuntimeError(
            f"Local dataset directory not found: {local_path}. "
            "Download FlashRAG datasets (e.g., RUC-NLPIR/FlashRAG_datasets) locally first."
        )
    for sp in candidates:
        jsonl_path = os.path.join(local_path, name, f"{sp}.jsonl")
        if os.path.exists(jsonl_path):
            return sp
    raise RuntimeError(
        f"No valid split found for dataset '{name}' under {os.path.join(local_path, name)}."
    )


def maybe_merge_verl_checkpoint_to_hf(
    *,
    verl_ckpt_dir: Optional[str],
    merged_dir: Optional[str],
    output_dir: str,
    backend: str,
    force_merge: bool,
    trust_remote_code: bool,
) -> Optional[str]:
    """
    Convert a VERL sharded checkpoint (FSDP/Megatron) into a HuggingFace model directory.

    Expected `verl_ckpt_dir`: e.g. `/path/to/checkpoints/<exp>/global_step_500/actor`.
    """
    if not verl_ckpt_dir:
        return None
    if backend not in ("fsdp", "megatron"):
        raise ValueError(f"Unsupported backend: {backend}, expected one of: fsdp, megatron")

    ckpt_dir = os.path.abspath(os.path.expanduser(verl_ckpt_dir))
    if not os.path.exists(ckpt_dir):
        raise RuntimeError(f"VERL checkpoint directory does not exist: {ckpt_dir}")

    if merged_dir:
        out_dir = os.path.abspath(os.path.expanduser(merged_dir))
    else:
        base = os.path.basename(os.path.normpath(ckpt_dir))
        out_dir = os.path.join(os.path.abspath(output_dir), "merged_hf_models", base)

    if os.path.exists(out_dir) and (not force_merge):
        print(f">>> [eval] Found existing merged HF model, skipping merge: {out_dir}")
        return out_dir

    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "verl.model_merger",
        "merge",
        "--backend",
        backend,
        "--local_dir",
        ckpt_dir,
        "--target_dir",
        out_dir,
    ]
    if trust_remote_code:
        cmd.append("--trust-remote-code")

    print(">>> [eval] Merging VERL checkpoint -> HF model ...")
    print(f">>> [eval] cmd: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f">>> [eval] Merge complete: {out_dir}")
    return out_dir


class HTTPRetriever:
    """HTTP client matching environment/retriever_server.py (/search)."""

    def __init__(self, url: str, request_batch_size: int = 128, timeout_s: int = 300, max_retries: int = 3):
        self.url = url
        self.request_batch_size = int(request_batch_size)
        self.timeout_s = int(timeout_s)
        self.max_retries = int(max_retries)
        self._session = requests.Session()

    def search(self, queries: List[str], num: int = 3) -> Tuple[List[List[Dict[str, str]]], List[Any]]:
        all_results: List[List[Dict[str, str]]] = []
        all_scores: List[Any] = []
        for i in range(0, len(queries), self.request_batch_size):
            sub_queries = queries[i : i + self.request_batch_size]
            ok = False
            last_err: Any = None
            for attempt in range(self.max_retries):
                try:
                    payload = {"queries": sub_queries, "topk": int(num)}
                    resp = self._session.post(self.url, json=payload, timeout=self.timeout_s)
                    resp.raise_for_status()
                    data = resp.json()
                    if "result" not in data:
                        raise ValueError("Missing 'result' in retriever response")

                    for res_str in data["result"]:
                        all_results.append([{"contents": res_str}])
                    if "raw_scores" in data and data["raw_scores"]:
                        all_scores.extend(data["raw_scores"])
                    else:
                        all_scores.extend([None] * len(sub_queries))
                    ok = True
                    break
                except Exception as e:
                    last_err = e
                    if attempt < self.max_retries - 1:
                        time.sleep(min(10.0, 1.0 * (2**attempt)))
            if not ok:
                all_results.extend([[{"contents": ""}] for _ in sub_queries])
                all_scores.extend([None] * len(sub_queries))
                print(f"[WARN] Retriever batch failed after {self.max_retries} retries: {last_err}")
        return all_results, all_scores


class ModelBackend:
    def generate(self, prompts: List[str], *, temperature: float, top_p: float, max_tokens: int) -> List[str]:
        raise NotImplementedError

    def get_tokenizer(self):
        raise NotImplementedError


class LocalVLLMBackend(ModelBackend):
    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 4,
        gpu_memory_utilization: float = 0.85,
        max_model_len: Optional[int] = None,
        max_num_seqs: Optional[int] = None,
        trust_remote_code: bool = True,
    ):
        from vllm import LLM

        kwargs: Dict[str, Any] = dict(
            model=model_path,
            tensor_parallel_size=int(tensor_parallel_size),
            gpu_memory_utilization=float(gpu_memory_utilization),
            trust_remote_code=bool(trust_remote_code),
        )
        if max_model_len is not None:
            kwargs["max_model_len"] = int(max_model_len)
        if max_num_seqs is not None:
            kwargs["max_num_seqs"] = int(max_num_seqs)

        self.llm = LLM(**kwargs)

    def get_tokenizer(self):
        return self.llm.get_tokenizer()

    def generate(self, prompts: List[str], *, temperature: float, top_p: float, max_tokens: int) -> List[str]:
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            temperature=float(temperature),
            top_p=float(top_p),
            max_tokens=int(max_tokens),
        )
        outputs = self.llm.generate(prompts, sampling_params)
        return [o.outputs[0].text for o in outputs]


class OpenAICompletionsBackend(ModelBackend):
    """OpenAI-compatible `/v1/completions` client (supports vLLM batched prompt lists)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        tokenizer_path: str,
        api_key: Optional[str] = None,
        request_timeout_s: int = 300,
        trust_remote_code: bool = True,
        offline: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.tokenizer_path = tokenizer_path
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.request_timeout_s = int(request_timeout_s)
        self.trust_remote_code = bool(trust_remote_code)
        self.offline = bool(offline)
        self._tokenizer = None

    def get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_path,
                trust_remote_code=self.trust_remote_code,
                local_files_only=self.offline,
            )
        return self._tokenizer

    def generate(self, prompts: List[str], *, temperature: float, top_p: float, max_tokens: int) -> List[str]:
        url = f"{self.base_url}/v1/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompts,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.request_timeout_s)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        texts = [c.get("text", "") for c in choices]
        if len(texts) != len(prompts):
            raise RuntimeError(f"OpenAI completions count mismatch: got={len(texts)} expected={len(prompts)}")
        return texts


@dataclass
class EvalItem:
    idx: int
    question: str
    gold_answers: List[str]


def load_flashrag_items(dataset_name: str, split: str, max_samples: Optional[int], local_path: str) -> List[EvalItem]:
    """Load QA items from `<local_path>/<dataset_name>/<split>.jsonl`."""
    jsonl_path = os.path.join(local_path, dataset_name, f"{split}.jsonl")
    if not os.path.exists(jsonl_path):
        raise RuntimeError(f"Dataset file not found: {jsonl_path}")

    print(f">>> Loading dataset from: {jsonl_path}")
    items: List[EvalItem] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                q, golds = coerce_gold_answers(data)
                if q:
                    items.append(EvalItem(idx=i, question=q, gold_answers=golds))
            except json.JSONDecodeError as e:
                print(f"[WARN] Skipping invalid JSON at line {i + 1}: {e}")
                continue
            if max_samples is not None and len(items) >= max_samples:
                break
    return items


def run_factstore_loop(
    items: List[EvalItem],
    model_backend: ModelBackend,
    retriever: HTTPRetriever,
    *,
    topk: int,
    max_rounds: int,
    agent_max_steps: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    save_round_io: bool = False,
) -> List[Dict[str, Any]]:
    tokenizer = model_backend.get_tokenizer()

    agents: List[FactAgent] = []
    for it in items:
        agent = FactAgent(
            question=it.question,
            answer=it.gold_answers,
            gold_facts=None,
            max_steps=int(agent_max_steps),
        )
        if save_round_io:
            agent.eval_round_io = []
        agents.append(agent)

    for _round in tqdm(range(int(max_rounds)), desc="FactAgent Rounds"):
        if all(a.is_finished for a in agents):
            break

        # 1) Generate
        gen_indices: List[int] = []
        batch_prompts: List[str] = []
        batch_user_inputs: List[str] = []
        for i, agent in enumerate(agents):
            if (not agent.is_finished) and agent.next_action == "generate":
                agent.step()
                prompt_str = tokenizer.apply_chat_template(
                    agent.action_data, tokenize=False, add_generation_prompt=True
                )
                batch_prompts.append(prompt_str)
                gen_indices.append(i)
                if save_round_io:
                    user_input = str(agent.action_data[-1].get("content", "") or "")
                    batch_user_inputs.append(user_input)

        if batch_prompts:
            responses = model_backend.generate(
                batch_prompts, temperature=temperature, top_p=top_p, max_tokens=max_tokens
            )
            for i, (idx, resp) in enumerate(zip(gen_indices, responses)):
                agent = agents[idx]
                agent.next_action = "parse"
                agent.step(resp)
                if save_round_io and hasattr(agent, "eval_round_io"):
                    snap = agent.history_snapshots[-1] if agent.history_snapshots else {}
                    agent.eval_round_io.append(
                        {
                            "round": _round + 1,
                            "llm_user_input": batch_user_inputs[i] if i < len(batch_user_inputs) else "",
                            "llm_output": resp,
                            "parsed_action": snap.get("parsed_action", ""),
                            "assert_triples": snap.get("assert_triples_raw", []),
                        }
                    )

        # 2) Search
        search_indices: List[int] = []
        queries: List[str] = []
        for i, agent in enumerate(agents):
            if (not agent.is_finished) and agent.next_action == "search":
                queries.append(agent.action_data)
                search_indices.append(i)

        if queries:
            results_batch, _ = retriever.search(queries, num=topk)
            for idx, q, results in zip(search_indices, queries, results_batch):
                agent = agents[idx]
                if isinstance(results, list) and len(results) == 1 and isinstance(results[0], dict):
                    obs = str(results[0].get("contents", "") or "")
                else:
                    obs = "\n\n".join(
                        f"[Doc {k + 1}] {doc.get('contents', '')}" for k, doc in enumerate(results or [])
                    )
                ok = bool(obs.strip())
                agent.on_search_result(query=str(q), observation=obs, ok=ok)

    out: List[Dict[str, Any]] = []
    for it, ag in zip(items, agents):
        pred = ag.final_answer or ""
        em = exact_match(pred, it.gold_answers)
        rec: Dict[str, Any] = {
            "idx": it.idx,
            "question": it.question,
            "pred": pred,
            "gold_answers": it.gold_answers,
            "em": em,
            "steps_taken": int(getattr(ag, "steps_taken", 0)),
            "finished": bool(getattr(ag, "is_finished", False)),
            "visible_facts_cnt": len(getattr(ag, "visible_facts", []) or []),
            "history_summary": list(getattr(ag, "history_summary", []))[-10:],
        }
        if save_round_io and hasattr(ag, "eval_round_io"):
            rec["round_io"] = list(getattr(ag, "eval_round_io", []))
        out.append(rec)
    return out


def main() -> None:
    multiprocessing.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="FactAgent evaluation on FlashRAG QA benchmarks (EM).")
    parser.add_argument(
        "--datasets",
        type=str,
        default="nq,triviaqa,popqa,hotpotqa,2wikimultihopqa,musique,bamboogle",
        help="Comma-separated list of FlashRAG dataset names.",
    )
    parser.add_argument("--split", type=str, default="test", help="Preferred split (falls back to dev/validation).")
    parser.add_argument(
        "--local_data_path",
        type=str,
        required=True,
        help="Local directory containing FlashRAG datasets (`<dir>/<dataset>/<split>.jsonl`).",
    )
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap per dataset for quick debugging.")
    parser.add_argument("--eval_batch_size", type=int, default=256, help="Chunk size for batched evaluation.")

    parser.add_argument("--retriever_url", type=str, default="http://127.0.0.1:8085/search")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--retriever_batch", type=int, default=128)
    parser.add_argument("--retriever_timeout", type=int, default=300)

    parser.add_argument("--backend", type=str, default="local_vllm", choices=["local_vllm", "openai_completions"])
    parser.add_argument("--model_path", type=str, default=None, help="HuggingFace model path (or omit if --verl_ckpt_dir is set).")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Tokenizer path for openai_completions backend.")
    parser.add_argument("--tp", type=int, default=4, help="vLLM tensor parallel size (Paper uses 4x A100).")
    parser.add_argument("--gpu_mem_util", type=float, default=0.8)
    parser.add_argument("--max_model_len", type=int, default=None)
    parser.add_argument("--max_num_seqs", type=int, default=64)

    parser.add_argument("--openai_base_url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--openai_model", type=str, default="Qwen2.5-7B-Instruct")
    parser.add_argument("--openai_api_key", type=str, default=None)

    parser.add_argument("--max_rounds", type=int, default=8)
    parser.add_argument("--agent_max_steps", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=768)
    parser.add_argument("--save_round_io", action="store_true", help="Save per-round prompts/outputs in JSONL.")
    parser.add_argument("--offline", action="store_true", help="Force HuggingFace offline mode.")
    parser.add_argument("--output_dir", type=str, default="results/eval")

    # Optional VERL checkpoint auto-merge
    parser.add_argument("--verl_ckpt_dir", type=str, default=None, help="VERL actor checkpoint dir (e.g. .../global_step_500/actor).")
    parser.add_argument("--ckpt_backend", type=str, default="fsdp", choices=["fsdp", "megatron"])
    parser.add_argument("--merged_dir", type=str, default=None)
    parser.add_argument("--force_merge", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    args = parser.parse_args()

    _set_default_env(offline=args.offline)

    merged_hf = maybe_merge_verl_checkpoint_to_hf(
        verl_ckpt_dir=args.verl_ckpt_dir,
        merged_dir=args.merged_dir,
        output_dir=args.output_dir,
        backend=args.ckpt_backend,
        force_merge=args.force_merge,
        trust_remote_code=args.trust_remote_code,
    )
    if merged_hf:
        args.model_path = merged_hf
        if not args.tokenizer_path:
            args.tokenizer_path = merged_hf

    if args.backend == "local_vllm" and not args.model_path:
        raise SystemExit("Please specify --model_path or --verl_ckpt_dir.")
    if args.backend == "openai_completions" and not (args.tokenizer_path or args.model_path):
        raise SystemExit("Please specify --tokenizer_path (or --model_path) for openai_completions backend.")

    retriever = HTTPRetriever(
        url=args.retriever_url,
        request_batch_size=args.retriever_batch,
        timeout_s=args.retriever_timeout,
    )

    print(f">>> Initializing {args.backend} backend...")
    if args.backend == "local_vllm":
        model_backend: ModelBackend = LocalVLLMBackend(
            model_path=args.model_path,
            tensor_parallel_size=args.tp,
            gpu_memory_utilization=args.gpu_mem_util,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            trust_remote_code=args.trust_remote_code,
        )
    else:
        model_backend = OpenAICompletionsBackend(
            base_url=args.openai_base_url,
            model=args.openai_model,
            tokenizer_path=args.tokenizer_path or args.model_path,
            api_key=args.openai_api_key,
            trust_remote_code=args.trust_remote_code,
            offline=args.offline,
        )

    dataset_names = [d.strip() for d in args.datasets.split(",") if d.strip()]
    os.makedirs(args.output_dir, exist_ok=True)

    all_summaries = []
    total_correct = 0
    total_questions = 0

    for ds_name in dataset_names:
        split = resolve_split(ds_name, args.split, args.local_data_path)
        items = load_flashrag_items(ds_name, split, args.max_samples, args.local_data_path)
        if not items:
            print(f"[WARN] No valid items loaded for {ds_name}; skipping.")
            continue
        print(f">>> Evaluating {ds_name} ({split}): {len(items)} samples")

        eval_bs = max(1, int(args.eval_batch_size))
        results: List[Dict[str, Any]] = []
        for start in range(0, len(items), eval_bs):
            chunk = items[start : start + eval_bs]
            chunk_results = run_factstore_loop(
                chunk,
                model_backend,
                retriever,
                topk=args.topk,
                max_rounds=args.max_rounds,
                agent_max_steps=args.agent_max_steps,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                save_round_io=args.save_round_io,
            )
            results.extend(chunk_results)

        correct = sum(r["em"] for r in results)
        em = 100.0 * correct / max(len(results), 1)
        total_correct += correct
        total_questions += len(results)

        out_path = os.path.join(args.output_dir, f"{ds_name}_{split}_em.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary = {
            "dataset": ds_name,
            "split": split,
            "num_samples": len(results),
            "exact_matches": correct,
            "em": round(em, 2),
        }
        all_summaries.append(summary)
        with open(os.path.join(args.output_dir, f"{ds_name}_{split}_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f">>> {ds_name} ({split}): EM = {em:.2f}% ({correct}/{len(results)})")

    weighted_avg_em = 100.0 * total_correct / max(total_questions, 1)
    overall = {
        "model_path": args.model_path,
        "datasets": all_summaries,
        "total_questions": total_questions,
        "total_exact_matches": total_correct,
        "weighted_avg_em": round(weighted_avg_em, 2),
    }
    overall_path = os.path.join(args.output_dir, "overall_summary.json")
    with open(overall_path, "w", encoding="utf-8") as f:
        json.dump(overall, f, ensure_ascii=False, indent=2)

    print("\n================ Overall Evaluation Summary ================")
    for s in all_summaries:
        print(f"  {s['dataset']:18s} ({s['split']:4s}, N={s['num_samples']:5d}): EM = {s['em']:5.2f}%")
    print(f"  {'Weighted Avg.':18s} (N={total_questions:5d}): EM = {weighted_avg_em:5.2f}%")
    print(f">>> Saved overall summary to: {overall_path}")


if __name__ == "__main__":
    main()
