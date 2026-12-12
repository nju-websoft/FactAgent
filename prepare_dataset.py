#!/usr/bin/env python3
"""
Build VERL-compatible training and validation parquet files for FactAgent.

Following Search-R1 / Paper Section 5.1, the RL training set merges the training
splits of Natural Questions (NQ) and HotpotQA.

Supports two input modes:
  1) Standard FlashRAG JSONL mode (recommended for open-source reproduction):
       python3 prepare_dataset.py \
           --nq_train_jsonl /path/to/FlashRAG/nq/train.jsonl \
           --hotpot_train_jsonl /path/to/FlashRAG/hotpotqa/train.jsonl \
           --flashrag_hotpot_dev /path/to/FlashRAG/hotpotqa/dev.jsonl \
           --flashrag_nq_test /path/to/FlashRAG/nq/test.jsonl \
           --output_dir ./data/hotpotqa_nq_parquet

  2) Fact-annotated JSONL mode (optional, for logging reference triple recall as in Fig. 2b):
       python3 prepare_dataset.py \
           --nq_fact_path /path/to/nq_fact.jsonl \
           --hotpot_fact_path /path/to/hotpotqa_fact.jsonl \
           --hotpot_train_jsonl /path/to/hotpot_qa_train.jsonl \
           --flashrag_hotpot_dev /path/to/FlashRAG/hotpotqa/dev.jsonl \
           --flashrag_nq_test /path/to/FlashRAG/nq/test.jsonl \
           --output_dir ./data/hotpotqa_nq_parquet
"""

import argparse
import json
import os
from typing import Dict, Iterable, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq


def _arrow_schema() -> pa.Schema:
    """
    VERL RLHFDataset expects `prompt` as list[{"role", "content"}].
    We store only the user question to avoid duplicating the agent's system prompt.
    """
    msg_struct = pa.struct([("content", pa.string()), ("role", pa.string())])
    return pa.schema(
        [
            ("data_source", pa.string()),
            ("prompt", pa.list_(msg_struct)),
            ("response", pa.string()),
            ("label", pa.string()),
            (
                "reward_model",
                pa.struct(
                    [
                        ("style", pa.string()),
                        ("ground_truth", pa.list_(pa.string())),
                    ]
                ),
            ),
            (
                "meta_info",
                pa.struct(
                    [
                        ("id", pa.string()),
                        ("question", pa.string()),
                        ("answer", pa.string()),
                        ("gold_facts", pa.list_(pa.string())),
                    ]
                ),
            ),
        ]
    )


def _format_gold_facts_from_hotpot_fact(facts: List[List[str]]) -> List[str]:
    out = []
    for t in facts or []:
        if not isinstance(t, list) or len(t) < 3:
            continue
        out.append(f"{t[0]}, {t[1]}, {t[2]}")
    return out


def _format_gold_facts_from_nq_memory(memory: List[Dict]) -> List[str]:
    out = []
    for m in memory or []:
        if not isinstance(m, dict):
            continue
        s = m.get("head_entity", "")
        r = m.get("relation", "")
        o = m.get("tail_entity", "")
        if s and r and o:
            out.append(f"{s}, {r}, {o}")
    return out


def _extract_answers(obj: Dict) -> List[str]:
    cand = obj.get("golden_answers") or obj.get("answers") or obj.get("answer")
    if cand is None:
        return []
    if isinstance(cand, list):
        return [str(x) for x in cand if x is not None and str(x).strip()]
    s = str(cand).strip()
    return [s] if s else []


def _make_record(
    *,
    data_source: str,
    ex_id: str,
    question: str,
    golden_answers: List[str],
    gold_facts: List[str],
) -> Dict:
    ans_list = [str(a) for a in (golden_answers or []) if a is not None and str(a).strip()]
    ans0 = ans_list[0] if ans_list else ""
    return {
        "data_source": str(data_source),
        "prompt": [{"role": "user", "content": str(question or "")}],
        "response": ans0,
        "label": ans0,
        "reward_model": {"style": "rule", "ground_truth": ans_list},
        "meta_info": {
            "id": str(ex_id or ""),
            "question": str(question or ""),
            "answer": ans0,
            "gold_facts": [str(x) for x in (gold_facts or []) if x is not None and str(x).strip()],
        },
    }


def _iter_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _load_hotpot_qa_map(hotpot_train_jsonl: str, needed_ids: set[str]) -> Dict[str, Tuple[str, List[str]]]:
    out: Dict[str, Tuple[str, List[str]]] = {}
    for obj in _iter_jsonl(hotpot_train_jsonl):
        ex_id = str(obj.get("id", ""))
        if ex_id in needed_ids:
            out[ex_id] = (str(obj.get("question", "") or ""), _extract_answers(obj))
    return out


def build_train_parquet(
    *,
    nq_train_jsonl: Optional[str],
    nq_fact_path: Optional[str],
    hotpot_fact_path: Optional[str],
    hotpot_train_jsonl: Optional[str],
    output_path: str,
    writer_batch_size: int = 2000,
) -> None:
    schema = _arrow_schema()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    writer: Optional[pq.ParquetWriter] = None
    buf: List[Dict] = []
    total = 0
    per_source: Dict[str, int] = {}

    def _flush():
        nonlocal writer, buf, total
        if not buf:
            return
        table = pa.Table.from_pylist(buf, schema=schema)
        if writer is None:
            writer = pq.ParquetWriter(output_path, schema=schema, compression="zstd")
        writer.write_table(table)
        total += len(buf)
        buf = []

    # 1) NQ training split
    nq_cnt = 0
    if nq_fact_path:
        for obj in _iter_jsonl(nq_fact_path):
            rec = _make_record(
                data_source="nq",
                ex_id=str(obj.get("id", "")),
                question=str(obj.get("question", "") or ""),
                golden_answers=_extract_answers(obj),
                gold_facts=_format_gold_facts_from_nq_memory(obj.get("memory", []) or []),
            )
            buf.append(rec)
            nq_cnt += 1
            per_source["nq"] = per_source.get("nq", 0) + 1
            if len(buf) >= writer_batch_size:
                _flush()
    elif nq_train_jsonl:
        for idx, obj in enumerate(_iter_jsonl(nq_train_jsonl)):
            q = str(obj.get("question", "") or "")
            if not q:
                continue
            rec = _make_record(
                data_source="nq",
                ex_id=str(obj.get("id", f"nq_{idx}")),
                question=q,
                golden_answers=_extract_answers(obj),
                gold_facts=[],
            )
            buf.append(rec)
            nq_cnt += 1
            per_source["nq"] = per_source.get("nq", 0) + 1
            if len(buf) >= writer_batch_size:
                _flush()
    print(f"[prepare_dataset] nq samples={nq_cnt}")

    # 2) HotpotQA training split
    hot_cnt = 0
    if hotpot_fact_path and hotpot_train_jsonl:
        hotpot_ids = {str(obj.get("id", "")) for obj in _iter_jsonl(hotpot_fact_path) if obj.get("id")}
        qa_map = _load_hotpot_qa_map(hotpot_train_jsonl, hotpot_ids)
        miss_cnt = 0
        for obj in _iter_jsonl(hotpot_fact_path):
            ex_id = str(obj.get("id", ""))
            qa = qa_map.get(ex_id)
            if not qa:
                miss_cnt += 1
                continue
            q, ans_list = qa
            rec = _make_record(
                data_source="hotpotqa",
                ex_id=ex_id,
                question=q,
                golden_answers=ans_list,
                gold_facts=_format_gold_facts_from_hotpot_fact(obj.get("fact", []) or []),
            )
            buf.append(rec)
            hot_cnt += 1
            per_source["hotpotqa"] = per_source.get("hotpotqa", 0) + 1
            if len(buf) >= writer_batch_size:
                _flush()
        print(f"[prepare_dataset] hotpotqa samples={hot_cnt} missing_qa={miss_cnt}")
    elif hotpot_train_jsonl:
        for idx, obj in enumerate(_iter_jsonl(hotpot_train_jsonl)):
            q = str(obj.get("question", "") or "")
            if not q:
                continue
            rec = _make_record(
                data_source="hotpotqa",
                ex_id=str(obj.get("id", f"hotpot_{idx}")),
                question=q,
                golden_answers=_extract_answers(obj),
                gold_facts=[],
            )
            buf.append(rec)
            hot_cnt += 1
            per_source["hotpotqa"] = per_source.get("hotpotqa", 0) + 1
            if len(buf) >= writer_batch_size:
                _flush()
        print(f"[prepare_dataset] hotpotqa samples={hot_cnt}")

    _flush()
    if writer is not None:
        writer.close()

    print(f"[prepare_dataset] total train samples={total} per_source={per_source}")
    print(f"[prepare_dataset] wrote: {output_path}")


def build_eval_parquet(
    *,
    hotpot_dev_jsonl: Optional[str],
    nq_test_jsonl: Optional[str],
    output_path: str,
    writer_batch_size: int = 5000,
    max_samples: int = 200,
) -> None:
    """Build lightweight validation parquet for periodic VERL in-training checks."""
    schema = _arrow_schema()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    writer: Optional[pq.ParquetWriter] = None
    buf: List[Dict] = []
    total = 0
    per_source: Dict[str, int] = {}

    def _flush():
        nonlocal writer, buf, total
        if not buf:
            return
        table = pa.Table.from_pylist(buf, schema=schema)
        if writer is None:
            writer = pq.ParquetWriter(output_path, schema=schema, compression="zstd")
        writer.write_table(table)
        total += len(buf)
        buf = []

    sources = [
        ("flashrag/hotpotqa_dev", hotpot_dev_jsonl),
        ("flashrag/nq_test", nq_test_jsonl),
    ]
    for source_name, path in sources:
        if not path:
            continue
        cnt = 0
        for idx, obj in enumerate(_iter_jsonl(path)):
            if max_samples > 0 and (total + len(buf)) >= max_samples:
                break
            q = str(obj.get("question", "") or "")
            if not q:
                continue
            rec = _make_record(
                data_source=source_name,
                ex_id=str(obj.get("id", f"{source_name}_{idx}")),
                question=q,
                golden_answers=_extract_answers(obj),
                gold_facts=[],
            )
            buf.append(rec)
            cnt += 1
            per_source[source_name] = per_source.get(source_name, 0) + 1
            if len(buf) >= writer_batch_size:
                _flush()
        print(f"[prepare_dataset] eval {source_name} samples={cnt}")

    _flush()
    if writer is not None:
        writer.close()

    print(f"[prepare_dataset] eval total samples={total} per_source={per_source}")
    print(f"[prepare_dataset] wrote: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare NQ + HotpotQA parquet files for FactAgent VERL training.")
    parser.add_argument("--nq_train_jsonl", type=str, default=None, help="FlashRAG NQ train.jsonl (no gold_facts required).")
    parser.add_argument("--nq_fact_path", type=str, default=None, help="Optional NQ JSONL with reference facts.")
    parser.add_argument("--hotpot_fact_path", type=str, default=None, help="Optional HotpotQA JSONL with reference facts.")
    parser.add_argument("--hotpot_train_jsonl", type=str, default=None, help="HotpotQA train.jsonl.")
    parser.add_argument("--flashrag_hotpot_dev", type=str, default=None, help="FlashRAG HotpotQA dev.jsonl for validation.")
    parser.add_argument("--flashrag_nq_test", type=str, default=None, help="FlashRAG NQ test.jsonl for validation.")
    parser.add_argument("--output_dir", type=str, default="./data/hotpotqa_nq_parquet", help="Output directory for parquet files.")
    parser.add_argument("--writer_batch_size", type=int, default=2000)
    parser.add_argument(
        "--eval_max_samples",
        type=int,
        default=200,
        help="Max samples in test.parquet for fast in-training validation (<=0 means unlimited).",
    )
    args = parser.parse_args()

    if not any([args.nq_train_jsonl, args.nq_fact_path, args.hotpot_train_jsonl]):
        raise SystemExit(
            "Please provide at least one training input: --nq_train_jsonl / --hotpot_train_jsonl "
            "(or --nq_fact_path / --hotpot_fact_path)."
        )

    train_out = os.path.join(args.output_dir, "train.parquet")
    build_train_parquet(
        nq_train_jsonl=args.nq_train_jsonl,
        nq_fact_path=args.nq_fact_path,
        hotpot_fact_path=args.hotpot_fact_path,
        hotpot_train_jsonl=args.hotpot_train_jsonl,
        output_path=train_out,
        writer_batch_size=int(args.writer_batch_size),
    )

    if args.flashrag_hotpot_dev or args.flashrag_nq_test:
        eval_out = os.path.join(args.output_dir, "test.parquet")
        build_eval_parquet(
            hotpot_dev_jsonl=args.flashrag_hotpot_dev,
            nq_test_jsonl=args.flashrag_nq_test,
            output_path=eval_out,
            writer_batch_size=max(1000, int(args.writer_batch_size)),
            max_samples=int(args.eval_max_samples),
        )

    print("\n>>> Dataset Preparation Complete!")


if __name__ == "__main__":
    main()
