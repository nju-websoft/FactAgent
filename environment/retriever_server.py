"""
FastAPI Dense Retriever Server for FactAgent (E5 + FAISS, Multi-GPU Sharding / CPU).

Features:
  - Supports multi-GPU sharded FAISS, single-GPU FAISS, and multi-threaded CPU FAISS.
  - Dynamic micro-batching across concurrent `/search` requests with in-process LRU caching.
  - Adaptive micro-batch shrinking on transient GPU/FAISS errors.
  - Deduplicated corpus lookups with safe handling of invalid (`-1`) FAISS indices.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
import traceback
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple, Union

import datasets
import faiss
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from transformers import AutoConfig, AutoModel, AutoTokenizer

DEFAULT_FAISS_THREADS = int(os.environ.get("FAISS_THREADS", str(min(128, os.cpu_count() or 32))))


def load_corpus(corpus_path: str):
    if not os.path.exists(corpus_path):
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
    print(f"[Retriever] Loading corpus from {corpus_path}...", flush=True)
    return datasets.load_dataset("json", data_files=corpus_path, split="train", keep_in_memory=False)


def load_model(model_path: str, use_fp16: bool = False):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Encoder model path not found: {model_path}")
    _ = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    if torch.cuda.is_available():
        model.cuda()
        if use_fp16:
            model = model.half()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    return model, tokenizer


def pooling(pooler_output, last_hidden_state, attention_mask=None, pooling_method: str = "mean"):
    if pooling_method == "mean":
        last_hidden = last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None].clamp(min=1e-6)
    if pooling_method == "cls":
        return last_hidden_state[:, 0]
    if pooling_method == "pooler":
        return pooler_output
    raise NotImplementedError(f"Unsupported pooling_method: {pooling_method}")


class Encoder:
    def __init__(self, model_name: str, model_path: str, pooling_method: str, max_length: int, use_fp16: bool):
        self.model_name = model_name
        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = int(max_length)
        self.use_fp16 = bool(use_fp16)
        self.model, self.tokenizer = load_model(model_path=model_path, use_fp16=use_fp16)

    @torch.no_grad()
    def encode(self, query_list: Union[List[str], str], is_query: bool = True) -> np.ndarray:
        if isinstance(query_list, str):
            query_list = [query_list]
        if not query_list:
            return np.zeros((0, 768), dtype=np.float32)

        if "e5" in self.model_name.lower():
            prefix = "query: " if is_query else "passage: "
            query_list = [f"{prefix}{q}" for q in query_list]

        inputs = self.tokenizer(
            query_list,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        output = self.model(**inputs, return_dict=True)
        emb = pooling(output.pooler_output, output.last_hidden_state, inputs["attention_mask"], self.pooling_method)
        emb = torch.nn.functional.normalize(emb.float(), dim=-1)
        out_np = emb.detach().cpu().numpy().astype(np.float32, order="C")
        del inputs, output
        return out_np


class SimpleDenseRetriever:
    def __init__(
        self,
        model_name: str,
        model_path: str,
        pooling_method: str,
        max_length: int,
        use_fp16: bool,
        index_path: str,
        corpus_path: str,
        topk: int = 3,
        faiss_gpu: bool = False,
        use_sharding: bool = False,
    ):
        self.encoder = Encoder(model_name, model_path, pooling_method, max_length, use_fp16)
        self.use_sharding = bool(use_sharding)
        self.topk = int(topk)

        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index not found: {index_path}")

        print(f"[Retriever] Loading FAISS index from {index_path}...", flush=True)
        self.index = faiss.read_index(index_path)
        print(f"[Retriever] Loaded index with {self.index.ntotal} vectors.", flush=True)

        if faiss_gpu and torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            if (use_sharding or num_gpus > 1) and num_gpus > 1:
                try:
                    co = faiss.GpuMultipleClonerOptions()
                    co.useFloat16 = True
                    co.shard = True
                    self.index = faiss.index_cpu_to_all_gpus(self.index, co=co)
                    print(f"[Retriever] Sharded FAISS index across {num_gpus} GPUs (fp16).", flush=True)
                except Exception as e:
                    print(f"[Retriever] Multi-GPU sharding failed ({e}); falling back to single GPU.", flush=True)
                    self._load_index_single_gpu()
            else:
                self._load_index_single_gpu()
        else:
            self._configure_cpu_threads()

        self.corpus = load_corpus(corpus_path)

    def _configure_cpu_threads(self) -> None:
        try:
            faiss.omp_set_num_threads(DEFAULT_FAISS_THREADS)
            print(f"[Retriever] Using CPU FAISS (omp threads={DEFAULT_FAISS_THREADS}).", flush=True)
        except Exception as e:
            print(f"[Retriever] Warning: Could not set FAISS threads: {e}", flush=True)

    def _load_index_single_gpu(self) -> None:
        try:
            gpu_res = faiss.StandardGpuResources()
            try:
                gpu_res.setTempMemory(1024 * 1024 * 1024)
            except Exception:
                pass
            co = faiss.GpuClonerOptions()
            co.useFloat16 = True
            self.index = faiss.index_cpu_to_gpu(gpu_res, 0, self.index, co)
            print("[Retriever] Loaded FAISS index on single GPU 0 (fp16).", flush=True)
        except Exception as e:
            print(f"[Retriever] Single-GPU FAISS load failed ({e}); falling back to CPU.", flush=True)
            self._configure_cpu_threads()

    def _fetch_docs_aligned(self, idxs: np.ndarray) -> List[List[Dict[str, str]]]:
        """Fetch corpus documents preserving exact `(batch, topk)` alignment even when FAISS returns `-1`."""
        flat = idxs.flatten().tolist()
        unique_valid = sorted({int(i) for i in flat if int(i) >= 0})
        doc_by_idx: Dict[int, Dict[str, str]] = {}

        if unique_valid:
            fetched = self.corpus[unique_valid]
            contents = fetched.get("contents")
            if contents is not None:
                for doc_id, c in zip(unique_valid, contents):
                    doc_by_idx[doc_id] = {"contents": str(c or "")}
            else:
                titles = fetched.get("title", [""] * len(unique_valid))
                texts = fetched.get("text", [""] * len(unique_valid))
                for doc_id, t, tx in zip(unique_valid, titles, texts):
                    doc_by_idx[doc_id] = {"title": str(t or ""), "text": str(tx or "")}

        results: List[List[Dict[str, str]]] = []
        for row in idxs.tolist():
            results.append([doc_by_idx.get(int(i), {"contents": ""}) for i in row])
        return results

    def search(self, queries: Union[List[str], str], num: Optional[int] = None) -> Tuple[List[List[Dict[str, str]]], List[List[float]]]:
        if isinstance(queries, str):
            queries = [queries]
        if not queries:
            return [], []
        k = int(num if num is not None else self.topk)

        small_bs = max(1, int(os.environ.get("RETRIEVER_INTERNAL_BATCH_SMALL", "32")))
        large_bs = max(1, int(os.environ.get("RETRIEVER_INTERNAL_BATCH_LARGE", "16")))
        if self.use_sharding:
            small_bs = max(1, int(os.environ.get("RETRIEVER_INTERNAL_BATCH_SHARD_SMALL", str(small_bs))))
            large_bs = max(1, int(os.environ.get("RETRIEVER_INTERNAL_BATCH_SHARD_LARGE", str(large_bs))))
        batch_size = small_bs if len(queries) <= 64 else large_bs

        t0 = time.time()
        results: List[List[Dict[str, str]]] = []
        scores_list: List[List[float]] = []

        start_idx = 0
        while start_idx < len(queries):
            cur_bs = batch_size
            q_batch = queries[start_idx : start_idx + cur_bs]
            try:
                embs = self.encoder.encode(q_batch, is_query=True)
                b_scores, b_idxs = self.index.search(embs, k=k)
                b_docs = self._fetch_docs_aligned(b_idxs)
            except Exception as e:
                if cur_bs <= 1:
                    raise
                batch_size = max(1, cur_bs // 2)
                print(
                    f"[Retriever][AdaptiveBatch] error at start={start_idx} bs={cur_bs} -> retry bs={batch_size}: {e}",
                    flush=True,
                )
                continue

            results.extend(b_docs)
            scores_list.extend(b_scores.tolist())
            start_idx += len(q_batch)

        dt = time.time() - t0
        print(f"[Retriever] Searched {len(queries)} queries (topk={k}) in {dt:.2f}s", flush=True)
        return results, scores_list


class _LRUCache:
    def __init__(self, max_entries: int = 2048):
        self.max_entries = max(0, int(max_entries))
        self._d: OrderedDict = OrderedDict()

    def get(self, key):
        if self.max_entries <= 0:
            return None
        val = self._d.get(key)
        if val is not None:
            self._d.move_to_end(key)
        return val

    def put(self, key, value) -> None:
        if self.max_entries <= 0:
            return
        self._d[key] = value
        self._d.move_to_end(key)
        while len(self._d) > self.max_entries:
            self._d.popitem(last=False)


ml_models: Dict[str, Any] = {}
_JOB_SEM: Optional[asyncio.Semaphore] = None
_JOB_ACQUIRE_TIMEOUT_S: float = 0.5

_HEALTH: Dict[str, Any] = {
    "start_ts": None,
    "req_total": 0,
    "req_ok": 0,
    "req_503_busy": 0,
    "req_5xx": 0,
    "dyn_timeout_total": 0,
    "dyn_timeout_streak": 0,
    "last_error": None,
    "last_ok_ts": None,
}


def _maybe_self_exit_on_dyn_timeout() -> None:
    if os.environ.get("RETRIEVER_EXIT_ON_TIMEOUT", "0").lower() not in ("1", "true", "yes"):
        return
    max_streak = max(1, int(os.environ.get("RETRIEVER_EXIT_ON_TIMEOUT_STREAK", "3")))
    if int(_HEALTH.get("dyn_timeout_streak", 0)) >= max_streak:
        print(
            f"[Retriever][SelfHeal] exiting due to dyn_timeout_streak={_HEALTH['dyn_timeout_streak']}",
            flush=True,
        )
        os._exit(1)


class DynamicQueryBatcher:
    """Dynamic micro-batcher merging concurrent HTTP `/search` calls with query dedup & LRU caching."""

    def __init__(
        self,
        retriever: SimpleDenseRetriever,
        cache: Optional[_LRUCache] = None,
        max_batch_queries: int = 128,
        batch_timeout_ms: int = 15,
        max_inflight_batches: int = 1,
    ):
        self.retriever = retriever
        self.cache = cache
        self.max_batch_queries = max(1, int(max_batch_queries))
        self.batch_timeout_ms = max(1, int(batch_timeout_ms))
        self._q: asyncio.Queue[Tuple[List[str], int, asyncio.Future]] = asyncio.Queue()
        self._sem = asyncio.Semaphore(max(1, int(max_inflight_batches)))
        self._task: Optional[asyncio.Task] = None
        self._stopped = False

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        self._stopped = True
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def submit(self, queries: List[str], topk: int):
        if self._task is None or self._task.done():
            raise RuntimeError("Dynamic batcher loop is not running.")
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        await self._q.put((list(queries), int(topk), fut))
        return await fut

    async def _run_one_batch(self, items: List[Tuple[List[str], int, asyncio.Future]]) -> None:
        run_timeout_s = max(1.0, float(os.environ.get("RETRIEVER_DYNAMIC_RUN_TIMEOUT_S", "180")))

        buckets: Dict[int, List[Tuple[List[str], asyncio.Future]]] = {}
        for qs, tk, fut in items:
            buckets.setdefault(int(tk), []).append((qs, fut))

        for tk, group in buckets.items():
            flat_queries: List[str] = []
            spans: List[Tuple[asyncio.Future, int, int]] = []
            for qs, fut in group:
                spans.append((fut, len(flat_queries), len(qs)))
                flat_queries.extend(qs)

            try:
                uniq_queries: List[str] = []
                inv: List[int] = []
                seen: Dict[str, int] = {}
                cached_hits: Dict[int, Tuple[Any, Any]] = {}

                for q in flat_queries:
                    qk = str(q)
                    if qk in seen:
                        inv.append(seen[qk])
                        continue
                    idx = len(uniq_queries)
                    seen[qk] = idx
                    uniq_queries.append(qk)
                    inv.append(idx)
                    if self.cache is not None:
                        hit = self.cache.get((qk, tk))
                        if hit is not None:
                            cached_hits[idx] = hit

                need_map = [i for i in range(len(uniq_queries)) if i not in cached_hits]
                need_queries = [uniq_queries[i] for i in need_map]

                if need_queries:
                    need_results, need_scores = await asyncio.wait_for(
                        run_in_threadpool(self.retriever.search, need_queries, tk),
                        timeout=run_timeout_s,
                    )
                else:
                    need_results, need_scores = [], []

                uniq_results: List[Any] = [None] * len(uniq_queries)
                uniq_scores: List[Any] = [None] * len(uniq_queries)
                for idx, (res, sc) in cached_hits.items():
                    uniq_results[idx] = res
                    uniq_scores[idx] = sc
                for j, idx in enumerate(need_map):
                    uniq_results[idx] = need_results[j]
                    uniq_scores[idx] = need_scores[j] if need_scores is not None else None
                    if self.cache is not None:
                        self.cache.put((uniq_queries[idx], tk), (uniq_results[idx], uniq_scores[idx]))

                results = [uniq_results[i] if uniq_results[i] is not None else [{"contents": ""}] for i in inv]
                scores = [uniq_scores[i] for i in inv]
            except asyncio.TimeoutError:
                print(
                    f"[Retriever][DynBatch] TIMEOUT: topk={tk} queries={len(flat_queries)} timeout_s={run_timeout_s}",
                    flush=True,
                )
                _HEALTH["dyn_timeout_total"] += 1
                _HEALTH["dyn_timeout_streak"] += 1
                _HEALTH["last_error"] = f"dynbatch timeout topk={tk} n={len(flat_queries)}"
                _maybe_self_exit_on_dyn_timeout()
                for fut, _, _ in spans:
                    if not (fut.cancelled() or fut.done()):
                        fut.set_exception(asyncio.TimeoutError())
                continue
            except Exception as e:
                print(f"[Retriever][DynBatch] Batch failed (topk={tk}, n={len(flat_queries)}): {e}", flush=True)
                for fut, _, _ in spans:
                    if not (fut.cancelled() or fut.done()):
                        fut.set_exception(RuntimeError(f"dynamic batch failed: {e}"))
                continue

            for fut, start, n in spans:
                if fut.cancelled() or fut.done():
                    continue
                fut.set_result((results[start : start + n], scores[start : start + n]))

    async def _run_loop(self) -> None:
        while not self._stopped:
            try:
                first_item = await self._q.get()
                batch_items: List[Tuple[List[str], int, asyncio.Future]] = [first_item]
                total_q = len(first_item[0])
                deadline = time.time() + (self.batch_timeout_ms / 1000.0)

                while total_q < self.max_batch_queries:
                    rem = deadline - time.time()
                    if rem <= 0:
                        break
                    try:
                        nxt = await asyncio.wait_for(self._q.get(), timeout=rem)
                    except asyncio.TimeoutError:
                        break
                    # Never split a single request across two futures; push overflow back intact.
                    if total_q + len(nxt[0]) > self.max_batch_queries:
                        await self._q.put(nxt)
                        break
                    batch_items.append(nxt)
                    total_q += len(nxt[0])

                async with self._sem:
                    await self._run_one_batch(batch_items)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                print(f"[Retriever][DynBatch] ERROR in batcher loop: {e}", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _JOB_SEM, _JOB_ACQUIRE_TIMEOUT_S

    print(">>> Initializing Retriever Server...", flush=True)
    _HEALTH["start_ts"] = time.time()

    model_path = os.environ.get("RETRIEVER_MODEL_PATH") or os.environ.get("E5_MODEL_PATH", "")
    index_path = os.environ.get("RETRIEVER_INDEX_PATH", "")
    corpus_path = os.environ.get("RETRIEVER_CORPUS_PATH", "")
    if not (model_path and index_path and corpus_path):
        raise RuntimeError(
            "Missing retriever paths. Pass --model-path, --index-path, --corpus-path "
            "(or set RETRIEVER_MODEL_PATH/E5_MODEL_PATH, RETRIEVER_INDEX_PATH, RETRIEVER_CORPUS_PATH)."
        )

    faiss_gpu = os.environ.get("FAISS_USE_GPU", "true").lower() in ("1", "true", "yes")
    use_sharding = os.environ.get("FAISS_USE_SHARDING", "false").lower() in ("1", "true", "yes")
    if faiss_gpu and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        use_sharding = True

    ml_models["retriever"] = SimpleDenseRetriever(
        model_name="e5",
        model_path=model_path,
        pooling_method="mean",
        max_length=512,
        use_fp16=faiss_gpu and torch.cuda.is_available(),
        index_path=index_path,
        corpus_path=corpus_path,
        topk=3,
        faiss_gpu=faiss_gpu,
        use_sharding=use_sharding,
    )
    print(">>> Retriever Initialized Successfully!", flush=True)

    cache_n = max(0, int(os.environ.get("RETRIEVER_CACHE_MAX_ENTRIES", "2048")))
    ml_models["cache"] = _LRUCache(max_entries=cache_n)

    enable_dyn = os.environ.get("RETRIEVER_DYNAMIC_BATCH", "0").lower() in ("1", "true", "yes")
    if enable_dyn:
        batcher = DynamicQueryBatcher(
            ml_models["retriever"],
            cache=ml_models["cache"],
            max_batch_queries=int(os.environ.get("RETRIEVER_DYNAMIC_MAX_BATCH_QUERIES", "128")),
            batch_timeout_ms=int(os.environ.get("RETRIEVER_DYNAMIC_BATCH_TIMEOUT_MS", "15")),
            max_inflight_batches=int(os.environ.get("RETRIEVER_DYNAMIC_MAX_INFLIGHT", "1")),
        )
        batcher.start()
        ml_models["dynamic_batcher"] = batcher
        print(">>> Dynamic batching enabled.", flush=True)
    else:
        ml_models["dynamic_batcher"] = None

    max_jobs = max(1, int(os.environ.get("RETRIEVER_MAX_CONCURRENT_JOBS", "1")))
    _JOB_SEM = asyncio.Semaphore(max_jobs)
    _JOB_ACQUIRE_TIMEOUT_S = max(0.05, float(os.environ.get("RETRIEVER_JOB_ACQUIRE_TIMEOUT_S", "0.5")))

    yield

    batcher = ml_models.get("dynamic_batcher")
    if batcher is not None:
        await batcher.stop()
    ml_models.clear()
    print(">>> Retriever Server Shutting Down...", flush=True)


app = FastAPI(title="FactAgent Retriever Service", lifespan=lifespan)


class SearchRequest(BaseModel):
    queries: List[str]
    topk: int = 3


class SearchResponse(BaseModel):
    result: List[str]
    raw_scores: Optional[List[List[float]]] = None


@app.get("/healthz")
async def healthz():
    return {"ok": ml_models.get("retriever") is not None, **_HEALTH}


@app.post("/search", response_model=SearchResponse)
async def search_api(req: SearchRequest):
    retriever = ml_models.get("retriever")
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized.")
    if not req.queries:
        return {"result": [], "raw_scores": []}

    _HEALTH["req_total"] += 1
    batcher = ml_models.get("dynamic_batcher")

    try:
        if batcher is not None:
            results, scores = await batcher.submit(req.queries, req.topk)
        else:
            assert _JOB_SEM is not None
            try:
                await asyncio.wait_for(_JOB_SEM.acquire(), timeout=_JOB_ACQUIRE_TIMEOUT_S)
            except asyncio.TimeoutError:
                _HEALTH["req_503_busy"] += 1
                raise HTTPException(status_code=503, detail="Retriever busy.")
            try:
                results, scores = await run_in_threadpool(retriever.search, req.queries, req.topk)
            finally:
                _JOB_SEM.release()

        _HEALTH["req_ok"] += 1
        _HEALTH["last_ok_ts"] = time.time()
        _HEALTH["dyn_timeout_streak"] = 0

        batch_result_strs: List[str] = []
        for doc_list in results:
            parts: List[str] = []
            for i, doc in enumerate(doc_list):
                content = doc.get("contents", "")
                if not content:
                    content = f"{doc.get('title', '')}\n{doc.get('text', '')}".strip()
                parts.append(f"[Doc {i + 1}] {content[:500]}...")
            batch_result_strs.append("\n".join(parts) + ("\n" if parts else ""))
        return {"result": batch_result_strs, "raw_scores": scores}
    except HTTPException:
        raise
    except asyncio.TimeoutError:
        # Timeout counters already updated once per timed-out batch inside DynamicQueryBatcher.
        raise HTTPException(status_code=504, detail="Retriever timeout.")
    except Exception as e:
        print(f"[Retriever] Search Error: {e}\n{traceback.format_exc()}", flush=True)
        _HEALTH["req_5xx"] += 1
        _HEALTH["last_error"] = str(e)
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FactAgent Retriever Server (E5 + FAISS)")
    parser.add_argument("--port", type=int, default=8085)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gpu-id", type=str, default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs, or empty for CPU.")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--index-path", type=str, default=None)
    parser.add_argument("--corpus-path", type=str, default=None)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    os.environ["RETRIEVER_PORT"] = str(args.port)
    if args.model_path:
        os.environ["RETRIEVER_MODEL_PATH"] = args.model_path
    if args.index_path:
        os.environ["RETRIEVER_INDEX_PATH"] = args.index_path
    if args.corpus_path:
        os.environ["RETRIEVER_CORPUS_PATH"] = args.corpus_path

    gpu_list = [x.strip() for x in args.gpu_id.split(",") if x.strip()]
    mode_desc = f"Multi-GPU ({len(gpu_list)} GPUs)" if len(gpu_list) > 1 else (f"Single-GPU ({gpu_list[0]})" if gpu_list else "CPU-Only")
    print(f"[Retriever:{args.port}] Starting server on {args.host}:{args.port} ({mode_desc})", flush=True)

    if args.workers == 1:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    else:
        uvicorn.run("environment.retriever_server:app", host=args.host, port=args.port, log_level="info", workers=args.workers)
