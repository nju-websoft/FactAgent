"""
Dense text encoder and FAISS retriever utilities used by FactAgent.

Provides:
- `Encoder`: HuggingFace E5 dense embedding encoder (`query:` / `passage:` prefixes).
- `SimpleDenseRetriever`: Standalone FAISS dense retriever for local testing.
"""

import argparse
import os
from typing import List, Union

import datasets
import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer


def load_corpus(corpus_path: str):
    """Loads a corpus from a JSONL file."""
    return datasets.load_dataset(
        "json",
        data_files=corpus_path,
        split="train",
    )


def load_docs(corpus, doc_idxs):
    """Loads documents from the corpus based on their indices."""
    return [corpus[int(idx)] for idx in doc_idxs]


def load_model(model_path: str, use_fp16: bool = False):
    """Loads a Hugging Face model and tokenizer."""
    _ = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    if torch.cuda.is_available():
        model.cuda()
    if use_fp16:
        model = model.half()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    return model, tokenizer


def pooling(
    pooler_output,
    last_hidden_state,
    attention_mask=None,
    pooling_method: str = "mean",
):
    """Performs pooling on the encoder hidden states."""
    if pooling_method == "mean":
        last_hidden = last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    elif pooling_method == "cls":
        return last_hidden_state[:, 0]
    elif pooling_method == "pooler":
        return pooler_output
    else:
        raise NotImplementedError(f"Pooling method not implemented: {pooling_method}")


class Encoder:
    """Encodes text into L2-normalized dense embeddings."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        pooling_method: str = "mean",
        max_length: int = 512,
        use_fp16: bool = True,
    ):
        self.model_name = model_name
        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = max_length
        self.use_fp16 = use_fp16

        self.model, self.tokenizer = load_model(model_path=model_path, use_fp16=use_fp16)
        self.model.eval()

    @torch.no_grad()
    def encode(self, query_list: Union[List[str], str], is_query: bool = True) -> np.ndarray:
        """Encodes a list of strings into float32 numpy embeddings."""
        if isinstance(query_list, str):
            query_list = [query_list]

        if "e5" in self.model_name.lower():
            if is_query:
                query_list = [f"query: {query}" for query in query_list]
            else:
                query_list = [f"passage: {query}" for query in query_list]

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
        query_emb = pooling(
            output.pooler_output,
            output.last_hidden_state,
            inputs["attention_mask"],
            self.pooling_method,
        )
        query_emb = torch.nn.functional.normalize(query_emb, dim=-1)

        query_emb = query_emb.detach().cpu().numpy()
        query_emb = query_emb.astype(np.float32, order="C")

        del inputs, output
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return query_emb


class SimpleDenseRetriever:
    """A standalone dense retriever backed by FAISS and a JSONL corpus."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        pooling_method: str,
        max_length: int,
        use_fp16: bool,
        index_path: str,
        corpus_path: str,
        topk: int,
        faiss_gpu: bool = False,
    ):
        # Import faiss lazily so environments without faiss can still use Encoder for semantic clustering.
        try:
            import faiss  # type: ignore
        except Exception as e:
            raise RuntimeError(
                f"faiss is required for SimpleDenseRetriever but is not available: {e}. "
                "If you only need embeddings, import and use Encoder directly."
            ) from e

        self.encoder = Encoder(
            model_name=model_name,
            model_path=model_path,
            pooling_method=pooling_method,
            max_length=max_length,
            use_fp16=use_fp16,
        )
        self.index = faiss.read_index(index_path)
        if faiss_gpu and torch.cuda.is_available():
            print("Using GPU for FAISS.")
            co = faiss.GpuMultipleClonerOptions()
            co.useFloat16 = True
            co.shard = True
            self.index = faiss.index_cpu_to_all_gpus(self.index, co=co)

        self.corpus = load_corpus(corpus_path)
        self.topk = topk

    def search(self, queries: Union[List[str], str], num: int = None):
        """Performs a search for a single query or batch of queries."""
        if isinstance(queries, str):
            queries = [queries]
        if num is None:
            num = self.topk
        query_embs = self.encoder.encode(queries)
        scores, idxs = self.index.search(query_embs, k=num)

        results = []
        for i in range(len(queries)):
            results.append(load_docs(self.corpus, idxs[i]))
        return results, scores.tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test standalone SimpleDenseRetriever.")
    parser.add_argument("--index_path", type=str, default=os.environ.get("RETRIEVER_INDEX_PATH", ""), required=False)
    parser.add_argument("--corpus_path", type=str, default=os.environ.get("RETRIEVER_CORPUS_PATH", ""), required=False)
    parser.add_argument("--model_path", type=str, default=os.environ.get("E5_MODEL_PATH", "intfloat/e5-base-v2"))
    parser.add_argument("--model_name", type=str, default="e5")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument(
        "--query",
        type=str,
        default="Which magazine was started first Arthur's Magazine or First for Women?",
    )
    args = parser.parse_args()

    if not args.index_path or not args.corpus_path:
        raise SystemExit("Please specify --index_path and --corpus_path (or set RETRIEVER_INDEX_PATH/RETRIEVER_CORPUS_PATH).")

    retriever = SimpleDenseRetriever(
        model_name=args.model_name,
        model_path=args.model_path,
        pooling_method="mean",
        max_length=256,
        use_fp16=True,
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        topk=args.topk,
        faiss_gpu=False,
    )

    print(f"Searching for: '{args.query}'")
    results, scores = retriever.search(args.query)

    print("\n--- Top Results ---")
    for i, (doc, score) in enumerate(zip(results[0], scores[0])):
        contents = doc.get("contents", "")
        title = contents.split("\n")[0].strip('"')
        text = "\n".join(contents.split("\n")[1:])
        print(f"Rank {i + 1} (Score: {score:.4f}):")
        print(f"  Title: {title}")
        print(f"  Length: {len(contents)} characters")
        print(f"  Text: {text[:300]}...")
        print("-" * 20)
