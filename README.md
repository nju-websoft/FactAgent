# FactAgent

<p align="center">
  <b>Dense Process Supervision for Search Agents via Fact Utility Estimation</b><br>
  <em>EMNLP 2026</em>
</p>

<p align="center">
  <a href="https://github.com/nju-websoft/FactAgent/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-blue.svg" alt="License: GPL v3"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-green.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.5%2B-orange.svg" alt="PyTorch 2.5+">
  <img src="https://img.shields.io/badge/Venue-EMNLP%202026-purple.svg" alt="EMNLP 2026">
</p>

Official implementation of **"Dense Process Supervision for Search Agents via Fact Utility Estimation"** (EMNLP 2026).

> **Authors:** Rongzhi Zhu\*, Xiangyu Liu\*, Yi Liu, Shuo Zhang, Ruirui Zhang, Rui Wu, Tao Jiang, Zequn Sun, Wenhao Xu, Wei Hu  
> *State Key Laboratory for Novel Software Technology, Nanjing University & Ant Group*

---

## Overview

Reinforcement Learning (RL) for multi-hop search agents typically relies on sparse terminal outcome rewards, making intermediate credit assignment difficult across long trajectories.

**FactAgent** addresses this challenge with two tightly coupled components:

1. **Fact-Centric Search Agent (`Search -> Assert -> Answer`)**: Instead of accumulating raw textual interaction history (ReAct), FactAgent maintains an explicit, compact **Fact Store** of structured triples `(subject, relation, object)` paired with short evidence summaries. At each step, the agent observes only `(Q, o_t, F_t)`, keeping context length nearly constant across reasoning turns.
2. **Bayesian Fact Utility Estimation & Dense Process Supervision**:
   - **Two-Stage Semantic Clustering**: Extracts asserted triples across GRPO group rollouts and groups semantically equivalent facts via E5 embedding similarity ($\sigma_{\text{sim}} = 0.95$) followed by deterministic logical rule verification (negation consistency, exact numeric matching, relation similarity, and bidirectional subject–object inversion).
   - **Bayesian Posterior Utility**: Estimates each cluster's latent success probability with Beta smoothing ($\epsilon = 0.5$) and computes its relative utility $V(C_k) = P(C_k) - \bar{P}_{\text{group}}$.
   - **Potential-Based Reward Shaping (PBRS) & Credit Assignment**: Defines state potential $\Phi(s_t) = \tanh(\sum_{C \in \mathcal{U}_t} V(C))$, computes incremental shaping reward $\Delta\Phi_t = \Phi(s_t) - \Phi(s_{t-1})$, and redistributes $\alpha = 0.2$ of each `assert` shaping reward back to the causal preceding `search` step ($1 - \alpha = 0.8$ to `assert`).
   - **Action-Level GRPO**: Combines outcome and process advantages as $A^{\text{total}}_{i,j} = A^{\text{outcome}}_i + \Omega \cdot r^{\text{proc}}_{i,j}$ ($\Omega = 0.5$) via trace-splitting in VERL.

---

## Main Results (Exact Match, %)

Evaluated on 7 QA benchmarks using the local Wiki-18 E5 dense index (`pass@1` Exact Match; weighted average across all 51,713 test questions):

| Model | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | **Avg.** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-3B-Instruct** | | | | | | | | |
| FactAgent (w/o RL) | 22.1 | 41.1 | 20.1 | 26.1 | 23.3 | 4.3 | 18.4 | 25.7 |
| **FactAgent (w/ RL)** | **43.9** | **60.3** | **42.3** | **42.6** | **43.1** | **16.9** | 32.8 | **45.4** |
| **Qwen2.5-7B-Instruct** | | | | | | | | |
| FactAgent (w/o RL) | 33.0 | 55.1 | 36.7 | 29.2 | 23.8 | 9.1 | 20.8 | 34.9 |
| **FactAgent (w/ RL)** | **46.3** | **69.4** | **46.7** | **44.6** | **51.5** | **19.4** | **44.0** | **51.2** |

---

## Repository Structure

```text
FactAgent/
├── environment/
│   ├── agent.py                       # FactAgent MDP environment (Search/Assert/Answer + system prompt)
│   ├── fact_clustering.py             # Two-stage semantic fact clustering (Section 4.2 & Appendix C)
│   ├── process_supervision.py         # Bayesian utility, PBRS shaping, Search-Assert attribution, GRPO advantage
│   ├── rollout.py                     # Custom VERL multi-turn rollout & action-level trace-splitting
│   ├── fact_store_rollout_v1.py       # VERL rollout registry entrypoint
│   ├── reward_utils.py                # Answer-level EM/F1 outcome reward & precomputed_reward_fn
│   └── retriever_server.py            # Multi-GPU / CPU FAISS + E5 FastAPI server with dynamic batching
├── scripts/
│   ├── start_sharded_retriever.sh     # Launch Wiki-18 dense retriever server
│   ├── train_grpo.sh                  # Main GRPO training script (Table 3 defaults)
│   ├── evaluate.py                    # Multi-benchmark pass@1 EM evaluator (with VERL FSDP auto-merge)
│   └── eval_all_benchmarks.sh         # Evaluate all 7 QA benchmarks and compute weighted average EM
├── verl/                              # Customized VERL (trace-splitting, DP padding, PrecomputedRewardManager)
├── simple_retrieval.py                # Shared E5 dense Encoder & standalone FAISS retriever
├── prepare_dataset.py                 # Build VERL train/val parquet files from NQ + HotpotQA JSONLs
├── tests/
│   └── test_factagent_core.py         # CPU unit tests for agent, clustering, Bayesian utility & PBRS
├── requirements.txt
└── LICENSE
```

---

## Installation

### 1. Clone & Set Up Environment

We recommend Python 3.10+ with PyTorch (CUDA 12.x), vLLM, Ray, and FAISS:

```bash
git clone https://github.com/nju-websoft/FactAgent.git
cd FactAgent

conda create -n factagent python=3.11 -y
conda activate factagent

# Install PyTorch matching your CUDA version, then install dependencies:
pip install -r requirements.txt

# Install FAISS-GPU (for multi-GPU sharding) or faiss-cpu (for CPU-only retrieval):
conda install -c pytorch -c nvidia faiss-gpu=1.8.0 -y
# or: pip install faiss-cpu
```

### 2. Download Models, Corpus, and Datasets

Following Search-R1 and FlashRAG:

1. **Backbone LLMs**: Download [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) and/or [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct).
2. **Dense Encoder**: Download [`intfloat/e5-base-v2`](https://huggingface.co/intfloat/e5-base-v2) (used for both Wiki-18 retrieval and semantic fact clustering).
3. **Wiki-18 Corpus & FAISS Index**: Download `wiki-18.jsonl` and `e5_Flat.index` from [Search-R1 / FlashRAG](https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index).
4. **QA Datasets**: Download the 7 QA benchmarks (`nq`, `triviaqa`, `popqa`, `hotpotqa`, `2wikimultihopqa`, `musique`, `bamboogle`) from [`RUC-NLPIR/FlashRAG_datasets`](https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets) into `<FLASHRAG_DATA_DIR>/<dataset>/<split>.jsonl`.

---

## Quick Start

### Step 1: Prepare Training & Validation Data

Merge the NQ and HotpotQA training splits into VERL parquet format:

```bash
python3 prepare_dataset.py \
  --nq_train_jsonl /path/to/FlashRAG/nq/train.jsonl \
  --hotpot_train_jsonl /path/to/FlashRAG/hotpotqa/train.jsonl \
  --flashrag_hotpot_dev /path/to/FlashRAG/hotpotqa/dev.jsonl \
  --flashrag_nq_test /path/to/FlashRAG/nq/test.jsonl \
  --output_dir ./data/hotpotqa_nq_parquet
```

### Step 2: Start the Dense Retriever Server

In a dedicated terminal (or background session), start the Wiki-18 dense retriever server:

```bash
export RETRIEVER_MODEL_PATH=/path/to/e5-base-v2
export RETRIEVER_INDEX_PATH=/path/to/e5_Flat.index
export RETRIEVER_CORPUS_PATH=/path/to/wiki-18.jsonl
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# Tip: set FAISS_USE_GPU=0 and CUDA_VISIBLE_DEVICES="" to serve the 21M index on CPU RAM (0 GB VRAM).

bash scripts/start_sharded_retriever.sh
```

Verify readiness with `curl http://127.0.0.1:8085/healthz`.

### Step 3: Run GRPO Training

Train FactAgent with the default hyperparameters from Paper Table 3 (8x A100 GPUs):

```bash
export MODEL_PATH=/path/to/Qwen2.5-7B-Instruct
export E5_MODEL_PATH=/path/to/e5-base-v2
export DATA_DIR=./data/hotpotqa_nq_parquet
export EXP_NAME=factagent_qwen2.5_7b_grpo
# Optional: export WANDB_API_KEY=<your_key>

bash scripts/train_grpo.sh
```

### Step 4: Evaluate on All 7 QA Benchmarks

Ensure the retriever server is running, then evaluate either a HuggingFace model or a VERL FSDP actor checkpoint (`--verl_ckpt_dir` automatically merges FSDP shards to HuggingFace format before vLLM inference):

```bash
export FLASHRAG_DATA_DIR=/path/to/FlashRAG_datasets
export VERL_CKPT_DIR=./checkpoints/factagent_qwen2.5_7b_grpo/global_step_500/actor
export OUTPUT_DIR=./results/factagent_7b_eval
export TP=4

bash scripts/eval_all_benchmarks.sh
```

Or evaluate a single benchmark with `scripts/evaluate.py`:

```bash
python3 scripts/evaluate.py \
  --datasets hotpotqa \
  --local_data_path /path/to/FlashRAG_datasets \
  --model_path /path/to/merged_hf_model \
  --retriever_url http://127.0.0.1:8085/search \
  --tp 4 \
  --output_dir ./results/hotpotqa_eval
```

---

## Running Unit Tests (CPU)

Lightweight tests verify the FactAgent state machine, JSON action parsing, EM/F1 reward scoring, two-stage semantic clustering rules, Bayesian utility estimation, and PBRS credit assignment without requiring GPUs:

```bash
pytest tests/test_factagent_core.py -v
```

---

## Key VERL Modifications

The bundled `verl/` directory contains targeted extensions over upstream VERL:
- `verl/workers/rollout/base.py`: Registers the `fact_store` rollout (`environment.fact_store_rollout_v1.FactStoreRolloutV1`).
- `verl/workers/reward_manager/precomputed.py`: Adds `PrecomputedRewardManager` to consume rollout-computed per-step hybrid advantages directly.
- `verl/trainer/ppo/ray_trainer.py`: Supports dynamic batch sizes after trace-splitting, DP-divisible dummy padding, and logging of `fs_metric__*` diagnostics.
- `verl/workers/fsdp_workers.py` & `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py`: Version compatibility guards, automatic `flash_attention_2 -> sdpa` fallback, and Ray local rank handling.

---

## Acknowledgements

This codebase builds upon [VERL](https://github.com/volcengine/verl), [Search-R1](https://github.com/PeterGriffinJin/Search-R1), and [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG). We thank the authors for their open-source contributions.

---

## License

This repository is licensed under the [GNU General Public License v3.0](LICENSE).

---

## Citation

If you find FactAgent useful in your research, please consider citing:

```bibtex
@inproceedings{zhu2026factagent,
  title={Dense Process Supervision for Search Agents via Fact Utility Estimation},
  author={Zhu, Rongzhi and Liu, Xiangyu and Liu, Yi and Zhang, Shuo and Zhang, Ruirui and Wu, Rui and Jiang, Tao and Sun, Zequn and Xu, Wenhao and Hu, Wei},
  booktitle={Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year={2026}
}
```
