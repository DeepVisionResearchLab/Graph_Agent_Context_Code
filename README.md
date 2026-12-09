# GraphAgent-Context

Official reference implementation for **GraphAgent-Context: Graph-Aware Reinforcement Compression and Multi-Agent Verification for Cost-Efficient Retrieval-Augmented Question Answering**.

## Architecture Mapping (Paper to Code)

| Paper Section / Algorithm | Module | Description |
| :--- | :--- | :--- |
| Sec. 3.2, Alg. 1–2, Eq. (2) | `graphagent_context/retrieval.py` | Word-window chunking (`120` words, `20` overlap), Okapi BM25 + `BAAI/bge-m3` dense hybrid fusion (`λ = 0.60`), and `BAAI/bge-reranker-v2-m3` cross-encoder re-ranking (`k = 8`). |
| Sec. 3.3, Alg. 3, Eq. (3) | `graphagent_context/graph.py` | Query-conditioned heterogeneous entity–sentence graph construction (`τ_sim = 0.55`, max `160` sentences, max `80` entities). |
| Sec. 3.3, Eqs. (4)–(6) | `graphagent_context/gat.py` | 2-layer, 8-head Graph Attention Network (`hidden = 256`, `dropout = 0.2`) for relational node salience scoring. |
| Sec. 3.4, Alg. 4, Eqs. (7)–(8) | `graphagent_context/ppo.py`, `pipeline.py` | Discrete-action PPO compression policy over retention budgets `{0.20, 0.30, 0.40, 0.50, 0.60, 0.70}` (`lr = 3e-4`, `ε = 0.2`, `50` epochs). |
| Sec. 3.5, Alg. 5 | `graphagent_context/verification.py` | Three-agent iterative verification protocol (`AnswerAgent`, `RetrievalAgent`, `VerificationAgent`, `τ_ver = 0.80`, `R_max = 2`). |
| Sec. 4.3, Eq. (9) | `graphagent_context/metrics.py` | Exact Match, token F1, ROUGE-L, BLEU, Context Precision/Recall, and relative token cost reduction. |
| Sec. 5.4, Table 6 | `graphagent_context/config.py`, `scripts/evaluate.py` | Component ablation flags (`no_hr`, `no_gar`, `no_ppo`, `no_va`) and fixed compression ratio sweep (`ratio`). |

## Installation & Quick Start

```bash
pip install -r requirements.txt
python -m pytest tests -q

cd scripts
python train_gat.py  --dataset hotpotqa --n 1000 --llm gpt-4o-mini --rerank
python train_ppo.py  --dataset hotpotqa --n 1000 --llm gpt-4o-mini --rerank
python evaluate.py   --dataset hotpotqa --variant full   --rerank --out full.json
python evaluate.py   --dataset hotpotqa --variant rag    --rerank --out rag.json
python evaluate.py   --dataset hotpotqa --variant no_gar --rerank --out no_gar.json
python evaluate.py   --dataset hotpotqa --variant ratio  --ratio 0.5 --rerank --out cr50.json
```

For offline smoke verification without GPU or API keys:
```bash
python evaluate.py --dataset hotpotqa --n 10 --llm echo --embedder hash --variant full
```
