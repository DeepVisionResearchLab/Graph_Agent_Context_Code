"""Hyperparameters aligned with Section 3 and Section 4.2 of the manuscript."""
from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # --- Ingestion & Hybrid Retrieval (Sec. 3.2, Alg. 1-2, Eq. 2) ---
    chunk_words: int = 120
    chunk_overlap: int = 20
    embed_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    lam: float = 0.60                 # lambda in Eq. (2), dense weight
    n_candidates: int = 30            # top hybrid candidates before re-ranking
    top_k: int = 8                    # top-k passages retained in C0

    # --- Context Graph Construction (Sec. 3.3, Alg. 3, Eq. 3) ---
    sim_threshold: float = 0.55       # cosine threshold tau_sim for semantic edges
    max_sentences: int = 160          # cap on sentence nodes |V_s|
    max_entities: int = 80            # cap on entity nodes |V_e|

    # --- 2-Layer Graph Attention Network (Sec. 3.3 & 4.2, Eqs. 4-6) ---
    gat_layers: int = 2
    gat_hidden: int = 256
    gat_heads: int = 8
    gat_dropout: float = 0.2
    gat_lr: float = 1e-3

    # --- PPO Adaptive Compression Policy (Sec. 3.4 & 4.2, Alg. 4, Eqs. 7-8) ---
    ratios: List[float] = field(default_factory=lambda: [0.20, 0.30, 0.40, 0.50, 0.60, 0.70])
    ppo_lr: float = 3e-4
    gamma: float = 0.99
    clip: float = 0.2
    batch_size: int = 64
    epochs: int = 50
    ppo_inner_epochs: int = 4
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    # Composite reward Eq. (8): R = l1*F + l2*A - l3*(L_c / L_0)
    l1: float = 1.0
    l2: float = 1.0
    l3: float = 0.5

    # --- Multi-Agent Verification Protocol (Sec. 3.5, Alg. 5) ---
    verify_rounds: int = 2
    verify_threshold: float = 0.80

    # --- Ablation & Sensitivity Switches (Sec. 5.4, Table 6) ---
    use_hybrid: bool = True           # Hybrid retrieval (BM25 + BGE-M3)
    use_gat: bool = True              # Graph Attention Network ranking
    use_ppo: bool = True              # PPO adaptive compression
    use_verifier: bool = True         # Multi-agent verification loop
    fixed_ratio: float = 0.50         # Static retention ratio when use_ppo=False
    seed: int = 42
