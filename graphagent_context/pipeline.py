"""End-to-end GraphAgent-Context (Sec. 5.6): hybrid retrieval -> graph -> GAT ranking -> PPO compression -> verification."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
from .compress import compress
from .graph import build_graph, ContextGraph
from .metrics import f1_score
from .retrieval import HybridRetriever
from .utils import count_tokens
from .verification import MultiAgentVerifier, ANSWER_PROMPT


@dataclass
class Prepared:
    query: str
    chunks: list
    graph: ContextGraph
    scores: np.ndarray
    state: np.ndarray


@dataclass
class Result:
    answer: str
    context: List[str]
    ratio: float
    chunk_ids: List[int]
    prompt_tokens_context: int
    confidence: Optional[float] = None
    rounds: int = 0


def state_vector(q_emb, graph: ContextGraph, scores: np.ndarray, d: int) -> np.ndarray:
    """Eq. (17): s=[q, c, g] with c = mean sentence embedding and g = 4 graph statistics."""
    n = max(graph.n_sent, 1)
    c = graph.feats[: graph.n_sent, :d].mean(0) if graph.n_sent else np.zeros(d, np.float32)
    p = scores / (scores.sum() + 1e-8)
    ent = float(-(p * np.log(p + 1e-8)).sum() / np.log(len(p) + 1)) if len(p) > 1 else 0.0
    g = np.array([len(graph.nodes) / 200.0, graph.density, float(scores.mean()) if len(scores) else 0.0, ent], np.float32)
    return np.concatenate([q_emb, c, g]).astype(np.float32)


class GraphAgentContext:
    def __init__(self, cfg, embedder, llm, reranker=None, ranker=None, policy=None):
        self.cfg, self.emb, self.llm = cfg, embedder, llm
        self.retriever = HybridRetriever(cfg, embedder, reranker)
        self.ranker, self.policy = ranker, policy      # GATRanker / PPOTrainer (optional)
        self.verifier = MultiAgentVerifier(llm, embedder, cfg)
        self.d = embedder.dim

    def index(self, docs: Dict[str, str]):
        self.retriever.index(docs)

    def prepare(self, query: str) -> Prepared:
        chunks, q_emb = self.retriever.retrieve(query)
        graph = build_graph(chunks, q_emb, self.emb, self.cfg)
        if self.cfg.use_gat and self.ranker is not None:
            scores = self.ranker.score(graph)
        else:                                          # sentence-ranking fallback (no GAT): cosine to the question
            scores = np.clip(graph.feats[:, self.d], 0, 1)
        return Prepared(query, chunks, graph, scores, state_vector(q_emb, graph, scores, self.d))

    def choose_ratio(self, prep: Prepared) -> float:
        if self.cfg.use_ppo and self.policy is not None:
            return self.policy.ratio_for(prep.state)
        return self.cfg.fixed_ratio

    def answer(self, query: str, ratio: Optional[float] = None, prep: Optional[Prepared] = None) -> Result:
        prep = prep or self.prepare(query)
        ratio = ratio if ratio is not None else self.choose_ratio(prep)
        ctx = compress(prep.graph, prep.scores, ratio)
        ids = [c.cid for c in prep.chunks]
        if self.cfg.use_verifier:
            r = self.verifier.run(query, ctx)
            return Result(r.answer, ctx, ratio, ids, count_tokens("\n".join(ctx)), r.confidence, r.rounds)
        ans = self.verifier.answer_agent.generate(query, ctx)
        return Result(ans, ctx, ratio, ids, count_tokens("\n".join(ctx)))

    # ---- reward of Eq. (18): R = l1*F + l2*A - l3*C
    def reward(self, payload, ratio: float) -> float:
        prep, golds = payload
        ctx = compress(prep.graph, prep.scores, ratio)
        ans = self.verifier.answer_agent.generate(prep.query, ctx)
        F, _, _ = self.verifier.ver_agent.check(ans, ctx)
        A = f1_score(ans, golds)
        total = max(1, sum(count_tokens(prep.graph.nodes[i]) for i in range(prep.graph.n_sent)))
        C = sum(count_tokens(s) for s in ctx) / total
        return self.cfg.l1 * F + self.cfg.l2 * A - self.cfg.l3 * C


def baseline_rag_answer(system: GraphAgentContext, query: str) -> Result:
    """Standard RAG baseline: top-k chunks are passed to the LLM uncompressed."""
    chunks, _ = system.retriever.retrieve(query)
    ctx = [c.text for c in chunks]
    ans = system.verifier.answer_agent.generate(query, ctx)
    return Result(ans, ctx, 1.0, [c.cid for c in chunks], count_tokens("\n".join(ctx)))
