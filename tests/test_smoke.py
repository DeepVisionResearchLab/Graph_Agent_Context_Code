"""Runs without torch/network: python -m pytest tests -q   (GAT/PPO tests skip if torch is missing)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pytest
from graphagent_context import Config, GraphAgentContext, baseline_rag_answer
from graphagent_context.embedding import HashEmbedder
from graphagent_context.llm import EchoLLM
from graphagent_context.retrieval import BM25
from graphagent_context import metrics as M

DOCS = {
 "d1": "Marie Curie was born in Warsaw. She won the Nobel Prize in Physics in 1903. Curie later won a second Nobel Prize in Chemistry. " * 3,
 "d2": "The Eiffel Tower is in Paris. It was completed in 1889 for the World's Fair. Gustave Eiffel's company built the tower. " * 3,
 "d3": "Photosynthesis converts light into chemical energy. Plants use chlorophyll to absorb sunlight. " * 4}


def system(**kw):
    cfg = Config(chunk_words=40, chunk_overlap=5, top_k=4, sim_threshold=0.3, **kw)
    s = GraphAgentContext(cfg, HashEmbedder(), EchoLLM()); s.index(DOCS); return s


def test_bm25_prefers_matching_chunk():
    b = BM25(["paris eiffel tower", "photosynthesis plants", "warsaw curie"])
    assert int(np.argmax(b.scores("who built the eiffel tower"))) == 0


def test_graph_and_compression_ratio():
    s = system(); prep = s.prepare("Where was Marie Curie born?")
    g = prep.graph
    assert g.adj.shape[0] == len(g.nodes) and g.adj.diagonal().all() and (g.adj == g.adj.T).all()
    assert prep.state.shape[0] == 2 * s.d + 4
    from graphagent_context.compress import compress
    from graphagent_context.utils import count_tokens
    full = sum(count_tokens(x) for x in g.nodes[: g.n_sent])
    small = sum(count_tokens(x) for x in compress(g, prep.scores, 0.3))
    assert small <= 0.3 * full + max(count_tokens(x) for x in g.nodes[: g.n_sent])


def test_pipeline_runs_and_reduces_tokens():
    s = system(); q = "Where was Marie Curie born?"
    r = s.answer(q, ratio=0.3); base = baseline_rag_answer(s, q)
    assert isinstance(r.answer, str) and r.prompt_tokens_context <= base.prompt_tokens_context


def test_metrics():
    assert M.exact_match("The Paris", ["paris"]) == 1.0
    assert abs(M.f1_score("born in Warsaw", ["Warsaw"]) - 0.5) < 1e-6
    assert M.rouge_l("a b c", ["a b c"]) == 1.0
    assert abs(M.cost_reduction(8432, 4216) - 50.0) < 1e-6


def test_gat_and_ppo_shapes():
    torch = pytest.importorskip("torch")
    from graphagent_context.gat import GATRanker
    from graphagent_context.ppo import PPOTrainer
    s = system(); prep = s.prepare("Where was Marie Curie born?")
    rk = GATRanker(prep.graph.feats.shape[1], s.cfg)
    sc = rk.score(prep.graph); assert sc.shape[0] == len(prep.graph.nodes) and ((0 <= sc) & (sc <= 1)).all()
    tr = PPOTrainer(s.cfg, prep.state.shape[0]); assert tr.ratio_for(prep.state) in s.cfg.ratios
    s.cfg.batch_size = 2
    items = [(prep.state, (prep, ["Warsaw"]))] * 4
    tr.train(items, s.reward, epochs=1)
