import dataclasses, random, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from graphagent_context import Config, GraphAgentContext
from graphagent_context.embedding import BGEM3Embedder, HashEmbedder


def make_llm(name):
    from graphagent_context.llm import OpenAIChat, HFChat, EchoLLM
    return {"gpt-4o-mini": OpenAIChat, "llama": HFChat, "echo": EchoLLM}[name]()


def make_system(args, cfg=None, ranker=None, policy=None):
    cfg = cfg or Config()
    random.seed(cfg.seed); np.random.seed(cfg.seed)
    emb = HashEmbedder() if args.embedder == "hash" else BGEM3Embedder(cfg.embed_model)
    reranker = None
    if args.rerank:
        from graphagent_context.retrieval import load_reranker
        reranker = load_reranker(cfg.rerank_model)
    return GraphAgentContext(cfg, emb, make_llm(args.llm), reranker, ranker, policy)


def add_common(ap):
    ap.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "narrativeqa", "qasper", "quality"])
    ap.add_argument("--split", default="validation")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--llm", default="gpt-4o-mini", choices=["gpt-4o-mini", "llama", "echo"])
    ap.add_argument("--embedder", default="bge-m3", choices=["bge-m3", "hash"])
    ap.add_argument("--rerank", action="store_true")
    return ap
