"""Domain data ingestion (Alg. 1) and hybrid retrieval (Alg. 2, Eqs. 5-9)."""
import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
from .utils import tokenize


@dataclass
class Chunk:
    cid: int
    doc_id: str
    text: str


def chunk_documents(docs: Dict[str, str], words: int, overlap: int) -> List[Chunk]:
    """Eq. (2): split each document into chunks (fixed word windows)."""
    chunks, cid = [], 0
    step = max(1, words - overlap)
    for doc_id, text in docs.items():
        toks = text.split()
        for s in range(0, max(1, len(toks)), step):
            piece = " ".join(toks[s:s + words])
            if piece:
                chunks.append(Chunk(cid, doc_id, piece)); cid += 1
            if s + words >= len(toks):
                break
    return chunks


class BM25:
    """Okapi BM25 (Eq. 6)."""

    def __init__(self, texts: List[str], k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.len = np.array([sum(d.values()) for d in self.docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(self.len) else 1.0
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs), dtype=np.float32)
        for i, d in enumerate(self.docs):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / max(self.avg, 1e-6))
            s = 0.0
            for t in q:
                f = d.get(t, 0)
                if f:
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + norm)
            out[i] = s
        return out


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


class HybridRetriever:
    def __init__(self, cfg, embedder, reranker=None):
        self.cfg, self.emb, self.reranker = cfg, embedder, reranker
        self.chunks: List[Chunk] = []
        self.bm25: Optional[BM25] = None
        self.E: Optional[np.ndarray] = None
        self.faiss = None

    def index(self, docs: Dict[str, str]):
        self.chunks = chunk_documents(docs, self.cfg.chunk_words, self.cfg.chunk_overlap)
        texts = [c.text for c in self.chunks]
        self.bm25 = BM25(texts)
        self.E = self.emb.encode(texts).astype(np.float32)          # Eq. (3)
        try:                                                         # FAISS if present, numpy otherwise
            import faiss
            self.faiss = faiss.IndexFlatIP(self.E.shape[1])
            self.faiss.add(self.E)
        except Exception:
            self.faiss = None

    def _dense(self, q_emb: np.ndarray) -> np.ndarray:
        # embeddings are L2-normalised, so the inner product equals the cosine of Eq. (7)
        return self.E @ q_emb

    def retrieve(self, query: str):
        q_emb = self.emb.encode([query])[0]                          # Eq. (5)
        s_dense = self._dense(q_emb)
        if self.cfg.use_hybrid:
            s_bm = self.bm25.scores(query)
            s = self.cfg.lam * _minmax(s_dense) + (1 - self.cfg.lam) * _minmax(s_bm)  # Eq. (8)
        else:
            s = s_dense
        cand = np.argsort(-s)[: self.cfg.n_candidates]
        if self.reranker is not None and len(cand):
            rs = self.reranker.predict([(query, self.chunks[i].text) for i in cand])
            cand = cand[np.argsort(-np.asarray(rs))]
        top = cand[: self.cfg.top_k]                                 # Eq. (9)
        return [self.chunks[i] for i in top], q_emb


def load_reranker(name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name)
