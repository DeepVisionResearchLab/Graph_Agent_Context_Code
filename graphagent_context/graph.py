"""Context graph G=(V,E) over the retrieved evidence (Eqs. 12-13, Alg. 3 step 1-2)."""
import re
from dataclasses import dataclass
from typing import List
import numpy as np
from .utils import split_sentences

_CAP = re.compile(r"\b(?:[A-Z][\w'-]+(?:\s+(?:of|the|de|van|von|[A-Z][\w'-]+))*)")
_STOP = {"The", "A", "An", "In", "On", "It", "He", "She", "They", "This", "That", "We", "I", "As", "At", "By", "For", "And", "But"}
_nlp = None


def extract_entities(sentence: str) -> List[str]:
    """spaCy NER when available, otherwise capitalised phrases (rough fallback)."""
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        except Exception:
            _nlp = False
    if _nlp:
        return list({e.text.strip() for e in _nlp(sentence).ents if len(e.text.strip()) > 1})
    ents = [m.group(0).strip() for m in _CAP.finditer(sentence)]
    return list({e for e in ents if e not in _STOP and len(e) > 1})


@dataclass
class ContextGraph:
    nodes: List[str]            # node texts
    ntype: np.ndarray           # 0 = sentence, 1 = entity
    feats: np.ndarray           # N x (d+3) node features
    adj: np.ndarray             # N x N, Eq. (13), includes self loops
    sent_idx: List[int]         # indices of sentence nodes (in original text order)
    n_sent: int

    @property
    def density(self) -> float:
        n = len(self.nodes)
        return float((self.adj.sum() - n) / max(1, n * (n - 1)))


def build_graph(chunks, q_emb, embedder, cfg) -> ContextGraph:
    sents = []
    for c in chunks:
        sents.extend(split_sentences(c.text))
    sents = list(dict.fromkeys(sents))[: cfg.max_sentences]     # dedupe, keep order
    S = embedder.encode(sents)
    ent_sents = {}
    for i, s in enumerate(sents):
        for e in extract_entities(s):
            ent_sents.setdefault(e, []).append(i)
    ents = sorted(ent_sents, key=lambda e: -len(ent_sents[e]))[: cfg.max_entities]
    n_s, n_e = len(sents), len(ents)
    N = n_s + n_e
    A = np.eye(N, dtype=bool)
    if n_s:
        sim = S @ S.T
        A[:n_s, :n_s] |= sim >= cfg.sim_threshold                       # semantic similarity
        for i in range(n_s - 1):                                         # neighbouring sentences
            if sim[i, i + 1] >= cfg.sim_threshold * 0.6:
                A[i, i + 1] = A[i + 1, i] = True
    E = np.zeros((n_e, S.shape[1]), dtype=np.float32) if n_s else np.zeros((0, 1), np.float32)
    for k, e in enumerate(ents):
        idx = ent_sents[e]
        E[k] = S[idx].mean(0)
        for i in idx:
            A[n_s + k, i] = A[i, n_s + k] = True                         # entity-sentence relation
    for i in range(n_s):                                                 # co-occurrence of entities in a sentence
        in_s = [n_s + k for k, e in enumerate(ents) if i in ent_sents[e]]
        for a in in_s:
            for b in in_s:
                A[a, b] = True
    X = np.concatenate([S, E], 0) if n_e else S
    qsim = X @ q_emb if len(X) else np.zeros(0, np.float32)
    ntype = np.array([0] * n_s + [1] * n_e)
    onehot = np.stack([ntype == 0, ntype == 1], 1).astype(np.float32)
    feats = np.concatenate([X, qsim[:, None], onehot], 1).astype(np.float32)
    return ContextGraph(sents + ents, ntype, feats, A, list(range(n_s)), n_s)
