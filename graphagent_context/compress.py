"""Compression of the ranked context under a ratio rho (CR in Eq. 24, token based)."""
from typing import List
import numpy as np
from .utils import count_tokens


def compress(graph, scores: np.ndarray, ratio: float) -> List[str]:
    """Keep the highest scoring sentence nodes until `ratio` of the original tokens is used.
    Sentences are returned in their original order so the context stays readable."""
    n = graph.n_sent
    if n == 0:
        return []
    sent_scores = scores[:n].copy()
    # an entity node that scores highly lifts the sentences that mention it
    if len(scores) > n:
        for k in range(n, len(scores)):
            nb = np.where(graph.adj[k, :n])[0]
            sent_scores[nb] += 0.25 * scores[k] / max(1, len(nb)) ** 0.5
    toks = [count_tokens(graph.nodes[i]) for i in range(n)]
    budget = ratio * sum(toks)
    keep, used = [], 0
    for i in np.argsort(-sent_scores):
        if used + toks[i] > budget and keep:
            continue
        keep.append(int(i)); used += toks[i]
        if used >= budget:
            break
    return [graph.nodes[i] for i in sorted(keep)]
