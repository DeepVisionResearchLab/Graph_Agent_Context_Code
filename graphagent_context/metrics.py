"""Metrics of Sec. 6.4 (Eqs. 19-23). Faithfulness and answer relevancy are RAGAS scores in the paper;
`faithfulness_proxy` below is only a cheap stand-in - run RAGAS itself for paper-comparable numbers."""
import math
import re
import string
from collections import Counter
from typing import List


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, golds) -> float:                       # Eq. (19), per example
    return float(any(normalize(pred) == normalize(g) for g in golds))


def f1_score(pred, golds) -> float:                          # Eq. (20), token level, max over references
    best = 0.0
    p = normalize(pred).split()
    for g in golds:
        gt = normalize(g).split()
        common = Counter(p) & Counter(gt); n = sum(common.values())
        if n == 0: continue
        pr, rc = n / len(p), n / len(gt)
        best = max(best, 2 * pr * rc / (pr + rc))
    return best


def _lcs(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def rouge_l(pred, golds) -> float:
    best = 0.0
    p = normalize(pred).split()
    for g in golds:
        gt = normalize(g).split()
        if not p or not gt: continue
        l = _lcs(p, gt)
        if l == 0: continue
        pr, rc = l / len(p), l / len(gt)
        best = max(best, 2 * pr * rc / (pr + rc))
    return best


def bleu(pred, golds, max_n=4) -> float:
    """Sentence BLEU with add-one smoothing (use sacrebleu for corpus-level numbers)."""
    p = normalize(pred).split()
    if not p: return 0.0
    refs = [normalize(g).split() for g in golds]
    logs = 0.0
    for n in range(1, max_n + 1):
        pn = Counter(tuple(p[i:i + n]) for i in range(len(p) - n + 1))
        mx = Counter()
        for r in refs:
            for k, v in Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1)).items():
                mx[k] = max(mx[k], v)
        clip = sum(min(v, mx[k]) for k, v in pn.items())
        logs += math.log((clip + 1) / (max(sum(pn.values()), 0) + 1))
    rl = min(len(r) for r in refs) if refs else 1
    bp = 1.0 if len(p) > rl else math.exp(1 - rl / max(len(p), 1))
    return bp * math.exp(logs / max_n)


def context_precision(retrieved_ids: List[int], relevant_ids) -> float:       # Eq. (21)
    return len(set(retrieved_ids) & set(relevant_ids)) / max(1, len(retrieved_ids))


def context_recall(retrieved_ids: List[int], relevant_ids) -> float:          # Eq. (22)
    return len(set(retrieved_ids) & set(relevant_ids)) / max(1, len(set(relevant_ids)))


def cost_reduction(baseline_cost, proposed_cost) -> float:                    # Eq. (23)
    return 100.0 * (baseline_cost - proposed_cost) / baseline_cost


def compression_ratio(l_orig, l_comp) -> float:                               # Eq. (24)
    return 100.0 * l_comp / l_orig


def weak_labels(sentences, answers, support_texts=None, thr=0.5) -> List[int]:
    """0/1 label per sentence for GAT training: sentence overlaps a gold supporting
    fact, or (without supporting facts) contains a gold answer string."""
    out = []
    for s in sentences:
        ns = normalize(s)
        y = 0
        if support_texts:
            y = int(any(f1_score(s, [t]) >= thr for t in support_texts))
        else:
            y = int(any(normalize(a) and normalize(a) in ns for a in answers))
        out.append(y)
    return out


def faithfulness_proxy(answer, context_sents) -> float:
    """Fraction of answer tokens that occur in the context. NOT RAGAS."""
    a = normalize(answer).split()
    c = set(normalize(" ".join(context_sents)).split())
    return sum(w in c for w in a) / max(1, len(a))
