"""Multi-agent verification (Sec. 5.5, Alg. 5): retrieval agent, answer agent, verification agent."""
import re
from dataclasses import dataclass, field
from typing import List
import numpy as np
from .utils import split_sentences

ANSWER_PROMPT = ("Answer the question using only the context. Be concise.\n"
                 "Context:\n{context}\n\nQuestion: {question}\n{feedback}Answer:")
CLAIM_PROMPT = ("Is the claim supported by the evidence? Reply with one word: yes, no or contradicted.\n"
                "Claim: {claim}\nEvidence:\n{evidence}")


@dataclass
class VerifyResult:
    answer: str
    confidence: float
    rounds: int
    unsupported: List[str] = field(default_factory=list)
    contradictions: List[str] = field(default_factory=list)


class AnswerAgent:
    def __init__(self, llm): self.llm = llm

    def generate(self, question, context_sents, feedback=None, max_tokens=96):
        fb = ""
        if feedback:
            fb = "These statements were not supported by the context and must be removed or corrected:\n- " + \
                 "\n- ".join(feedback) + "\n"
        return self.llm.generate(ANSWER_PROMPT.format(context="\n".join(context_sents), question=question, feedback=fb),
                                 max_tokens)


class RetrievalAgent:
    """Selects the sentences that best support the answer (embedding similarity)."""

    def __init__(self, embedder, m=5):
        self.emb, self.m = embedder, m

    def support(self, answer, context_sents):
        if not context_sents:
            return []
        E = self.emb.encode(context_sents); a = self.emb.encode([answer])[0]
        idx = np.argsort(-(E @ a))[: self.m]
        return [context_sents[i] for i in sorted(idx)]


class VerificationAgent:
    def __init__(self, llm): self.llm = llm

    def check(self, answer, evidence):
        claims = split_sentences(answer) or [answer]
        ev = "\n".join(evidence)
        bad, contra, ok = [], [], 0
        for c in claims:
            r = self.llm.generate(CLAIM_PROMPT.format(claim=c, evidence=ev), 4).lower()
            if r.startswith("yes"): ok += 1
            elif r.startswith("contra"): contra.append(c); bad.append(c)
            else: bad.append(c)
        return ok / len(claims), bad, contra


class MultiAgentVerifier:
    def __init__(self, llm, embedder, cfg):
        self.cfg = cfg
        self.answer_agent, self.retr_agent, self.ver_agent = AnswerAgent(llm), RetrievalAgent(embedder), VerificationAgent(llm)

    def run(self, question, context_sents) -> VerifyResult:
        ans = self.answer_agent.generate(question, context_sents)                 # step 1
        conf, bad, contra = 1.0, [], []
        for r in range(1, self.cfg.verify_rounds + 1):
            evidence = self.retr_agent.support(ans, context_sents)                # step 2
            conf, bad, contra = self.ver_agent.check(ans, evidence)               # steps 3-5
            if conf >= self.cfg.verify_threshold and not contra:
                return VerifyResult(ans, conf, r, bad, contra)
            ans = self.answer_agent.generate(question, context_sents, feedback=bad)   # step 6
        return VerifyResult(ans, conf, self.cfg.verify_rounds, bad, contra)       # steps 7-8
