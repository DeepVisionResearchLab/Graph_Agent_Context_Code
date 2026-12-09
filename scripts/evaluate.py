"""Evaluate variants (full model, ablations of Sec. 8.1, fixed-ratio sweep of Table 8, RAG baseline)."""
import argparse, json, dataclasses, time
import numpy as np, torch
from common import add_common, make_system
from graphagent_context import Config, baseline_rag_answer
from graphagent_context.datasets import load_examples
from graphagent_context.gat import GATRanker
from graphagent_context.ppo import PPOTrainer
from graphagent_context import metrics as M

ap = add_common(argparse.ArgumentParser())
ap.add_argument("--variant", default="full", choices=["rag", "full", "no_hr", "no_gar", "no_ppo", "no_va", "ratio"])
ap.add_argument("--ratio", type=float, default=0.5); ap.add_argument("--gat", default="gat.pt"); ap.add_argument("--ppo", default="ppo.pt")
ap.add_argument("--out", default=None)
args = ap.parse_args()

cfg = Config()
if args.variant == "no_hr": cfg.use_hybrid = False
if args.variant == "no_gar": cfg.use_gat = False
if args.variant == "no_ppo": cfg.use_ppo = False
if args.variant == "no_va": cfg.use_verifier = False
if args.variant == "ratio": cfg.use_ppo, cfg.fixed_ratio = False, args.ratio
sys_ = make_system(args, cfg)
exs = load_examples(args.dataset, args.split, args.n)
rows, ranker, policy = [], None, None
for ex in exs:
    sys_.index(ex["docs"])
    if args.variant != "rag" and cfg.use_gat and ranker is None:
        probe = sys_.prepare(ex["question"])
        ranker = GATRanker(probe.graph.feats.shape[1], cfg); ranker.load_state_dict(torch.load(args.gat)); sys_.ranker = ranker
        if cfg.use_ppo:
            policy = PPOTrainer(cfg, probe.state.shape[0]); policy.net.load_state_dict(torch.load(args.ppo)); sys_.policy = policy
    before = (sys_.llm.usage.prompt, sys_.llm.usage.completion)
    t0 = time.time()
    r = baseline_rag_answer(sys_, ex["question"]) if args.variant == "rag" else sys_.answer(ex["question"])
    dt = time.time() - t0
    rows.append(dict(em=M.exact_match(r.answer, ex["answers"]), f1=M.f1_score(r.answer, ex["answers"]),
                     rouge_l=M.rouge_l(r.answer, ex["answers"]), bleu=M.bleu(r.answer, ex["answers"]),
                     prompt_tokens=sys_.llm.usage.prompt - before[0], completion_tokens=sys_.llm.usage.completion - before[1],
                     time=dt, ratio=r.ratio, faith_proxy=M.faithfulness_proxy(r.answer, r.context)))
summary = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
summary.update(variant=args.variant, dataset=args.dataset, n=len(rows))
print(json.dumps(summary, indent=2))
if args.out: json.dump(dict(summary=summary, rows=rows), open(args.out, "w"), indent=1)
