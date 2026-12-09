"""Train the PPO compression policy. Needs a trained GAT (--gat) and an LLM for rewards (Eq. 18)."""
import argparse, torch
from common import add_common, make_system
from graphagent_context.datasets import load_examples
from graphagent_context.gat import GATRanker
from graphagent_context.ppo import PPOTrainer

ap = add_common(argparse.ArgumentParser()); ap.add_argument("--gat", default="gat.pt"); ap.add_argument("--out", default="ppo.pt")
ap.add_argument("--epochs", type=int, default=None)
args = ap.parse_args()
sys_ = make_system(args); cfg = sys_.cfg
items, ranker = [], None
for ex in load_examples(args.dataset, "train" if args.split == "validation" else args.split, args.n):
    sys_.index(ex["docs"])
    if ranker is None:
        probe = sys_.prepare(ex["question"])
        ranker = GATRanker(probe.graph.feats.shape[1], cfg); ranker.load_state_dict(torch.load(args.gat)); sys_.ranker = ranker
    prep = sys_.prepare(ex["question"])
    items.append((prep.state, (prep, ex["answers"])))
trainer = PPOTrainer(cfg, items[0][0].shape[0])
trainer.train(items, sys_.reward, args.epochs)
torch.save(trainer.net.state_dict(), args.out)
