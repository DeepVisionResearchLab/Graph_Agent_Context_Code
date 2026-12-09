"""Train the GAT ranker with weak sentence labels (see gat.train_ranker)."""
import argparse, torch
from common import add_common, make_system
from graphagent_context.datasets import load_examples
from graphagent_context.gat import GATRanker, train_ranker
from graphagent_context.metrics import weak_labels

ap = add_common(argparse.ArgumentParser()); ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--out", default="gat.pt")
args = ap.parse_args()
sys_ = make_system(args)
data = []
for ex in load_examples(args.dataset, args.split, args.n):
    sys_.index(ex["docs"]); prep = sys_.prepare(ex["question"])
    g = prep.graph
    data.append((g, weak_labels(g.nodes[: g.n_sent], ex["answers"], ex["support"])))
ranker = GATRanker(data[0][0].feats.shape[1], sys_.cfg)
train_ranker(ranker, data, sys_.cfg, args.epochs)
torch.save(ranker.state_dict(), args.out)
