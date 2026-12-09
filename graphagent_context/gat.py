"""Graph Attention ranking (Eqs. 4-6). Pure PyTorch, dense adjacency (graphs are small)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn


class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads, dropout):
        super().__init__()
        self.H, self.Fd, self.p = heads, out_dim, dropout
        self.W = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, out_dim))
        self.a_dst = nn.Parameter(torch.empty(heads, out_dim))
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)

    def forward(self, h, adj):
        N = h.size(0)
        Wh = self.W(h).view(N, self.H, self.Fd)
        e_dst = (Wh * self.a_dst).sum(-1)                      # N,H  (receiver i)
        e_src = (Wh * self.a_src).sum(-1)                      # N,H  (sender j)
        e = Fn.leaky_relu(e_dst.unsqueeze(1) + e_src.unsqueeze(0), 0.2)   # e_ij, N,N,H
        e = e.masked_fill(~adj.unsqueeze(-1), float("-inf"))
        alpha = torch.softmax(e, dim=1)                        # Eq. (15)
        alpha = Fn.dropout(alpha, self.p, self.training)
        out = torch.einsum("ijh,jhf->ihf", alpha, Wh)          # Eq. (14)
        return Fn.elu(out.reshape(N, self.H * self.Fd))


class GATRanker(nn.Module):
    """2 layers, hidden 256, 8 heads, dropout 0.2 (paper). Score(v_i)=sigmoid(w^T h'_i) (Eq. 16)."""

    def __init__(self, in_dim, cfg):
        super().__init__()
        per_head = cfg.gat_hidden // cfg.gat_heads
        dims = [in_dim] + [cfg.gat_hidden] * cfg.gat_layers
        self.layers = nn.ModuleList(GATLayer(dims[i], per_head, cfg.gat_heads, cfg.gat_dropout)
                                    for i in range(cfg.gat_layers))
        self.drop = nn.Dropout(cfg.gat_dropout)
        self.readout = nn.Linear(cfg.gat_hidden, 1)

    def forward(self, x, adj):
        h = x
        for layer in self.layers:
            h = layer(self.drop(h), adj)
        return torch.sigmoid(self.readout(h)).squeeze(-1)

    @torch.no_grad()
    def score(self, graph, device="cpu"):
        self.eval()
        x = torch.from_numpy(graph.feats).to(device)
        adj = torch.from_numpy(graph.adj).to(device)
        return self(x, adj).cpu().numpy()


def train_ranker(ranker, graphs_labels, cfg, epochs=10, device="cpu"):
    """graphs_labels: list of (ContextGraph, labels over sentence nodes, 0/1).
    Supervises node salience scores (Eq. 6) via class-weighted binary cross-entropy
    on sentence-level relevance labels (see metrics.weak_labels)."""
    ranker.to(device)
    opt = torch.optim.Adam(ranker.parameters(), lr=cfg.gat_lr)
    for ep in range(epochs):
        ranker.train(); total = 0.0
        for g, y in graphs_labels:
            if g.n_sent == 0 or len(y) == 0:
                continue
            x = torch.from_numpy(g.feats).to(device); adj = torch.from_numpy(g.adj).to(device)
            s = ranker(x, adj)[: g.n_sent]
            yt = torch.tensor(y, dtype=torch.float32, device=device)
            w = torch.where(yt > 0, torch.tensor(3.0, device=device), torch.tensor(1.0, device=device))
            loss = Fn.binary_cross_entropy(s, yt, weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); total += float(loss)
        print(f"[GAT] epoch {ep + 1}/{epochs} loss={total / max(1, len(graphs_labels)):.4f}")
    return ranker
