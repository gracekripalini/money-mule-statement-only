"""
TAGCN (Topology Adaptive Graph Convolutional Network) -- PyTorch version of tagcn_numpy_model.py (same maths).

One TAGCN layer is a K-order polynomial graph filter (Du et al.):      H' = LeakyReLU( sum_{k=0..K} A^k H W_k )
  k = 0   the account's OWN features         (H W_0)
  k = 1.. what its neighbours k hops away look like  (mean over neighbours, then W_k)
Money has a direction, so the filter is applied twice, along incoming money (who paid me) and outgoing money (whom I paid).
K = 3 gives each account a 3-hop view of the money flow.   Edge classifier on top:
      p(u -> v) = sigmoid( MLP( [h_u || h_v || x_u || x_v || edge features] ) )   (x = own raw features, a skip connection)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def mean_agg(z, src, dst, n):
    out = torch.zeros(n, z.shape[1], dtype=z.dtype, device=z.device)
    out.index_add_(0, dst, z[src])
    deg = torch.zeros(n, 1, dtype=z.dtype, device=z.device)
    deg.index_add_(0, dst, torch.ones(len(src), 1, dtype=z.dtype, device=z.device))
    return out / deg.clamp(min=1.0)


class TAGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, K):
        super().__init__()
        self.K = K
        self.W_self = nn.Linear(in_dim, out_dim, bias=True)
        self.W_in = nn.ModuleList([nn.Linear(in_dim, out_dim, bias=False) for _ in range(K)])
        self.W_out = nn.ModuleList([nn.Linear(in_dim, out_dim, bias=False) for _ in range(K)])
        for m in [self.W_self, *self.W_in, *self.W_out]:
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.W_self.bias)

    def forward(self, h, src, dst, n):
        out = self.W_self(h)
        z = h
        for k in range(self.K):
            z = mean_agg(z, src, dst, n); out = out + self.W_in[k](z)
        z = h
        for k in range(self.K):
            z = mean_agg(z, dst, src, n); out = out + self.W_out[k](z)
        return F.leaky_relu(out, 0.2)


class TAGCN(nn.Module):
    def __init__(self, node_in_dim, edge_in_dim, hidden_dim=32, k_hops=3):
        super().__init__()
        self.layer = TAGCNLayer(node_in_dim, hidden_dim, k_hops)
        self.clf1 = nn.Linear(hidden_dim * 2 + node_in_dim * 2 + edge_in_dim, hidden_dim)
        self.clf2 = nn.Linear(hidden_dim, 1)
        for m in (self.clf1, self.clf2):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu"); nn.init.zeros_(m.bias)
        self.k_hops = k_hops

    def encode(self, feats, src, dst, n):
        return self.layer(feats, src, dst, n)

    def classify_edges(self, emb, raw, edge_feats, qs, qd):
        # skip connection: the classifier sees BOTH the graph-mixed embeddings and the endpoints' own raw statement features
        x = torch.cat([emb[qs], emb[qd], raw[qs], raw[qd], edge_feats], dim=-1)
        return self.clf2(F.leaky_relu(self.clf1(x), 0.2))          # logits
