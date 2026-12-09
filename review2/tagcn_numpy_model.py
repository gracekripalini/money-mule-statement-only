"""
TAGCN (Topology Adaptive Graph Convolutional Network) -- numpy / hand-written autograd version.

One TAGCN layer is a K-order polynomial graph filter (Du et al.):      H' = LeakyReLU( sum_{k=0..K} A^k H W_k )
  k = 0   the account's OWN features         (H W_0)
  k = 1.. what its neighbours k hops away look like  (mean over neighbours, then W_k)
Money has a direction, so the filter is applied twice, along incoming money (who paid me) and outgoing money (whom I paid).
K = 3 gives each account a 3-hop view of the money flow.   Edge classifier on top:
      p(u -> v) = sigmoid( MLP( [h_u || h_v || x_u || x_v || edge features] ) )   (x = own raw features, a skip connection)
"""
import numpy as np
from autograd import Tensor, kaiming, zeros


def mean_agg(z, src, dst, n):
    """A_hat z : every node takes the MEAN of its in-neighbours' vectors (uniform weights, no attention)."""
    m = z[src].segment_sum(dst, n)
    deg = np.maximum(np.bincount(dst, minlength=n).astype(float), 1.0)[:, None]
    return m / Tensor(deg, requires_grad=False)


class TAGCNLayer:
    def __init__(self, in_dim, out_dim, K, rng):
        self.K = K
        self.W_self = kaiming(in_dim, out_dim, rng)
        self.W_in = [kaiming(in_dim, out_dim, rng) for _ in range(K)]
        self.W_out = [kaiming(in_dim, out_dim, rng) for _ in range(K)]
        self.b = zeros((out_dim,))

    def params(self):
        return [self.W_self, self.b] + self.W_in + self.W_out

    def forward(self, h, src, dst, n):
        out = h @ self.W_self + self.b
        z = h
        for k in range(self.K):                       # incoming money: A^1 h, A^2 h, A^3 h
            z = mean_agg(z, src, dst, n)
            out = out + z @ self.W_in[k]
        z = h
        for k in range(self.K):                       # outgoing money (edges reversed)
            z = mean_agg(z, dst, src, n)
            out = out + z @ self.W_out[k]
        return out.leaky_relu(0.2)


class Linear:
    def __init__(self, i, o, rng):
        self.W, self.b = kaiming(i, o, rng), zeros((o,))

    def params(self):
        return [self.W, self.b]

    def forward(self, x):
        return x @ self.W + self.b


class TAGCN:
    def __init__(self, node_in_dim, edge_in_dim, hidden_dim=32, k_hops=3, seed=0):
        rng = np.random.default_rng(seed)
        self.layer = TAGCNLayer(node_in_dim, hidden_dim, k_hops, rng)
        self.clf1 = Linear(hidden_dim * 2 + node_in_dim * 2 + edge_in_dim, hidden_dim, rng)
        self.clf2 = Linear(hidden_dim, 1, rng)
        self.k_hops = k_hops

    def params(self):
        return self.layer.params() + self.clf1.params() + self.clf2.params()

    def encode(self, feats, src, dst, n):
        return self.layer.forward(feats, src, dst, n)

    def classify_edges(self, emb, raw, edge_feats, qs, qd):
        # skip connection: the classifier sees BOTH the graph-mixed embeddings and the endpoints' own raw statement features
        x = emb[qs].concat(emb[qd], axis=-1).concat(raw[qs], axis=-1).concat(raw[qd], axis=-1).concat(edge_feats, axis=-1)
        return self.clf2.forward(self.clf1.forward(x).leaky_relu(0.2)).sigmoid()


def weighted_bce(pred, target, pos_weight):
    t = target if isinstance(target, Tensor) else Tensor(target, requires_grad=False)
    w = t * (pos_weight - 1.0) + 1.0
    loss = -(t * pred.log() + (Tensor(1.0, requires_grad=False) - t) * (Tensor(1.0, requires_grad=False) - pred).log())
    return (loss * w).mean()
