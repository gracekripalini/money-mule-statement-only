"""
Two interchangeable engines running the SAME TAGCN (3 stacked hop layers + edge classifier):
  TorchEngine  - real PyTorch (use this on your Mac; uses Apple GPU 'mps' if available)
  NumpyEngine  - our own small autograd in plain numpy (fallback when PyTorch is not installed)
Both expose: train_step(batch) -> loss ;  predict(batch) -> probabilities ;  weights() -> dict (in, out) layout
"""
import numpy as np


class NumpyEngine:
    name = "numpy"

    def __init__(self, node_in, edge_in, hidden=64, k_hops=3, lr=0.01, wd=1e-5, seed=0):
        from autograd import Adam
        from tagcn_numpy_model import TAGCN
        self.model = TAGCN(node_in, edge_in, hidden_dim=hidden, k_hops=k_hops, seed=seed)
        self.opt = Adam(self.model.params(), lr=lr, weight_decay=wd)
        self.k = k_hops

    def _forward(self, b):
        from autograd import Tensor
        raw = Tensor(b["feats"], requires_grad=False)
        h = self.model.encode(raw, b["mp_src"], b["mp_dst"], b["n_local"])
        return self.model.classify_edges(h, raw, Tensor(b["edge_feats"], requires_grad=False), b["seed_src"], b["seed_dst"])

    def train_step(self, b):
        from autograd import Tensor
        from tagcn_numpy_model import weighted_bce
        self.opt.zero_grad()
        p = self._forward(b)
        loss = weighted_bce(p, b["labels"][:, None].astype(float), pos_weight=1.0)
        loss.backward(); self.opt.step()
        return float(loss.data)

    def predict(self, b):
        return np.asarray(self._forward(b).data).ravel()

    def set_lr(self, lr):
        self.opt.lr = lr

    def snapshot(self):
        return [p.data.copy() for p in self.model.params()]

    def restore(self, snap):
        for p, d in zip(self.model.params(), snap):
            p.data[...] = d

    def weights(self):
        m = self.model; L = m.layer
        W = {"self_W": np.array(L.W_self.data, float), "self_b": np.array(L.b.data, float)}
        for k in range(L.K):
            W[f"in{k}_W"] = np.array(L.W_in[k].data, float); W[f"out{k}_W"] = np.array(L.W_out[k].data, float)
        W.update(clf1_W=np.array(m.clf1.W.data, float), clf1_b=np.array(m.clf1.b.data, float),
                 clf2_W=np.array(m.clf2.W.data, float), clf2_b=np.array(m.clf2.b.data, float))
        return W


class TorchEngine:
    def __init__(self, node_in, edge_in, hidden=64, k_hops=3, lr=0.01, wd=1e-5, seed=0):
        import torch
        import torch.nn.functional as Fn
        from tagcn_torch_model import TAGCN
        torch.manual_seed(seed)
        self.torch, self.Fn = torch, Fn
        self.dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        self.name = f"pytorch ({self.dev.type})"
        self.model = TAGCN(node_in, edge_in, hidden_dim=hidden, k_hops=k_hops).to(self.dev)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)

    def _t(self, a, long=False):
        t = self.torch.from_numpy(np.ascontiguousarray(a))
        return (t.long() if long else t).to(self.dev)

    def _logits(self, b):
        raw = self._t(b["feats"])
        h = self.model.encode(raw, self._t(b["mp_src"], True), self._t(b["mp_dst"], True), b["n_local"])
        return self.model.classify_edges(h, raw, self._t(b["edge_feats"]), self._t(b["seed_src"], True), self._t(b["seed_dst"], True))

    def train_step(self, b):
        self.model.train(); self.opt.zero_grad()
        loss = self.Fn.binary_cross_entropy_with_logits(self._logits(b), self._t(b["labels"].astype(np.float32)[:, None]))
        loss.backward(); self.opt.step()
        return float(loss.item())

    def predict(self, b):
        self.model.eval()
        with self.torch.no_grad():
            return self.torch.sigmoid(self._logits(b)).cpu().numpy().ravel()

    def set_lr(self, lr):
        for g in self.opt.param_groups:
            g["lr"] = lr

    def snapshot(self):
        import copy
        return copy.deepcopy(self.model.state_dict())

    def restore(self, snap):
        self.model.load_state_dict(snap)

    def weights(self):
        sd = {k: v.detach().cpu().numpy().astype(float) for k, v in self.model.state_dict().items()}
        K = len([x for x in sd if x.startswith("layer.W_in.")])
        W = {"self_W": sd["layer.W_self.weight"].T, "self_b": sd["layer.W_self.bias"]}
        for k in range(K):
            W[f"in{k}_W"] = sd[f"layer.W_in.{k}.weight"].T; W[f"out{k}_W"] = sd[f"layer.W_out.{k}.weight"].T
        W.update(clf1_W=sd["clf1.weight"].T, clf1_b=sd["clf1.bias"], clf2_W=sd["clf2.weight"].T, clf2_b=sd["clf2.bias"])
        return W


def make_engine(kind, *a, **kw):
    if kind in ("torch", "auto"):
        try:
            import torch  # noqa
            return TorchEngine(*a, **kw)
        except ImportError:
            if kind == "torch":
                raise
    return NumpyEngine(*a, **kw)
