"""
Minimal reverse-mode autodiff engine (numpy-only).

Why this file exists: torch / torch_geometric could not be installed in the
sandbox (the PyTorch CPU-wheel index is blocked by the network proxy, and the
default PyPI `torch` wheel bundles multi-GB CUDA dependencies that are not
needed and are impractical to fetch here). Rather than skip the "basic
implementation" requirement for Review 2, TAGAT is implemented from first
principles: a small define-by-run autograd engine (same idea as
Karpathy's micrograd, extended to numpy tensors + the segment ops a GNN
needs), then the model and training loop are built on top of it exactly the
way a PyTorch implementation would be built on top of `torch.Tensor` /
`torch_geometric.nn.MessagePassing`. This is fully swappable later: porting
this to real PyTorch means re-implementing the same handful of layers with
`torch.nn.Linear` / `torch_geometric.nn.GATv2Conv` and keeping everything
else (dataset, training loop, evaluation, explanation plots) unchanged.
"""
import numpy as np

_EPS = 1e-9


def _unbroadcast(grad, shape):
    """Sum-reduce `grad` down to `shape` after a broadcasted op."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    __slots__ = ("data", "grad", "_backward", "_prev", "requires_grad")

    def __init__(self, data, children=(), requires_grad=True):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(children)
        self.requires_grad = requires_grad

    # ---------------------------------------------------------- helpers ---
    @property
    def shape(self):
        return self.data.shape

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    # pickling support: drop the backward closures / graph history (not
    # picklable and not needed once a model is trained -- only the learned
    # weight arrays are needed for inference/explanation later).
    def __getstate__(self):
        return {"data": self.data, "grad": self.grad, "requires_grad": self.requires_grad}

    def __setstate__(self, state):
        self.data = state["data"]
        self.grad = state["grad"]
        self.requires_grad = state["requires_grad"]
        self._backward = lambda: None
        self._prev = set()

    # --------------------------------------------------------- topo/back --
    def backward(self):
        topo, visited = [], set()

        def build(v):
            if id(v) not in visited:
                visited.add(id(v))
                for p in v._prev:
                    build(p)
                topo.append(v)
        build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()

    # ------------------------------------------------------------- ops ----
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data + other.data, (self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data * other.data, (self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad * other.data, self.data.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.data.shape)
        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        return self * (other ** -1.0)

    def __pow__(self, p):
        out = Tensor(self.data ** p, (self,))

        def _backward():
            self.grad += (p * self.data ** (p - 1)) * out.grad
        out._backward = _backward
        return out

    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data @ other.data, (self, other))

        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad
        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,))

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.data.shape)
        out._backward = _backward
        return out

    def mean(self):
        n = self.data.size
        return self.sum() * (1.0 / n)

    def exp(self):
        out = Tensor(np.exp(self.data), (self,))

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data + _EPS), (self,))

        def _backward():
            self.grad += out.grad / (self.data + _EPS)
        out._backward = _backward
        return out

    def leaky_relu(self, slope=0.2):
        mask = (self.data > 0).astype(np.float64)
        mask = mask + (1 - mask) * slope
        out = Tensor(self.data * mask, (self,))

        def _backward():
            self.grad += out.grad * mask
        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1.0 / (1.0 + np.exp(-self.data))
        out = Tensor(s, (self,))

        def _backward():
            self.grad += out.grad * s * (1 - s)
        out._backward = _backward
        return out

    def __getitem__(self, idx):
        """Row-gather, e.g. node_embeddings[edge_src_index] -> per-edge features."""
        idx_arr = np.asarray(idx)
        out = Tensor(self.data[idx_arr], (self,))

        def _backward():
            np.add.at(self.grad, idx_arr, out.grad)
        out._backward = _backward
        return out

    def concat(self, other, axis=-1):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(np.concatenate([self.data, other.data], axis=axis), (self, other))
        split = self.data.shape[axis]

        def _backward():
            g1, g2 = np.split(out.grad, [split], axis=axis)
            self.grad += g1
            other.grad += g2
        out._backward = _backward
        return out

    # ------------------------------------------------------- segment ops --
    def segment_sum(self, seg_id, num_segments):
        """Scatter-add rows of self by seg_id -> (num_segments, feat)."""
        seg_id = np.asarray(seg_id)
        out_data = np.zeros((num_segments,) + self.data.shape[1:])
        np.add.at(out_data, seg_id, self.data)
        out = Tensor(out_data, (self,))

        def _backward():
            self.grad += out.grad[seg_id]
        out._backward = _backward
        return out

    def segment_softmax(self, seg_id, num_segments):
        """Softmax of a (E,1) score tensor, normalized within each seg_id group
        (e.g. attention over all incoming edges of a destination node)."""
        seg_id = np.asarray(seg_id)
        x = self.data
        seg_max = np.full((num_segments,) + x.shape[1:], -np.inf)
        np.maximum.at(seg_max, seg_id, x)
        shifted = x - seg_max[seg_id]
        exp_x = np.exp(shifted)
        seg_sum = np.zeros((num_segments,) + x.shape[1:])
        np.add.at(seg_sum, seg_id, exp_x)
        alpha = exp_x / (seg_sum[seg_id] + _EPS)
        out = Tensor(alpha, (self,))

        def _backward():
            # d(softmax)/dx for grouped softmax: g_i - alpha_i * sum_j(alpha_j g_j) over group
            g = out.grad
            weighted = alpha * g
            seg_dot = np.zeros((num_segments,) + x.shape[1:])
            np.add.at(seg_dot, seg_id, weighted)
            self.grad += alpha * (g - seg_dot[seg_id])
        out._backward = _backward
        return out


def kaiming(fan_in, fan_out, rng):
    scale = np.sqrt(2.0 / fan_in)
    return Tensor(rng.normal(0, scale, size=(fan_in, fan_out)))


def zeros(shape):
    return Tensor(np.zeros(shape))


class Adam:
    def __init__(self, params, lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad + self.wd * p.data
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            mhat = self.m[i] / (1 - self.b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            p.data -= self.lr * mhat / (np.sqrt(vhat) + self.eps)
