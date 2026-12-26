"""A very small neural QA model in NumPy, plus the unlearning methods."""
import numpy as np

from data import FIELDS, TRAIN_Q, VALUES, pairs

ANSWERS = ["unknown"] + [v for f in FIELDS for v in VALUES[f]]


class TinyQA:
    """question words -> mean embedding -> hidden layer -> answer."""

    def __init__(self, people, seed=0, dim=48, hidden=128):
        words = {w for f in FIELDS for t in TRAIN_Q[f] for w in t.replace("{n}", "").split()}
        words |= {n.lower() for n in people}
        self.vocab = {w: i for i, w in enumerate(sorted(words))}
        self.names = {n.lower() for n in people}
        rng = np.random.default_rng(seed)
        self.p = {
            "E": rng.normal(0, 0.3, (len(self.vocab), dim)),
            "W1": rng.normal(0, 0.1, (dim * 2, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, 0.1, (hidden, len(ANSWERS))),
            "b2": np.zeros(len(ANSWERS)),
        }
        self._reset_adam()

    def _reset_adam(self):
        self.m = {k: 0 * v for k, v in self.p.items()}
        self.v = {k: 0 * v for k, v in self.p.items()}
        self.t = 0

    def encode(self, questions):
        # two bags: one for the person's name, one for the other words
        name = np.zeros((len(questions), len(self.vocab)))
        rest = np.zeros_like(name)
        for i, q in enumerate(questions):
            for w in q.lower().split():
                if w in self.vocab:
                    (name if w in self.names else rest)[i, self.vocab[w]] += 1
        for bag in (name, rest):
            bag /= np.maximum(bag.sum(1, keepdims=True), 1)
        return name, rest

    def forward(self, X):
        name, rest = X
        h0 = np.hstack([name @ self.p["E"], rest @ self.p["E"]])
        h1 = np.tanh(h0 @ self.p["W1"] + self.p["b1"])
        z = h1 @ self.p["W2"] + self.p["b2"]
        z -= z.max(1, keepdims=True)
        prob = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        return h0, h1, prob

    def grads(self, X, dlogits, h0, h1):
        g = {"W2": h1.T @ dlogits, "b2": dlogits.sum(0)}
        d1 = (dlogits @ self.p["W2"].T) * (1 - h1 ** 2)
        g["W1"], g["b1"] = h0.T @ d1, d1.sum(0)
        d0 = d1 @ self.p["W1"].T
        dim = self.p["E"].shape[1]
        g["E"] = X[0].T @ d0[:, :dim] + X[1].T @ d0[:, dim:]
        return g

    def step(self, g, lr):
        self.t += 1
        for k in self.p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

    def ce_grad(self, X, y):
        h0, h1, prob = self.forward(X)
        d = prob.copy()
        d[np.arange(len(y)), y] -= 1
        return self.grads(X, d / len(y), h0, h1)

    def fit(self, data, epochs=300, lr=0.01):
        X, y = self.encode([d[0] for d in data]), labels(data)
        for _ in range(epochs):
            self.step(self.ce_grad(X, y), lr)
        return self

    def accuracy(self, data):
        prob = self.forward(self.encode([d[0] for d in data]))[2]
        return 100 * float(np.mean(prob.argmax(1) == labels(data)))

    def clone(self):
        other = object.__new__(TinyQA)
        other.vocab, other.names = self.vocab, self.names
        other.p = {k: v.copy() for k, v in self.p.items()}
        other._reset_adam()
        return other


def labels(data):
    return np.array([ANSWERS.index(d[3]) for d in data])


def unlearn(model, method, forget, retain, people, seed=0, steps=200, lr=0.002):
    """Return a new model with `forget` removed. 'retrain' is the gold standard."""
    if method == "retrain":
        return TinyQA(people, seed).fit(retain)
    m = model.clone()
    if method == "none":
        return m
    Xf, yf = m.encode([d[0] for d in forget]), labels(forget)
    Xr, yr = m.encode([d[0] for d in retain]), labels(retain)
    rows = np.arange(len(yf))
    ref = model.forward(Xf)[2][rows, yf]  # original confidence, used by NPO
    for _ in range(steps):
        if method == "relabel":  # teach the model to say "unknown"
            g_f = m.ce_grad(Xf, np.zeros_like(yf))
        else:
            h0, h1, prob = m.forward(Xf)
            d = prob.copy()
            d[rows, yf] -= 1
            weight = np.ones(len(yf))
            if method == "npo":  # ascent that fades once a fact is forgotten
                ratio = prob[rows, yf] / (ref + 1e-12)
                weight = 2 * ratio / (1 + ratio)
            g_f = m.grads(Xf, -d * weight[:, None] / len(yf), h0, h1)
        if method != "grad_ascent":  # every other method also protects retain data
            g_r = m.ce_grad(Xr, yr)
            g_f = {k: g_f[k] + g_r[k] for k in g_f}
        m.step(g_f, lr)
    return m


def forget_pairs(people, names):
    """Unlearning is only shown the English direct questions."""
    english = {f: TRAIN_Q[f][:2] for f in FIELDS}
    return pairs(people, names, english)
