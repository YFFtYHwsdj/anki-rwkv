"""AD17 QA kernels, frozen release recall and AD31 six-channel gate."""

import numpy as np
import torch
from scipy.special import expit
from torch.nn import functional as F


@torch.no_grad()
def curves(model, h):
    a = torch.from_numpy(h)
    hw = model._linear(a, getattr(model.head_w, "0")).relu()
    hw = model._linear(
        model._norm(hw, getattr(model.head_w, "2")), getattr(model.head_w, "4")
    )

    def linear(k):
        return F.linear(
            hw,
            getattr(model, "gru_" + k + "_weight"),
            getattr(model, "gru_" + k + "_bias"),
        )

    cap = model.c["power_clamp"]
    return (
        linear("w").softmax(-1).numpy(),
        linear("s").clamp(-cap, cap).exp().numpy() + model.c["power_s_eps"],
        linear("d").clamp(-cap, cap).exp().numpy(),
    )


def recall(params, j, dt):
    w, s, d = params
    return (w[j] * np.exp(-d[j] * np.log1p(dt[:, None] / s[j]))).sum(1)


def split(k, y, r, mask):
    n = mask.sum(1, keepdims=True).clip(1)
    mu = (mask * y).sum(1, keepdims=True) / n
    w = mask / n
    kernels = [64 * w * (k - (w * k).sum(1, keepdims=True))]
    for beta in (4, 16):
        z = mask * np.exp(beta * (k - 1))
        kernels.append(4 * z / z.sum(1, keepdims=True).clip(1e-30))
    a = np.stack(kernels, 1)
    pos = (a * (r * y) * (1 - mu[:, None])).sum(2)
    neg = (a * (r * (1 - y)) * mu[:, None]).sum(2)
    qa = pos - neg
    # Remove the uniform-weight contribution from the added focus coordinates only.
    extra = pos + neg
    extra[:, 1:] -= 4 * (w * r * abs(y - mu)).sum(1, keepdims=True)
    qa[:, 0] = np.arcsinh(qa[:, 0])
    extra[:, 0] = np.arcsinh(extra[:, 0])
    return np.stack([qa, extra])


def shuffle(k, mask, rng):
    groups = mask.astype(int).T.dot(1 << np.arange(6))
    out = k.copy()
    for g in np.unique(groups):
        j = np.flatnonzero(groups == g)
        out[j] = rng.permutation(k[j])
    return out


def permutations(k, group, rng, count=20):
    a = np.broadcast_to(k, (count, len(k))).copy()
    for j in np.unique(group):
        ix = np.flatnonzero(group == j)
        if len(ix) > 1:
            a[:, ix] = rng.permuted(a[:, ix], axis=1)
    return a


def card_permutations(k, cards, rng):
    _, idx, inv, count = np.unique(
        cards, return_index=True, return_inverse=True, return_counts=True
    )
    # Reassign entire histories only between cards with the same event count.
    return permutations(k[idx], count, rng)[:, inv]


def evidence(s, h, m, p, Q):
    t, c, f, y = [s[k] for k in ("time", "cards", "families", "labels")]
    pars = curves(m, h)
    q = np.flatnonzero(s["score"])
    vec = torch.from_numpy(Q[s["texts"]])
    # Keep the AD17 repeat GEMM shape. Changing its row count shifts FP32 rounding.
    keys = np.empty((len(q), len(t)), dtype="f")
    for group in (s["elapsed"][q] > 0, s["elapsed"][q] == 0):
        if group.any():
            keys[group] = (vec[q[group]] @ vec.T).numpy()
    out = []
    for row, i in enumerate(q):
        v = np.flatnonzero((t < t[i]) & (f != f[i]))
        if not len(v):
            out.append(0.0)
            continue
        _, ix, inv = np.unique(c[v[::-1]], return_index=True, return_inverse=True)
        j = v[::-1][ix]
        r = recall(pars, j, t[i] - t[j])[inv[::-1]]
        rep = s["elapsed"][v] > 0
        e = split(
            keys[row, v].astype(float),
            y[v].astype(float),
            r,
            np.stack([~rep, rep]).astype(float),
        )[0]
        z = float(p[i, 1])
        out.append(
            float(np.float32(4 * z * (1 - z))) * e.astype("f").astype(float).mean()
        )
    return np.array(out)


def scaled(z):
    p = expit(z)
    return 4 * p * (1 - p)


def inject(p, e):
    # Preserve the third query-Curve head and unscored/padded entries.
    z = p[:, :, :2]
    out = (torch.logit(z.clamp(1e-7, 1 - 1e-7)) + e[:, :, None]).sigmoid()
    return torch.cat([torch.where(e[:, :, None] != 0, out, z), p[:, :, 2:]], 2)
