"""Causal KARL replay and deterministic four-user training batches."""

import hashlib

import numpy as np
import torch

from .artifacts import KARL
from .text_long_model import LongTextRWKV


def init_model(seed):
    torch.manual_seed(seed)
    return LongTextRWKV(42)


def batch(seq):
    """Pad cards with -1, leaving the recurrent state untouched for padding."""
    shape = (len(seq), max(len(row["cards"]) for row in seq))
    features = np.zeros((*shape, 92), dtype=np.float32)
    cards = np.full(shape, -1, dtype=np.int64)
    elapsed = np.zeros(shape, dtype=np.float32)
    labels = np.zeros(shape, dtype=np.float32)
    score = np.zeros(shape, dtype=bool)
    behavior = np.zeros((*shape, 42), dtype=np.float32)
    for i, row in enumerate(seq):
        at = (i, slice(0, len(row["cards"])))
        for target, key in (
            (features, "features"),
            (cards, "cards"),
            (elapsed, "elapsed"),
            (behavior, "A"),
            (labels, "labels"),
            (score, "score"),
        ):
            target[at] = row[key]
    return tuple(
        torch.from_numpy(a) for a in (features, cards, elapsed, behavior, labels, score)
    )


def parameter_sha256(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def getseq(part, meta, arm):
    with np.load(KARL / (part + ".npz")) as d:
        return [
            dict(
                user=u,
                **{
                    k: d[str(i) + "." + k]
                    for k in ("features", "cards", "elapsed", "score", "labels", arm)
                },
            )
            for i, u in enumerate(meta[part]["users"])
        ]


def batches(seq, epoch, seed):
    rng = np.random.default_rng(seed + epoch)
    order = sorted(rng.permutation(len(seq)), key=lambda i: len(seq[i]["cards"]))
    groups = [order[i : i + 4] for i in range(0, len(order), 4)]
    for i in rng.permutation(len(groups)):
        yield [seq[j] for j in groups[i]]


def behavior(s, *, valid=None):
    t = s["time"]
    rep = s["elapsed"] > 0
    last = {}
    prior = []
    for i, c in enumerate(s["cards"]):
        prior.append(last.get(c, i))
        last[c] = i
    before = t < t[prior, None]
    after = t > t[prior, None]
    if valid is None:
        f = s["families"]
        valid = (t < t[:, None]) & (f != f[:, None])
    x = np.zeros((len(t), 42), "f")
    for j, view in enumerate([valid, valid & before, valid & after]):
        for g, group in enumerate([~rep, rep]):
            m = view & group
            n = m.sum(1)
            k = 4 * j + 2 * g
            x[:, k] = np.log1p(n) / 4
            x[:, k + 1] = (m * s["labels"]).sum(1) / n.clip(1)
    return x


@torch.no_grad()
def predict(model, inputs, hidden=False):
    x, c, t, v = inputs[:4]
    state = None
    probs = []
    hs = []
    for i in range(0, c.shape[1], 64):
        j = slice(i, i + 64)
        p, state = model(x[:, j], c[:, j], t[:, j], v[:, j], state)
        probs.append(p[:, :, :2])
        if hidden:
            hs.append(model.hidden)
    return torch.cat(probs, 1).numpy(), torch.cat(hs, 1).numpy() if hidden else None


def first(ids):
    q = np.zeros(len(ids), bool)
    q[np.unique(ids, return_index=True)[1]] = True
    return q
