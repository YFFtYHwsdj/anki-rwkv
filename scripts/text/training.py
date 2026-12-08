"""Build the AD46 training panel and align evaluation logits to AD40 events."""

import json

import numpy as np
import torch

from . import batches as b
from .ad17_qa import panel, verify
from .artifacts import KARL
from .batches import first


def setup(f):
    prep = json.loads((KARL / "prepare.json").read_text())
    seqs = [b.getseq(str(f) + part, prep, "A") for part in ("tr", "te")]
    for j, seq in enumerate(seqs):
        a, x, bias = panel("K", f, j)
        lookup = {u: np.flatnonzero(a["u"] == u) for u in dict.fromkeys(a["u"])}
        for s in seq:
            ix = lookup.get(s["user"], np.array([], dtype=int))
            np.testing.assert_array_equal(s["labels"][s["score"]], a["y"][ix])
            np.testing.assert_allclose(
                s["elapsed"][s["score"]], a["dt"][ix, 0], rtol=1e-5, atol=1e-4
            )
            assert not s["A"][:, 12:].any()
            s["bias"] = bias[ix]
        assert sum(len(s["bias"]) for s in seq) == len(a["y"])
    assert not {s["user"] for s in seqs[0]} & set(lookup)
    return prep, seqs, verify("K", f, x)


@torch.no_grad()
def evaluate(m, seq, ref, bias, seed):
    m.eval()
    data = {}
    for batch in b.batches(seq, 0, seed):
        x, c, t, v, y, mask = b.batch(batch)
        state = None
        ps = []
        for j in range(0, c.shape[1], 64):
            ix = slice(j, j + 64)
            p, state = m(x[:, ix], c[:, ix], t[:, ix], v[:, ix], state)
            ps.append(p[:, :, :2])
        p = torch.cat(ps, 1)
        for j, s in enumerate(batch):
            u = s["user"]
            pos = ref["pos"][ref["u"] == u]
            ix = np.flatnonzero(first(s["cards"]) | s["score"])
            np.testing.assert_array_equal(pos, ix)
            np.testing.assert_array_equal(s["labels"][ix], ref["y"][ref["u"] == u])
            data[u] = p[j, ix].numpy()
    z = np.concatenate([data[u] for u in dict.fromkeys(ref["u"])]).astype(float)
    logits = np.log(z / (1 - z))
    logits[ref["new"], 1] += float(bias)
    return logits
