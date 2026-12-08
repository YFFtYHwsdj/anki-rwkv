"""AD46 projected first-answer gradients. R50 is the locked research baseline."""

import argparse
import json
from pathlib import Path
from time import monotonic as clock

import numpy as np
import torch
from torch.nn import functional as F

from scripts.experiment_provenance import process_provenance

from . import batches as b
from .artifacts import FIRST, FOLDS, PILOT, SEEDS
from .association import inject
from .batches import first, parameter_sha256
from .training import evaluate, setup

root = PILOT / "ad46"
budgets = dict(R10=0.1, R25=0.25, R50=0.5, R100=1.0)
arms = tuple(budgets)


def merge(params, grads, rho):
    shared = [
        (p.grad, g)
        for p, g in zip(params, grads)
        if p.grad is not None and g is not None
    ]
    alpha, scale, ratio = 0.0, 1.0, 0.0
    if shared:
        r = torch.cat([v.flatten() for v, g in shared])
        n = torch.cat([g.flatten() for v, g in shared])
        rr = torch.dot(r, r)
        alpha = min(0.0, float(torch.dot(n, r) / rr.clamp_min(1e-30)))
        if alpha:
            n.add_(r, alpha=-alpha)
        norm = float(torch.linalg.vector_norm(n))
        ref = float(rr.sqrt())
        scale = min(1.0, rho * ref / (norm + 1e-12)) if norm else 1.0
        ratio = norm / (ref + 1e-12)
    for p, g in zip(params, grads):
        if g is None:
            continue
        if p.grad is None:
            p.grad = g
        else:
            if alpha:
                g.add_(p.grad, alpha=-alpha)
            if scale != 1.0:
                g.mul_(scale)
            p.grad.add_(g)
    return alpha, scale, ratio


def step(m, seq, opt, bias, rho):
    x, c, t, v, y, rep = b.batch(seq)
    new = (c >= 0) & (t == 0)
    assert not (new & rep).any() and torch.equal(new | rep, c >= 0)
    evidence = torch.zeros_like(y)
    evidence[rep] = torch.cat([s["bias"] for s in seq])
    nr = int(rep.sum())
    nn = int(new.sum())
    state = None
    weight = 0.5
    params = list(m.parameters()) + [bias]
    grads = [None] * len(params)
    opt.zero_grad(set_to_none=True)
    for start in range(0, c.shape[1], 64):
        ix = slice(start, start + 64)
        p, state = m(x[:, ix], c[:, ix], t[:, ix], v[:, ix], state)
        a = rep[:, ix]
        q = new[:, ix]
        loss = None
        if a.any():
            z = inject(p, evidence[:, ix])
            repeat_losses = F.binary_cross_entropy(
                z[a], y[:, ix][a][:, None].expand(-1, 3), reduction="none"
            )
            loss = repeat_losses.sum(0) @ torch.tensor([0.25, 0.5, 0.25]) / nr
        if q.any():
            w = torch.logit(p[:, :, 1][q].clamp(1e-7, 1 - 1e-7)) + bias
            aux = (
                weight
                * F.binary_cross_entropy_with_logits(w, y[:, ix][q], reduction="sum")
                / nn
            )
            delta = torch.autograd.grad(
                aux, params, allow_unused=True, retain_graph=loss is not None
            )
            for j, g in enumerate(delta):
                if g is not None:
                    if grads[j] is None:
                        grads[j] = g.clone()
                    else:
                        grads[j].add_(g)
        if loss is not None:
            loss.backward()
        state = state.detach()
    curve = {
        id(p)
        for n, p in m.named_parameters()
        if n.startswith(("gru_", "head_w.", "query_curve."))
    }
    for i, p in enumerate(params):
        if id(p) in curve and grads[i] is not None:
            assert not grads[i].any()
            grads[i] = None
    alpha, scale, ratio = merge(params, grads, rho)
    norm = torch.nn.utils.clip_grad_norm_(
        list(m.parameters()) + [bias], 1.0, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    return nr, nn, alpha, float(norm), scale, ratio


def run(f, arm, seed, destination=None):
    root = destination if destination is not None else PILOT / "ad46"
    assert arm in budgets and f in (2, 3, 4) and seed in (2041, 2042, 2043)
    start = clock()
    torch.set_num_threads(1)
    root.mkdir(exist_ok=True, parents=True)
    key = f"{arm}_{f}_{seed}"
    meta = dict(
        source=process_provenance(),
        arm=arm,
        seed=seed,
        fold=f,
        updates=0,
        epochs=[],
        bias=[],
        alpha=[],
        norm=[],
        scale=[],
        ratio=[],
        rho=budgets[arm],
    )
    prep, (tr, te), meta["qa"] = setup(f)
    for s in tr:
        np.testing.assert_array_equal(first(s["cards"]), ~s["score"])
    m = b.init_model(seed)
    ref = json.loads((PILOT / "ad45" / f"PC_{f}_{seed}.json").read_text())
    meta["init"] = parameter_sha256(m)
    assert meta["init"] == ref["init"]
    bias = torch.nn.Parameter(torch.zeros(()))
    groups = [
        dict(
            params=[
                p
                for n, p in m.named_parameters()
                if n.startswith(("hash_projection", "query_curve")) == new
            ],
            lr=0.002 if new else 0.00003,
        )
        for new in (True, False)
    ]
    groups.append(dict(params=[bias], lr=0.03))
    opt = torch.optim.Adam(groups)
    meta.update(
        events=prep[f"{f}tr"]["events"],
        targets=prep[f"{f}tr"]["targets"],
        params=sum(p.numel() for p in m.parameters()) + 1,
    )
    for k in ["events", "targets", "params"]:
        assert meta[k] == ref[k]
    m.train()
    for epoch in range(3):
        tic = clock()
        nr = nn = 0
        for seq in b.batches(tr, epoch, seed):
            r, n, alpha, norm, scale, ratio = step(m, seq, opt, bias, budgets[arm])
            meta["scale"].append(scale)
            meta["ratio"].append(ratio)
            nr += r
            nn += n
            meta["updates"] += 1
            meta["alpha"].append(alpha)
            meta["norm"].append(norm)
        assert nr == meta["targets"] and nr + nn == meta["events"]
        meta["epochs"].append(clock() - tic)
        meta["bias"].append(bias.item())
        print(key, epoch, round(meta["epochs"][-1], 1), bias.item(), flush=True)
    assert meta["updates"] == ref["updates"]
    torch.save(dict(model=m.state_dict(), bias=bias.detach()), root / f"{key}.pt")
    logits = evaluate(m, te, np.load(FIRST / f"K{f}.npz"), bias, seed)
    assert np.isfinite(logits).all()
    np.save(root / f"{key}.npy", logits)
    meta["seconds"] = clock() - start
    (root / f"{key}.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, choices=FOLDS)
    parser.add_argument("arm", choices=arms)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.fold, args.arm, args.seed, args.output)
