"""Reproduce the complete AD46 score panel with optional replacement R50 runs."""

import argparse
import json
from pathlib import Path
from time import monotonic as clock

import numpy as np
from scipy.special import expit, logit

from scripts.experiment_provenance import process_provenance

from .ad46 import arms, budgets, root
from .artifacts import FIRST, PILOT
from .artifacts import SEEDS as seeds
from .association import scaled
from .metrics import measures, stats

prev45 = PILOT / "ad45"
old = PILOT / "ad44"
prior = PILOT / "ad41"
shuffle_cache = PILOT / "ad42"


def path(f, arm, seed):
    return (
        PILOT / "ad32" / f"{arm}{f}"
        if seed == 2041
        else PILOT / "ad33" / f"{arm}{f}_{seed}"
    )


def inputs(f):
    a = dict(np.load(FIRST / f"K{f}.npz"))
    q = a["new"]
    b = dict(np.load(prior / f"pred{f}.npz"))
    for k in ["u", "y"]:
        np.testing.assert_array_equal(a[k][q], b[k])
    m = np.load(old / f"band{f}.npz")
    g = m["gate"][q].astype(float)
    assert (g > 0).all()
    d = np.load(shuffle_cache / f"card{f}.npy")
    np.testing.assert_allclose(d[0], a["d"][q], atol=1e-6, rtol=0)
    np.testing.assert_allclose(m["d"][0], a["d"], atol=1e-6, rtol=0)
    return a, b, d[0] / g


def joint_repeat(a, f):
    idx = ~a["new"]
    rr = []
    for seed in seeds:
        ref = np.load(path(f, "J", seed).with_suffix(".npz"))
        lookup = {uid: np.flatnonzero(ref["u"] == uid) for uid in np.unique(ref["u"])}
        j = np.concatenate([lookup[u] for u in dict.fromkeys(a["u"][idx])])
        for k in ["u", "y"]:
            np.testing.assert_array_equal(ref[k][j], a[k][idx])
        np.testing.assert_allclose(
            ref["on"][j, 1],
            expit(logit(a["J" + str(seed)][idx].astype(float)) + a["d"][idx]),
            rtol=0,
            atol=1e-6,
        )
        rr.append(ref["on"][j, :2])
    return np.stack(rr).astype(float)


def read(k, f, seed, rerun=None):
    prefix = (
        old / f"B{f}_{seed}"
        if k == "B"
        else (prev45 if k == "PC" else root) / f"{k}_{f}_{seed}"
    )
    if k == "R50" and rerun is not None:
        prefix = rerun / f"{k}_{f}_{seed}"
    meta = json.loads(prefix.with_suffix(".json").read_text())
    assert (meta["arm"], meta["seed"], meta["fold"]) == (k, seed, f)
    assert meta["params"] == 334264 and meta["qa"] < 1e-6 and len(meta["epochs"]) == 3
    return np.load(prefix.with_suffix(".npy")), meta


def run(destination=None, rerun=None):
    tic = clock()
    out = dict(source=process_provenance(), gate={}, diagnostics={})
    first = []
    curves = []
    instant = []
    for f in (2, 3, 4):
        a, b, e = inputs(f)
        q = a["new"]
        ref = joint_repeat(a, f)
        u, y = b["u"], b["y"]
        new = dict(u=u, y=y, MLP=b["MLPE"], Linear=b["LinearE"], Bias=b["BiasE"])
        r = [dict(u=a["u"][~q], y=a["y"][~q], J=ref[:, :, i]) for i in (0, 1)]
        for k in ("B", "PC", *arms):
            z = []
            for seed in seeds:
                logits, meta = read(k, f, seed, rerun)
                _, ctrl = read("B", f, seed)
                for field in ["events", "targets", "updates", "init", "params"]:
                    assert meta[field] == ctrl[field]
                assert logits.shape == (len(q), 2) and np.isfinite(logits).all()
                if k in arms:
                    scale = np.array(meta["scale"])
                    assert (
                        meta["rho"] == budgets[k]
                        and len(scale) == len(meta["ratio"]) == meta["updates"]
                    )
                    assert ((scale >= 0) & (scale <= 1)).all()
                    assert (scale * meta["ratio"] <= budgets[k] + 1e-6).all()
                z.append(logits)
                out["diagnostics"].setdefault(k, []).append(
                    dict(
                        fold=f,
                        seed=seed,
                        bias=meta["bias"][-1],
                        updates=meta["updates"],
                        conflicts=sum(t < 0 for t in meta.get("alpha", [])),
                        limited=sum(t < 1 for t in meta.get("scale", [])),
                        clipped=sum(t > 1 for t in meta.get("norm", [])),
                    )
                )
            z = np.stack(z)
            v = z[:, q, 1]
            new[k + "Raw"] = expit(v)
            new[k] = expit(v + scaled(v) * e)
            for i in (0, 1):
                r[i][k] = expit(z[:, ~q, i] + a["d"][~q])
        first.append(new)
        curves.append(r[0])
        instant.append(r[1])
    before = json.loads((old / "native.json").read_text())
    for h, rows in [("first", first), ("instant", instant), ("curve", curves)]:
        pairs = [
            k + ":" + control
            for k in arms
            for control in (
                ["PC", "B", "MLP", k + "Raw"] if h == "first" else ["PC", "J", "B"]
            )
        ]
        pairs.extend([f"{a}:{b}" for i, a in enumerate(arms) for b in arms[:i]])
        s = stats(rows, pairs, 1 if h == "first" else 2)
        for k, ref in (
            [("B", "BE"), ("MLP", "MLPE")]
            if h == "first"
            else [("B", "B"), ("J", "Joint")]
        ):
            for metric in ["loss", "auc"]:
                assert (
                    abs(s["scores"][k][metric] - before[h]["scores"][ref][metric])
                    < 1e-12
                )
        prev = json.loads((prev45 / "results.json").read_text())[h]["scores"]
        for k in prev.keys() & s["scores"].keys():
            for metric in ["loss", "auc"]:
                assert abs(prev[k][metric] - s["scores"][k][metric]) < 1e-12
        y = np.concatenate([r["y"] for r in rows])
        s["seeds"] = {}
        s["cells"] = {}
        for k in s["scores"]:
            p = np.concatenate([r[k] for r in rows], 1)
            s["seeds"][k] = [measures(y, v[None])[0] for v in p]
            s["cells"][k] = [
                (-np.log(np.where(r["y"], r[k], 1 - r[k]))).mean(1).tolist()
                for r in rows
            ]
        out[h] = s
    for k in ("B", "PC", *arms):
        n = out["first"]["scores"][k]["loss"]
        r = out["instant"]["scores"][k]["loss"]
        out["gate"][k] = dict(
            first=bool(n <= 0.6091),
            repeat=bool(r <= 0.3665),
            both=bool(n <= 0.6091 and r <= 0.3665),
        )
        print(k, n, r, out["curve"]["scores"][k]["loss"], out["gate"][k])
    out["seconds"] = clock() - tic
    ((destination or root) / "results.json").write_text(
        json.dumps(out, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rerun",
        type=Path,
        help="Read nine regenerated R50 files and score into the same folder",
    )
    args = parser.parse_args()
    run(args.rerun, args.rerun)
