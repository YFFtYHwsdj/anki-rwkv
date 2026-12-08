"""Shared calibration, paired event scores and user-cluster intervals."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm


def calibrate(raw, y):
    X = np.column_stack((np.ones(len(y)), raw))

    def obj(w):
        z = raw + X[:, 0] * w[0] + raw * w[1]
        return np.logaddexp(0, z).sum() - (z * y).sum() + 0.5 * w @ w, (
            X * (expit(z) - y)[:, None]
        ).sum(0) + w

    r = minimize(
        obj,
        np.zeros(2),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-11, "maxiter": 100},
    )
    assert r.success
    return r.x


def auc_influence(y, p):
    pos = y == 1
    a, b = p[pos], p[~pos]

    def fraction(x, other):
        sorted_other = np.sort(other)
        return (
            np.searchsorted(sorted_other, x, "left")
            + np.searchsorted(sorted_other, x, "right")
        ) / (2 * len(other))

    va = fraction(a, b)
    vb = 1 - fraction(b, a)
    value = va.mean()
    np.testing.assert_allclose(value, vb.mean(), atol=1e-12, rtol=0)
    psi = np.empty(len(y))
    psi[pos] = (va - value) / len(a)
    psi[~pos] = (vb - value) / len(b)
    return value, psi


def measures(y, ps):
    a = ((ps >= 0.5) == y).mean(0)
    losses = -np.log(np.where(y, ps, 1 - ps)).mean(0)
    auc, inf = zip(*(auc_influence(y, p) for p in ps))
    return dict(acc=a.mean(), loss=losses.mean(), auc=np.mean(auc)), dict(
        acc=(a - a.mean()) / len(y),
        loss=(losses - losses.mean()) / len(y),
        auc=np.mean(inf, axis=0),
    )


def interval(v, psi, u, count):
    ids, ix = np.unique(u, return_inverse=True)
    g = np.bincount(ix, weights=psi)
    w = norm.ppf(1 - 0.025 / count) * np.sqrt(len(ids) / (len(ids) - 1) * sum(g * g))
    return [v, v - w, v + w]


def stats(rows, pairs, fac=1):
    keys = list(rows[0])[2:]
    u, y = [np.concatenate([a[k] for a in rows]) for k in ["u", "y"]]
    assert len(set(u)) == sum(len(set(a["u"])) for a in rows)
    s = dict(
        n=len(y), users=len(set(u)), rate=float(y.mean()), scores={}, diff={}, folds={}
    )
    inf = {}
    for k in keys:
        p = np.concatenate([row[k] for row in rows], 1)
        assert np.isfinite(p).all() and (p > 0).all() and (p < 1).all()
        s["scores"][k], inf[k] = measures(y, p)
        s["scores"][k].update(mean=float(p.mean()), brier=float(((p - y) ** 2).mean()))
        s["folds"][k] = [
            float(-np.log(np.where(row["y"], row[k], 1 - row[k])).mean())
            for row in rows
        ]
    for pair in pairs:
        left, right = pair.split(":")
        s["diff"][pair] = {
            m: interval(
                s["scores"][left][m] - s["scores"][right][m],
                inf[left][m] - inf[right][m],
                u,
                2 * len(pairs) * fac,
            )
            for m in ["loss", "auc"]
        }
    return s
