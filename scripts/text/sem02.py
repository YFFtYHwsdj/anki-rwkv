"""Read-only frozen panel diagnostics for SEM02."""

import json
from time import monotonic
import numpy as np
import torch
from scipy.special import logit
from scripts.experiment_provenance import process_provenance
from . import PILOT, ad50

OUT = PILOT / "sem02-closed-loop"


def supply(cards, warm):
    return len(set(cards[warm:]) - set(cards[:warm]))


def pairs(cards, visible):
    first = {}
    for j, c in enumerate(cards):
        if c not in first:
            first[c] = j
        else:
            i = first[c]
            first[c] = None
            if i is not None and visible[i] and visible[j]:
                yield i, j


def diagnostic(rows):
    u, a, t, p, d, y, h, acc = rows.T
    keys = np.column_stack(
        [
            u,
            a,
            np.searchsorted([600, 86400, 604800], t, side="right"),
            np.searchsorted([0.5, 0.75, 0.9], p, side="right"),
        ]
    )
    _, g, n = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    g = g.ravel()

    def center(v):
        return v - (np.bincount(g, v) / n)[g]

    x = np.column_stack(list(map(center, [np.log1p(t), p, h, acc])))
    z = np.column_stack([center(d), center(y)])
    r, b = (z - np.einsum("ij,jk->ik", x, np.linalg.lstsq(x, z, rcond=None)[0])).T
    result = dict(
        rows=len(y), users=len(set(u)), matched=int((n > 1).dot(n)), slope=None
    )
    if r @ r < 1e-12:
        return result
    _, ix = np.unique(u, return_inverse=True)
    num = np.bincount(ix, r * b)
    den = np.bincount(ix, r * r)
    w = np.random.default_rng(3201).multinomial(
        len(num), np.full(len(num), 1 / len(num)), 10000
    )
    design = np.column_stack([x, z])
    grams = np.array(
        [
            np.einsum("ni,nj->ij", design[ix == i], design[ix == i])
            for i in range(len(num))
        ]
    )
    draws = np.einsum("du,uij->dij", w, grams)
    matrix = draws[:, :-1, :-1]
    good = np.linalg.matrix_rank(matrix) == matrix.shape[-1]
    coefficients = np.linalg.solve(matrix[good], draws[good, :-1, -1:])[:, -1, 0]
    slope = num.sum() / den.sum()
    result.update(
        slope=float(slope),
        ci=np.quantile(coefficients, [0.025, 0.975]).tolist(),
        valid_draws=int(good.sum()),
        partial_r2=float(slope**2 * (r @ r) / (b @ b)) if b @ b > 1e-12 else None,
    )
    return result


def audit(panel):
    with np.load(PILOT / panel / "pred.npz") as data:
        if panel == "ad49":
            seq = torch.load(PILOT / "ad39/seq.pt", weights_only=False)
            on, off = [data[k].mean(0) for k in ("R50", "R50Raw")]
        else:
            info, users, _ = ad50.audit(1500)
            assert json.loads(json.dumps(info)) == json.loads(
                (ad50.out / "audit.json").read_text()
            )
            seq = [
                dict(
                    cards=[r[1] for r in users[u]],
                    time=np.array([r[0] for r in users[u]]) / 1000,
                    labels=np.array([r[2] > 1 for r in users[u]]),
                    score=np.ones(len(users[u]), bool),
                )
                for u in sorted(users)
            ]
            on, off = [data[k].reshape(-1, 2) for k in ("On", "Off")]
        delta = logit(on[:, 1]) - logit(off[:, 1])
        rows = []
        pools = []
        start = 0
        for u, s in enumerate(seq):
            cards = s["cards"]
            pools.append([supply(cards, w) for w in (0, 20, 50, 100, len(cards) // 2)])
            new = np.zeros(len(cards), bool)
            new[np.unique(cards, return_index=True)[1]] = True
            q = s["score"] | new
            ix = start + q.cumsum() - 1
            y = s["labels"]
            np.testing.assert_array_equal(data["new"].ravel()[ix[q]], new[q])
            np.testing.assert_array_equal(data["y"].ravel()[ix[q]], y[q])
            if panel == "ad49":
                assert (data["u"][ix[q]] == s["user"]).all()
            for i, j in pairs(cards, q):
                rows.append(
                    [
                        u,
                        y[i],
                        s["time"][j] - s["time"][i],
                        off[ix[j], 0],
                        delta[ix[i]],
                        y[j],
                        np.log1p(i),
                        (y[:i].sum() + 1) / (i + 2),
                    ]
                )
            start += int(q.sum())
        assert start == len(delta)
    a = np.array(rows)
    np.save(OUT / (panel + "-pairs.npy"), a)
    return dict(
        supply=pools,
        eligible=(np.array(pools) >= 120).sum(0).tolist(),
        all=diagnostic(a),
        wrong=diagnostic(a[a[:, 1] == 0]),
        correct=diagnostic(a[a[:, 1] == 1]),
    )


if __name__ == "__main__":
    start = monotonic()
    source = process_provenance()
    OUT.mkdir(exist_ok=True)
    result = dict(source=source)
    for panel in ("ad49", "ad50-language"):
        result[panel] = audit(panel)
        print(panel, {k: v for k, v in result[panel].items() if k != "supply"})
    result["seconds"] = monotonic() - start
    (OUT / "gate.json").write_text(json.dumps(result, indent=2, allow_nan=False))


@torch.inference_mode()
def query(model, state, args):
    features, cards, elapsed, behavior = args
    clean = features.clone()
    clean[..., 8:13] = 0
    clean[..., 23] = 1
    return model(clean, cards, elapsed, behavior, state)[0][..., :2].numpy()


@torch.inference_mode()
def commit(model, state, args):
    return model(*args, state)[1]


def deck(inventory, public, warm=20, count=120):
    seen = set(inventory[:warm])
    result = []
    for c in (*inventory[warm:], *public):
        if c not in seen:
            seen.add(c)
            result.append(int(c))
            if len(result) == count:
                return result
    raise ValueError("Insufficient unique cards")


def panels():
    from . import batches

    k = torch.load(PILOT / "ad39/seq.pt", weights_only=False)
    for s in k:
        s["A"] = batches.behavior(s)
    _, users, texts = ad50.audit(1500)
    lookup = {s: i for i, s in enumerate(texts)}
    language = [ad50.sequence(users[u], lookup) for u in sorted(users)]
    for s in language:
        s["A"] = batches.behavior(s, valid=s["valid"])
    return {"ad49": k, "ad50-language": language}


def inventories(data):
    from hashlib import sha256

    result = {}
    for panel, seq in data.items():
        catalog = sorted(set(int(t) for s in seq for t in s["texts"]))
        public = sorted(
            catalog, key=lambda c: sha256(f"SEM02/{panel}/{c}".encode()).digest()
        )
        rows = []
        for s in seq:
            ids = s["texts"]
            # Freeze catalog membership independently of replay order.
            personal = set(ids)
            chosen = deck([*ids[:20], *(c for c in public if c in personal)], public)
            rows.append(dict(cards=chosen, supplement=len(set(chosen) - set(ids))))
        result[panel] = rows
    return result


@torch.inference_mode()
def parity(*, exact=True):
    from . import batches, FOLDS, SEEDS, ad17_qa
    from .text_long_model import LongTextRWKV

    torch.set_num_threads(1)
    result = dict(
        source=process_provenance(),
        ad17={f"{d}{f}": ad17_qa.verify(d, f) for d in "KX" for f in FOLDS},
    )
    data = panels()
    start = monotonic()
    if exact:
        (OUT / "decks-locked.json").write_text(json.dumps(inventories(data)))
    for name, seq in data.items():
        if name == "ad49":
            seq = sorted(seq, key=lambda a: len(a["cards"]))
        groups = [batches.batch(seq[j : j + 8])[:4] for j in range(0, len(seq), 8)]
        for path in [
            None,
            *[PILOT / "ad46" / f"R50_{f}_{s}.pt" for f in FOLDS for s in SEEDS],
        ]:
            m = LongTextRWKV(42).eval()
            if path:
                m.load_state_dict(
                    torch.load(path, weights_only=True, map_location="cpu")["model"]
                )
            key = name + "/" + (path.stem if path else "Base")
            errors = []
            for x in groups:
                ref = batches.predict(m, x)[0]
                state = None
                pred = []
                for j in range(ref.shape[1]):
                    args = tuple(v[:, j : j + 1] for v in x)
                    if exact:
                        p, state = prefix(m, state, args)
                        pred.append(p)
                    else:
                        p, state = m(*args, state)
                        pred.append(p[..., :2].numpy())
                errors.append(abs(np.concatenate(pred, 1) - ref).reshape(-1, 2))
            a = np.concatenate(errors)
            result[key] = dict(
                elapsed=monotonic() - start,
                maximum=a.max(0).tolist(),
                violations=(a >= 1e-6).sum(0).tolist(),
            )
            print(key, result[key], flush=True)
            (OUT / ("prefix.json" if exact else "parity.json")).write_text(
                json.dumps(result, indent=2)
            )
    assert all(max(v["maximum"]) < 1e-6 for k, v in result.items() if "/" in k)


@torch.inference_mode()
def prefix(model, state, args):
    """Replay only the visible prefix of a 64-event scan, returning a fresh state."""
    if any(v.shape[1] != 1 for v in args):
        raise ValueError("Expected exactly one event per lane")
    anchor, history = (None, None) if state is None else state
    current = (
        tuple(v.clone() for v in args)
        if history is None
        else tuple(torch.cat((a, b), 1) for a, b in zip(history, args, strict=True))
    )
    p, updated = model(*current, anchor)
    return p[:, -1:, :2].numpy().copy(), (
        (updated, None) if current[0].shape[1] == 64 else (anchor, current)
    )
