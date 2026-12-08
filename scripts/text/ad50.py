"""Frozen Language transfer, run from the repository root."""

import html
import json
import re
import unicodedata
import math
import time
from typing import NamedTuple
import numpy as np
import torch
from scipy.special import expit, logit
from scripts.experiment_provenance import process_provenance
from . import batches
from .association import curves, recall, split, scaled
from .metrics import auc_influence
from .text_long_model import Capture
from .artifacts import FOLDS, SEEDS
from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256
from .artifacts import PILOT

out = PILOT / "ad50-language"
data = Path("data/text-data/anki-language-learning")


def clean(fields):
    s = unicodedata.normalize("NFKC", " ".join(fields))
    return " ".join(
        html.unescape(re.sub(r"<[^>]*>|\[sound:[^\]]*\]", " ", s, flags=re.I))
        .casefold()
        .split()
    )


def audit(cap):
    info = {}

    def read(name):
        file = data / (name + ".jsonl")
        schema = Counter()
        with file.open() as f:
            for line in f:
                r = json.loads(line)
                schema[",".join(sorted(r))] += 1
                yield r["learner_id"], r
        info[name] = dict(schema=schema, sha=sha256(file.read_bytes()).hexdigest())

    notes = {}
    fields = Counter()
    for u, r in read("notes"):
        k = u, r["note_id"]
        assert k not in notes
        notes[k] = clean(r["fields"])
        fields[len(r["fields"])] += 1
    cards = {}
    for u, r in read("cards"):
        k = u, r["card_id"]
        assert k not in cards and (u, r["note_id"]) in notes
        cards[k] = r["note_id"]
    users = defaultdict(list)
    counts = Counter()
    texts = set()
    for u, r in read("reviews"):
        c, t, g, v = (
            r[k] for k in ("card_id", "timestamp_ms", "rating", "review_type")
        )
        n = cards[u, c]
        counts[f"{g}/{v}"] += 1
        if 1 <= g <= 4 and 0 <= v <= 3:
            s = notes[u, n]
            texts.add(s)
            users[u].append((t, c, g, n, s))
    stats = {}
    for u, a in sorted(users.items()):
        inversions = sum(x[0] > y[0] for x, y in zip(a, a[1:]))
        a.sort(key=lambda x: x[0])
        p = a[:cap]
        stats[u] = dict(
            valid=len(a),
            inversions=inversions,
            ties=len(a) - len({x[0] for x in a}),
            prefix_ties=len(p) - len({x[0] for x in p}),
            cards=len({x[1] for x in p}),
            notes=len({x[3] for x in p}),
            empty=sum(not x[4] for x in p),
        )
        users[u] = p
    order = sorted({x[4] for a in users.values() for x in a})
    info.update(
        fields=dict(fields),
        grades=counts,
        users=stats,
        unique=len(texts - {""}),
        cap=cap,
        encode=len(order),
        longest=max(map(len, order)),
        order=sha256(json.dumps(order).encode()).hexdigest(),
    )
    return info, users, order


def encode():
    from .qwen import encode as embed

    meta = dict(source=process_provenance())
    info, _, texts = audit(1500)
    assert json.loads(json.dumps(info)) == json.loads((out / "audit.json").read_text())
    meta["order"] = info["order"]
    start = time.monotonic()
    embed(texts, meta, dest=out, context=8192, port=18450)
    meta["seconds"] = time.monotonic() - start
    (out / "encoded.json").write_text(json.dumps(meta, indent=2))


class _Last(NamedTuple):
    first_day: int
    first_second: int
    day: int
    timestamp: float
    index: int
    new_count: int
    codes: np.ndarray


def _elapsed(x):
    return 0.0 if x == -1 else math.log1p(x + 1e-5)


def _phase(x, period):
    angle = math.tau * (x % period) / period
    return math.sin(angle), math.cos(angle)


def features(rows):
    result = []
    cards = {}
    rng = np.random.default_rng(0)
    shared_codes = rng.integers(4, size=16) - 1.5
    prev_time, prev_day = -math.inf, 0
    today_new = today_reviews = 0
    for i, (ms, card, rating, _, _) in enumerate(rows):
        timestamp = ms / 1000
        if not math.isfinite(timestamp) or timestamp < prev_time:
            raise ValueError(f"row {i}: expected finite, nondecreasing epoch seconds")
        if (
            isinstance(rating, bool)
            or not isinstance(rating, (int, np.integer))
            or not 1 <= rating <= 4
        ):
            raise ValueError(f"row {i}: expected integer Anki rating 1..4")
        second = math.floor(timestamp)
        if i == 0:
            origin = second // 86400
        day = second // 86400 - origin
        if day != prev_day:
            today_new = today_reviews = 0
        last = cards.get(card)
        if last is None:
            first_day, first_second = day, second
            days = seconds = -1
            diff_new = diff_reviews = 0
            today_new += 1
            codes = (
                rng.integers(4, size=24) - 1.5
            )  # independent card and surrogate note codes
        else:
            first_day, first_second = last.first_day, last.first_second
            days, seconds = day - last.day, second - math.floor(last.timestamp)
            diff_new, diff_reviews = len(cards) - last.new_count, i - last.index - 1
            codes = last.codes

        # Integration manual 6.5-6.6. The first interval contributes -1 even
        # to cumulative age; whole-second differences telescope thereafter.
        cum_seconds = second - first_second - 1
        f = np.zeros(92, dtype=np.float32)
        f[:8] = (
            (_elapsed(days) - 1.51) / 1.62,
            (_elapsed(day - first_day - 1) - 2.14) / 2.25,
            (_elapsed(seconds) - 9.96) / 5.21,
            *_phase(seconds, 86400),
            (_elapsed(cum_seconds) - 10.86) / 5.80,
            *_phase(cum_seconds, 86400),
        )
        f[13:16] = 1
        f[16:22] = (
            math.log(math.log(math.e + day - prev_day)),
            ((day % 7) - 3) / 3,
            (math.log(3 + diff_new) - 2.945) / 2.011,
            (math.log(3 + diff_reviews) - 4.64) / 2.59,
            (math.log(3 + today_new) - 2.55) / 1.41,
            (math.log(3 + today_reviews) - 4.59) / 1.30,
        )
        f[24:48], f[48:64] = codes, shared_codes
        for j, period in enumerate((3, 7, 30, 100, 365, 3650, 36500)):
            f[64 + 4 * j : 68 + 4 * j] = (
                *_phase(day, period),
                *_phase(first_day, period),
            )

        f[8 + rating] = 1
        result.append(f)
        cards[card] = _Last(
            first_day,
            first_second,
            day,
            timestamp,
            i,
            len(cards) + (last is None),
            codes,
        )
        prev_time, prev_day = timestamp, day
        today_reviews += 1
    return np.stack(result)


def visible(t, c, n, text):
    unique, idx = np.unique(text, return_inverse=True)
    grams = [{s[j : j + 3] for j in range(max(1, len(s) - 2))} for s in unique]
    near = np.eye(len(unique), dtype=bool)
    for i, a in enumerate(grams):
        for j, b in enumerate(grams[:i]):
            if 5 * min(len(a), len(b)) >= 4 * max(len(a), len(b)) and 9 * len(
                a & b
            ) >= 4 * (len(a) + len(b)):
                near[i, j] = near[j, i] = True
    return (
        (t < t[:, None])
        & (c != c[:, None])
        & (n != n[:, None])
        & ~near[idx[:, None], idx]
    )


def sequence(rows, lookup):
    ms, card, grade, note, text = zip(*rows)
    t = np.array(ms) / 1000
    assert (np.diff(t) > 0).all()
    c = np.unique(card, return_inverse=True)[1]
    valid = visible(t, c, np.array(note), text)
    last = {}
    prior = []
    for i, k in enumerate(c):
        prior.append(last.get(k, i))
        last[k] = i
    return dict(
        cards=c,
        features=features(rows),
        time=t,
        elapsed=t - t[prior],
        labels=(np.array(grade) > 1).astype(float),
        score=np.ones(len(t), bool),
        texts=[lookup[x] for x in text],
        valid=valid,
    )


def channels(s, h, model, Q, rngs):
    pars = curves(model, h)
    t, c = s["time"], s["cards"]
    vec = torch.from_numpy(Q[s["texts"]])
    keys = (vec @ vec.T).numpy()
    result = np.zeros((4, len(t)))
    for i, mask in enumerate(s["valid"]):
        v = np.flatnonzero(mask)
        if not len(v):
            continue
        _, ix, inv = np.unique(c[v[::-1]], return_index=True, return_inverse=True)
        j = v[::-1][ix]
        r = recall(pars, j, t[i] - t[j])[inv[::-1]]
        new = s["elapsed"][v] == 0
        groups = np.stack([new, ~new])
        sim = keys[i, v].astype(float)
        for k, rng in enumerate([None, *rngs]):
            x = sim.copy()
            if rng is not None:
                for g in groups:
                    x[g] = rng.permutation(sim[g])
            result[k, i] = (
                split(x, s["labels"][v], r, groups.astype(float))[0]
                .astype("f")
                .astype(float)
                .mean()
            )
    return result


def summarize(pred, y, new):
    result = {}
    draws = np.random.default_rng(20261208).integers(8, size=(10000, 8))
    for name, mask, col in [("first", new, 1), ("repeat", ~new, 1), ("curve", ~new, 0)]:
        count = mask.sum(1)
        row = result[name] = dict(
            count=count.tolist(), success=(y * mask).sum(1).tolist()
        )
        for metric in ["LL", "AUC"]:
            scores = row[metric] = {}

            def agg(x):
                ok = np.isfinite(x)
                weights = np.stack([count * ok, ok])
                w = weights[:, draws]
                return dict(
                    sample=float(np.average(x[ok], weights=count[ok])),
                    equal=float(x[ok].mean()),
                    users=[float(z) if np.isfinite(z) else None for z in x],
                ), (w * np.nan_to_num(x)[draws]).sum(2) / w.sum(2).clip(1)

            raw = {}
            for arm, p in pred.items():
                vals = []
                for a, b, m in zip(y, p[:, :, col], mask):
                    z, q = a[m], b[m]
                    if metric == "LL":
                        vals.append(-np.where(z, np.log(q), np.log1p(-q)).mean())
                    else:
                        vals.append(
                            auc_influence(z, q)[0] if z.min() != z.max() else np.nan
                        )
                raw[arm] = np.array(vals)
                scores[arm] = agg(raw[arm])[0]
            for arm in ("Base", "Off", "Perm"):
                d = raw["On"] - raw[arm]
                item, boot = agg(d)
                item["signs"] = "".join(
                    "?" if np.isnan(x) else "+" if x > 0 else "-" if x < 0 else "0"
                    for x in d
                )
                item["ci"] = np.percentile(boot, [2.5, 97.5], axis=1).T.tolist()
                scores["On-" + arm] = item
    return result


@torch.no_grad()
def run():
    start = time.monotonic()
    torch.set_num_threads(1)
    result = dict(source=process_provenance(), weights={})
    info, users, texts = audit(1500)
    assert json.loads(json.dumps(info)) == json.loads((out / "audit.json").read_text())
    meta = json.loads((out / "encoded.json").read_text())
    Q = np.load(out / "qwen.npy")
    assert (
        meta["order"] == info["order"] and sha256(Q).hexdigest() == meta["matrix_sha"]
    )
    np.testing.assert_allclose(np.linalg.norm(Q, axis=1), 1, atol=1e-5)
    lookup = {s: i for i, s in enumerate(texts)}
    seq = [sequence(users[u], lookup) for u in sorted(users)]
    for s in seq:
        s["A"] = batches.behavior(s, valid=s["valid"])
    inputs = batches.batch(seq)
    new = inputs[2].numpy() == 0
    y = inputs[4].numpy().astype(float)
    release = Capture(42).eval()
    p, h = batches.predict(release, inputs, True)
    base = p.astype(float)
    rngs = [np.random.default_rng(k) for k in (501, 502, 503)]
    e = np.stack([channels(s, a, release, Q, rngs) for s, a in zip(seq, h)], axis=1)
    arms = defaultdict(list)
    for fold in FOLDS:
        for seed in SEEDS:
            file = PILOT / "ad46" / f"R50_{fold}_{seed}.pt"
            result["weights"][str(file)] = sha256(file.read_bytes()).hexdigest()
            ck = torch.load(file, map_location="cpu", weights_only=True)
            model = batches.init_model(seed)
            model.load_state_dict(ck["model"])
            z = logit(batches.predict(model.eval(), inputs)[0].astype(float))
            z[:, :, 1] += new * float(ck["bias"])
            gate = scaled(logit(base[:, :, 1])).astype("f").astype(float)
            gate[new] = scaled(z[:, :, 1][new])
            delta = e * gate
            corrected = expit(z[None] + delta[..., None])
            corrected[:, :, :, 0][:, new] = 0.5
            arms["Off"].append(expit(z))
            arms["On"].append(corrected[0])
            arms["Perm"].append(corrected[1:].mean(0))
    pred = {"Base": base, **{k: np.mean(v, axis=0) for k, v in arms.items()}}
    assert all(np.all((p > 0) & (p < 1)) for p in pred.values())
    np.savez(out / "pred.npz", **pred, y=y, new=new, e=e)
    result.update(scores=summarize(pred, y, new), seconds=time.monotonic() - start)
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    import sys

    {"encode": encode, "score": run}[sys.argv[1]]()
