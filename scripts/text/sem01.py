"""Isolated SEM01 panel reconstruction. No training or baseline writes."""

import json
import sys
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit

import scripts.text
from scripts.experiment_provenance import process_provenance

from . import FOLDS, KARL, PILOT, SEEDS, ad50, batches
from .association import curves, recall, scaled, split
from .text_long_model import Capture

OUT = PILOT / "sem01-device"
ARCHIVE = Path(
    "artifacts/sources/experiment-sources/9e90cd4efd0125d388fed2a46c811e5a6708832bd1708ef0ea2d08eceef35a03/source.zip"
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        import hashlib

        return hashlib.file_digest(f, "sha256").hexdigest()


def order(texts):
    h = sha256()
    for t in texts:
        x = t.encode()
        h.update(len(x).to_bytes(8, "big") + x)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def assets():
    source = process_provenance()
    require(
        digest(ARCHIVE)
        == "739cd34f4c55c973cddc7ccbe96e0ff9f66957e1f0b0c990be306ffa4ea0dedd",
        "archive",
    )
    scripts.text.__path__.append(str(ARCHIVE.resolve()) + "/scripts/text")
    import importlib.util
    import zipimport

    from . import txt11

    spec = zipimport.zipimporter(str(ARCHIVE.resolve()) + "/scripts/text").find_spec(
        "text_backbone"
    )
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    txt11.legacy.text_backbone = legacy

    txt11.legacy.SHARD = Path(
        "data/text-data/karl-release/data/train-00000-of-00001.parquet"
    )
    _, cold, dev = txt11.load()
    extra = torch.load(PILOT / "ad39/extra.pt", weights_only=True)
    audit, users, lang = ad50.audit(1500)
    require(
        json.loads(json.dumps(audit)) == read(ad50.out / "audit.json"), "Language audit"
    )
    texts = [dev, extra, lang]
    meta = read(PILOT / "ad39/ready.json")
    require(
        [len(x) for x in texts] == [10736, 1238, 2579]
        and meta["dev"] == order(dev)
        and meta["order"] == order(extra),
        "vocabulary",
    )
    locks = {}
    for name, folder, ref, words, key in zip(
        ["dev", "extra", "language"],
        ["txt07", "ad39", "ad50-language"],
        ["encode-run", "ready", "encoded"],
        texts,
        [order(dev), order(extra), audit["order"]],
    ):
        root = PILOT / folder
        record = read(root / (ref + ".json"))
        path = root / "qwen.npy"
        q = np.load(path, mmap_mode="r")
        require(
            record["order"] == key
            and q.shape == (len(words), 4096)
            and q.dtype == np.float32
            and sha256(q).hexdigest() == record["matrix_sha"]
            and record["model_sha"]
            == "3fcd3febec8b3fd64435204db75bf0dd73b91e8d0661e0331acfe7e7c3120b85",
            name,
        )
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5, rtol=0)
        locks["vocab-" + name] = dict(
            rows=len(words), order=key, matrix=record["matrix_sha"]
        )
    require(digest(PILOT / "txt07/qwen.gguf") == record["model_sha"], "8B weights")
    prep = read(KARL / "prepare.json")
    panels = {}
    weights = {}
    for f in FOLDS:
        ref = np.load(PILOT / f"ad40/K{f}.npz")
        tr = set(prep[f"{f}tr"]["users"])
        lookup = {s["user"]: s for s in cold[f]}
        ids = list(dict.fromkeys(ref["u"].tolist()))
        require(
            not tr.intersection(ids)
            and set(ids) == set(lookup) == set(prep[f"{f}te"]["users"]),
            "fold",
        )
        panels[str(f)] = [lookup[u] for u in ids]
        for s in batches.getseq(f"{f}te", prep, "A"):
            a = lookup[s["user"]]
            for k in ("features", "cards", "score", "elapsed", "labels"):
                np.testing.assert_array_equal(s[k], a[k])
            a["A"] = s["A"]
            np.testing.assert_array_equal(
                np.flatnonzero(a["score"] | batches.first(a["cards"])),
                ref["pos"][ref["u"] == s["user"]],
            )
        for seed in SEEDS:
            path = PILOT / f"ad46/R50_{f}_{seed}.pt"
            h = digest(path)
            for r in ("ad49", "ad50-language"):
                require(
                    read(PILOT / r / "results.json")["weights"][str(path)] == h,
                    "weights",
                )
            bias = float(
                torch.load(path, weights_only=True, map_location="cpu")["bias"]
            )
            m = read(path.with_suffix(".json"))
            require(
                (m["fold"], m["seed"], m["arm"], m["bias"][-1])
                == (f, seed, "R50", bias),
                "bias",
            )
            weights[str(path)] = [h, bias, digest(path.with_suffix(".npy"))]
    panels["bucket"] = torch.load(PILOT / "ad39/seq.pt", weights_only=False)
    lookup = {t: i for i, t in enumerate(lang)}
    panels["language"] = [ad50.sequence(users[u], lookup) for u in sorted(users)]
    seen = set()
    counts = []
    for k, rows in panels.items():
        ref = np.load(
            PILOT
            / (
                f"ad40/K{k}.npz"
                if k.isdigit()
                else ("ad49" if k == "bucket" else "ad50-language") + "/pred.npz"
            )
        )
        if k != "language":
            ids = {s["user"] for s in rows}
            require(not seen.intersection(ids), "overlap")
            seen.update(ids)
            if k == "bucket":
                require(
                    all(not ids.intersection(prep[f"{f}tr"]["users"]) for f in FOLDS),
                    "reserve leakage",
                )
        arrays = []
        for i, s in enumerate(rows):
            new = batches.first(s["cards"])
            np.testing.assert_array_equal(new, s["elapsed"] == 0)
            ix = np.flatnonzero(new | s["score"])
            arrays.append(
                np.stack(
                    [np.full(len(ix), s.get("user", i)), ix, s["labels"][ix], new[ix]]
                )
            )
        u, pos, y, n = np.concatenate(arrays, axis=1)
        if k != "language":
            np.testing.assert_array_equal(u, ref["u"])
        for field, x in [("y", y), ("new", n)]:
            np.testing.assert_array_equal(x, ref[field].ravel())
        count = [len(rows), int(n.sum()), int(len(n) - n.sum())]
        counts.append(count)
        locks[k] = dict(
            count=count,
            events=sha256(np.stack([u, pos, y, n])).hexdigest(),
            history=sha256(
                b"".join(
                    np.asarray(s[a]).tobytes()
                    for s in rows
                    for a in (
                        "time",
                        "cards",
                        "texts",
                        "labels",
                        "score",
                        "families" if k != "language" else "valid",
                    )
                )
            ).hexdigest(),
        )
    np.testing.assert_array_equal(
        [np.sum(counts[:3], axis=0), *counts[3:]],
        [[139, 21291, 3058], [46, 6566, 878], [8, 2839, 9161]],
    )
    OUT.mkdir(exist_ok=True)
    path = OUT / "manifest.json"
    manifest = dict(locks=locks, weights=weights)
    if path.exists():
        require(read(path) == manifest, "frozen manifest")
    else:
        write(path, manifest)
    if (OUT / "assets.json").exists():
        saved = read(OUT / "assets.json")
        require(
            saved["lock"] == digest(path)
            and saved["inputs"] == digest(OUT / "inputs.pt"),
            "asset files",
        )
        print("Existing assets verified", counts)
        return
    torch.save((panels, texts), OUT / "inputs.pt")
    write(
        OUT / "assets.json",
        dict(
            source=source,
            inputs=digest(OUT / "inputs.pt"),
            lock=digest(path),
        ),
    )
    print(counts)


def inputs():
    m = read(OUT / "assets.json")
    require(
        digest(OUT / "inputs.pt") == m["inputs"]
        and digest(OUT / "manifest.json") == m["lock"],
        "asset lock",
    )
    return torch.load(OUT / "inputs.pt", weights_only=False)


def close(a, r):
    np.testing.assert_allclose(a, r, atol=1e-6, rtol=0)
    err = float(np.max(abs(a - r)))
    require(err < 1e-6, "prediction mismatch")
    return err


@torch.no_grad()
def freeze():
    panels, _ = inputs()
    release = Capture(42).eval()
    for k, rows in panels.items():
        path = OUT / (k + ".pt")
        if path.exists():
            require(
                read(path.with_suffix(".json"))["sha"] == digest(path), "frozen replay"
            )
            continue
        source = process_provenance()
        lang = k == "language"
        for s in rows:
            s["score"] = s["score"] | batches.first(s["cards"])
            s["A"] = batches.behavior(s, valid=s.get("valid"))
        size = 6 if k.isdigit() else 8
        seq = sorted(rows, key=lambda s: len(s["cards"]))
        for start in range(0, len(seq), size):
            group = seq[start : start + size]
            x = batches.batch(group)
            p, h = batches.predict(release, x, True)
            for j, s in enumerate(group):
                n = len(s["cards"])
                s["pars"] = curves(release, h[j, :n])
                s["base"] = p[j, :n][s["score"]].astype(float)
        base = np.concatenate([s["base"] for s in rows])
        new = np.concatenate([s["elapsed"][s["score"]] == 0 for s in rows])
        if k.isdigit():
            z = np.stack(
                [np.load(PILOT / f"ad46/R50_{k}_{seed}.npy") for seed in SEEDS]
            )
            close(base[:, 1], np.load(PILOT / f"ad40/K{k}.npz")["R"])
        elif lang:
            members = []
            for f in FOLDS:
                for seed in SEEDS:
                    ck = torch.load(
                        PILOT / f"ad46/R50_{f}_{seed}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    m = batches.init_model(seed)
                    m.load_state_dict(ck["model"])
                    a = logit(
                        batches.predict(m.eval(), x)[0].astype(float).reshape(-1, 2)
                    )
                    a[new, 1] += float(ck["bias"])
                    members.append(a)
            z = np.stack(members)
            ref = np.load(PILOT / "ad50-language/pred.npz")
            close(expit(z).mean(0), ref["Off"].reshape(-1, 2))
            close(base, ref["Base"].reshape(-1, 2))
        else:
            ref = np.load(PILOT / "ad49/pred.npz")
            z = logit(ref["R50Raw"])
            close(base, ref["Base"][0])
        gate = np.broadcast_to(
            scaled(logit(base[:, 1])).astype("f").astype(float), z.shape[:2]
        ).copy()
        gate[:, new] = scaled(z[:, new, 1])
        torch.save((rows, z, gate, new, base), path)
        write(path.with_suffix(".json"), dict(sha=digest(path), source=source))
        print("frozen", k, flush=True)


def match(a, ref, groups):
    out = a.copy()
    for g in groups:
        ix = np.flatnonzero(g)
        out[ix[np.argsort(a[g], kind="stable")]] = np.sort(ref[g])
    return out


def similarities(s, Q):

    t = s["time"]
    q = np.flatnonzero(s["score"])
    vec = torch.from_numpy(Q[s["texts"]])
    if "valid" in s:
        keys = (vec @ vec.T).numpy()
    else:
        keys = np.empty((len(q), len(t)), "f")
        for g in (s["elapsed"][q] > 0, s["elapsed"][q] == 0):
            if g.any():
                keys[g] = (vec[q[g]] @ vec.T).numpy()
    return keys


def channels(s, Q, rngs):
    t, c = s["time"], s["cards"]
    q = np.flatnonzero(s["score"])
    keys, ref = (
        (similarities(s, Q[0]), similarities(s, Q[1]))
        if isinstance(Q, tuple)
        else (similarities(s, Q), None)
    )
    result = np.zeros((4, len(q)))
    for row, i in enumerate(q):
        v = np.flatnonzero(
            s["valid"][i]
            if "valid" in s
            else ((t < t[i]) & (s["families"] != s["families"][i]))
        )
        if not len(v):
            continue
        _, ix, inv = np.unique(c[v[::-1]], return_index=True, return_inverse=True)
        j = v[::-1][ix]
        r = recall(s["pars"], j, t[i] - t[j])[inv[::-1]]
        new = s["elapsed"][v] == 0
        groups = np.stack([new, ~new])
        sim = keys[row, v].astype(float)
        if ref is not None:
            sim = match(sim, ref[row, v].astype(float), groups)
        for k, rng in enumerate([None, *rngs]):
            a = sim.copy()
            if rng is not None:
                for g in groups:
                    a[g] = rng.permutation(sim[g])
            result[k, row] = (
                split(a, s["labels"][v].astype(float), r, groups.astype(float))[0]
                .astype("f")
                .astype(float)
                .mean()
            )
    return result


def score(k, Q, name):
    path = OUT / (k + ".pt")
    require(digest(path) == read(path.with_suffix(".json"))["sha"], "frozen")
    rows, z, gate, new, base = torch.load(path, weights_only=False)
    rngs = [np.random.default_rng(j) for j in (501, 502, 503)]
    e = np.concatenate([channels(s, Q, rngs) for s in rows], axis=1)
    p = expit(z[None] + (gate * e[:, None, :])[..., None])
    p[:, :, new, 0] = 0.5
    pred = dict(On=p[0], Perm=p[1:].mean(0), Off=expit(z), Base=base[None])
    errors = {}
    if k == "language":
        pred = {a: v.mean(0, keepdims=True) for a, v in pred.items()}
        if name == "8B":
            ref = np.load(PILOT / "ad50-language/pred.npz")
            errors["e"] = close(e, ref["e"].reshape(4, -1))
            for a, v in pred.items():
                errors[a] = close(v[0], ref[a].reshape(-1, 2))
    elif name == "8B":
        if k == "bucket":
            ref = np.load(PILOT / "ad49/pred.npz")
            errors["On"] = close(pred["On"], ref["R50"])
            errors["Off"] = close(pred["Off"], ref["R50Raw"])
        else:
            d = np.load(PILOT / f"ad40/K{k}.npz")["d"]
            g = scaled(logit(base[:, 1])).astype("f").astype(float)
            errors["delta"] = close(e[0] * g, d)
            check = expit(z + d[None, :, None])
            check[:, new, 0] = 0.5
            check[:, new, 1] = expit(z[:, new, 1] + gate[:, new] * (d[new] / g[new]))
            errors["On"] = close(pred["On"], check)
    y = np.concatenate([s["labels"][s["score"]] for s in rows])
    u = np.concatenate(
        [np.full(s["score"].sum(), s.get("user", i)) for i, s in enumerate(rows)]
    )
    np.savez(OUT / f"{name}-{k}.npz", **pred, e=e, y=y, u=u, new=new)
    print(name, k, errors, flush=True)
    return errors


def ci(x):
    return [float(x[0]), *np.percentile(x[1:], [2.5, 97.5]).tolist()]


def contrasts(L, a):
    g = L["Off"] - L[a]
    ref = L["Off"] - L["8B"]
    valid = ref[0] > 0.001 + 1e-14 and ci(ref)[1] > 0
    return dict(
        G=ci(g),
        R=ci(g / ref) if valid and np.all(ref != 0) else None,
        T80=ci(g - 0.8 * ref),
        S=ci(L[a + "-Perm"] - L[a]),
        D=ci(L[a] - L["8B"]),
    )


def summarize(names):
    """Recompute the full score tree without writing experiment files."""
    result = {}
    for panel, parts in [
        ("AD46", ["2", "3", "4"]),
        ("AD49", ["bucket"]),
        ("AD50", ["language"]),
    ]:
        data = {a: [dict(np.load(OUT / f"{a}-{k}.npz")) for k in parts] for a in names}

        def cat(a, key):
            return np.concatenate(
                [x[key] for x in data[a]], axis=0 if key in ["u", "new", "y"] else 1
            )

        u, new, y = [cat("8B", x) for x in ["u", "new", "y"]]
        pred = {a: cat("8B", a) for a in ["Base", "Off"]}
        for a in names:
            for key in ["u", "new", "y", "Off", "Base"]:
                np.testing.assert_array_equal(cat(a, key), cat("8B", key))
            pred[a] = cat(a, "On")
            pred[a + "-Perm"] = cat(a, "Perm")
        result[panel] = {}
        evidence = {}
        for a in names:
            x = cat(a, "e")[0]
            ref = cat("8B", "e")[0]
            evidence[a] = {}
            for label, mask in [("first", new), ("repeat", ~new)]:
                v = x[mask]
                evidence[a][label] = dict(
                    sd=float(v.std()),
                    p95=float(np.percentile(abs(v), 95)),
                    corr=float(np.corrcoef(v, ref[mask])[0, 1]),
                    zero=float(np.mean(v == 0)),
                )
        result[panel]["evidence"] = evidence
        for head, mask, col in [
            ("first", new, 1),
            ("instant", ~new, 1),
            ("curve", ~new, 0),
        ]:
            ids, ix = np.unique(u[mask], return_inverse=True)
            count = np.bincount(ix)
            rng = np.random.default_rng(20261208)
            draws = []
            for part in data["8B"]:
                group = np.flatnonzero(np.isin(ids, part["u"]))
                draws.append(rng.choice(group, (10000, len(group))))
            draw = np.vstack([np.arange(len(ids)), np.hstack(draws)])
            losses = {}
            for a, v in pred.items():
                p = v[:, mask, col]
                loss = -np.log(np.where(y[mask], p, 1 - p)).mean(0)
                require(np.isfinite(loss).all(), "loss")
                losses[a] = np.bincount(ix, weights=loss) / count
            item = result[panel][head] = {}
            for key, w in [("event", count), ("equal", np.ones(len(ids)))]:
                L = {
                    a: (v * w)[draw].sum(1) / w[draw].sum(1) for a, v in losses.items()
                }
                item[key] = dict(
                    LL={a: ci(x) for a, x in L.items()},
                    metrics={a: contrasts(L, a) for a in names},
                )
            if panel != "AD50":
                ref = read(PILOT / panel.lower() / "results.json")[head]["scores"][
                    "R50"
                ]["loss"]
            else:
                ref = read(PILOT / "ad50-language/results.json")["scores"][
                    "repeat" if head == "instant" else head
                ]["LL"]["On"]["sample"]
            require(abs(ref - item["event"]["LL"]["8B"][0]) < 1e-8, "historical LL")
            print(panel, head, item["event"]["LL"]["8B"][0], flush=True)
        result[panel]["screen"] = {
            a: verdict(result[panel], a) for a in names if a in ("0.6B", "4B")
        }
    return result


def report(names):
    write(OUT / (names[-1] + "-scores.json"), summarize(names))


def mrl(q, dim):
    require(0 < dim <= q.shape[1], "dimension")
    a = q[:, :dim].copy()
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    require(np.all(np.isfinite(norm) & (norm > 0)), "prefix")
    return a / norm


NAMES = ["8B", "8B-MRL1024", "8B-MRL2560", "0.6B", "4B"]


def verdict(panel, name):
    first = panel["first"]
    event = first["event"]["metrics"][name]
    ratio = event["R"]
    if (
        (ratio is not None and ratio[0] < 0.8)
        or first["equal"]["metrics"][name]["G"][0] <= 0
        or event["S"][0] <= 0
        or any(
            panel[h]["event"]["metrics"][name]["D"][0] > 0.001
            for h in ("instant", "curve")
        )
    ):
        return "fail"
    return "inconclusive" if ratio is None else "pass"


def embeddings(name, panel):
    def load(tag):
        if name == "8B":
            folder = {"dev": "txt07", "extra": "ad39", "language": "ad50-language"}[tag]
            return np.load(PILOT / folder / "qwen.npy")
        return np.load(OUT / name / tag / "vectors.npy")

    q = load("language" if panel == "language" else "dev")
    return np.concatenate([q, load("extra")]) if panel == "bucket" else q


def run(name):
    require(
        name in NAMES[:3] + ["0.6B-matched", "4B-matched"],
        "use scripts.text.qwen encode for real encoders",
    )
    source = process_provenance()
    start = time.monotonic()
    if name == "8B":
        freeze()
    errors = {}
    for k in ("language", "2", "3", "4", "bucket"):
        q = embeddings("8B", k)
        if "-MRL" in name:
            q = mrl(q, int(name.split("MRL")[1]))
        if name.endswith("-matched"):
            q = (embeddings(name.removesuffix("-matched"), k), q)
        errors[k] = score(k, q, name)
    write(
        OUT / (name + "-run.json"),
        dict(source=source, seconds=time.monotonic() - start, errors=errors),
    )
    report(
        ["8B", name] if name.endswith("-matched") else NAMES[: NAMES.index(name) + 1]
    )


SUPPORT = PILOT / "sem03-support"


def volume(x, c):
    """Rows are beta 4 and 16. Each card has a fixed text within group."""
    if not len(x):
        return np.zeros((2, 5))
    _, ix, n = np.unique(c, return_index=True, return_counts=True)
    a = np.exp(np.array([[4.0], [16.0]]) * (x[ix] - x.max()))
    u = a / a.sum(1, keepdims=True)
    w = a / (a @ n)[:, None]
    r = np.maximum(u - 1 / len(ix), 0)
    if np.ptp(x) == 0:
        r.fill(0)
    mass = r.sum(1)
    event = w**2 @ n
    return np.column_stack(
        (
            event / ((w * n) ** 2).sum(1),
            1 / (u * u).sum(1),
            mass**3 / np.maximum((r * r).sum(1), 1e-100),
            1 / (event * len(c)),
            w.max(1),
        )
    )


def decompose(x, y, r, g):
    w = g / g.sum(1, keepdims=True).clip(1)
    bg = 4 * (w * r * (y - (w @ y)[:, None])).sum(1)
    parts = split(x, y, r, g)[0].astype("f").astype(float)
    parts[:, 1:] -= bg[:, None]
    return parts, bg


def objective(z, d, y, lang):
    p = expit(z)
    if lang:
        m = p.mean(0)
        return -np.log(np.where(y, m, 1 - m)), (m - y) / (m * (1 - m)) * (
            p * (1 - p) * d
        ).mean(0)
    return -np.log(np.where(y, p, 1 - p)).mean(0), ((p - y) * d).mean(0)


PANELS = {"AD46": ["2", "3", "4"], "AD49": ["bucket"], "AD50": ["language"]}
DIMS = (512, 256, 128)


def compression():
    """Reuse the locked scorer on private copies in this single-process CLI."""
    import shutil

    global OUT
    source = OUT
    names = ["8B", *[f"MRL{d}" for d in DIMS]]
    try:
        OUT = SUPPORT
        for keys in PANELS.values():
            for k in keys:
                for f in (k + ".pt", k + ".json", f"8B-{k}.npz"):
                    shutil.copyfile(source / f, OUT / f)
                q = embeddings("8B", k)
                for d in DIMS:
                    score(k, mrl(q, d), f"MRL{d}")
        result = summarize(names)
    finally:
        OUT = source
    for panel in result.values():
        panel["screen"] = {}
        for head in ("first", "instant", "curve"):
            for group in panel[head].values():
                for item in group["metrics"].values():
                    del item["T80"]
    return result


def threshold(panel, keys):
    for name in panel["evidence"]:
        blocks = []
        rng = np.random.default_rng(20261208)
        for k in keys:
            with (
                np.load(SUPPORT / f"{name}-{k}.npz") as a,
                np.load(SUPPORT / f"8B-{k}.npz") as b,
            ):
                mask = a["new"]
                ids, i = np.unique(a["u"][mask], return_inverse=True)

                def loss(p):
                    x = p[:, mask, 1]
                    return -np.log(np.where(a["y"][mask], x, 1 - x)).mean(0)

                t = 0.05 * loss(a["Off"]) + 0.95 * loss(b["On"]) - loss(a["On"])
                draws = np.vstack(
                    (np.arange(len(ids)), rng.choice(len(ids), (10000, len(ids))))
                )
                n = np.bincount(i)
                blocks.append((np.bincount(i, t) / n, n, draws))
        for mode in ("event", "equal"):
            den = num = 0
            for v, n, draw in blocks:
                w = n if mode == "event" else np.ones(len(n))
                num = num + (v * w)[draw].sum(1)
                den = den + w[draw].sum(1)
            panel["first"][mode]["metrics"][name]["T95"] = ci(num / den)
        f = panel["first"]["event"]["metrics"][name]
        panel["screen"][name] = bool(
            f["R"]
            and f["R"][0] >= 0.95
            and f["S"][0] > 0
            and panel["first"]["equal"]["metrics"][name]["G"][0] > 0
            and all(
                panel[h]["event"]["metrics"][name]["D"][0] <= 0.001
                for h in ("instant", "curve")
            )
        )


def inspect_rows(rows, q):
    for s in rows:
        t, c = s["time"], s["cards"]
        require(len(set(zip(c, s["texts"]))) == len(set(c)), "card text")
        matrices = [similarities(s, q)]
        for d in DIMS:
            matrices.append(
                similarities(dict(s, texts=np.arange(len(c))), mrl(q[s["texts"]], d))
            )
        for row, i in enumerate(np.flatnonzero(s["score"])):
            v = np.flatnonzero(
                s["valid"][i]
                if "valid" in s
                else ((t < t[i]) & (s["families"] != s["families"][i]))
            )
            _, ix, inv = np.unique(c[v[::-1]], return_index=True, return_inverse=True)
            j = v[::-1][ix]
            r = recall(s["pars"], j, t[i] - t[j])[inv[::-1]] if len(j) else np.empty(0)
            new = s["elapsed"][v] == 0
            groups = np.stack([new, ~new])
            x = np.stack([a[row, v] for a in matrices]).astype(float)
            parts, bg = decompose(
                x[0], s["labels"][v].astype(float), r, groups.astype(float)
            )
            geom = np.full((4, 2, 3), np.nan)
            stats = np.zeros((2, 2, 5))
            for g, m in enumerate(groups):
                if not m.any():
                    continue
                a = x[:, m]
                stats[g] = volume(a[0], c[v[m]])
                w = np.exp(16 * (a - a.max(1, keepdims=True)))
                w /= w.sum(1, keepdims=True)
                geom[:, g] = np.column_stack(
                    (a.std(1), 1 / ((w * w).sum(1) * a.shape[1]), w.max(1))
                )
            yield parts, bg, stats, geom, len(j), groups.sum(1)


def diagnose(k):
    rows, z, gate, new, _ = torch.load(SUPPORT / (k + ".pt"), weights_only=False)
    parts, bg, stats, geom, hist, size = map(
        np.array, zip(*inspect_rows(rows, embeddings("8B", k)))
    )
    data = dict(
        parts=parts, bg=bg, stats=stats, geom=geom, hist=hist, size=size, new=new
    )
    for name in ["8B", *[f"MRL{d}" for d in DIMS]]:
        with np.load(SUPPORT / f"{name}-{k}.npz") as a:
            data[name] = a["e"][0]
            y = a["y"]
            data["user"] = a["u"]
    eb = bg.sum(1) / 3
    e = data["8B"]
    np.testing.assert_allclose(parts.mean((1, 2)) + eb, e, atol=1e-12)
    d = gate * e
    for head, col in (("instant", 1), ("curve", 0)):

        def evaluate(t, direction):
            return objective(z[:, :, col] + t * d, direction, y, k == "language")

        off, l0 = evaluate(0, d)
        on, l1 = evaluate(1, d)
        unit = evaluate(1, gate)[1]
        data[head] = np.column_stack(
            (
                abs(d).mean(0),
                on - off,
                l0,
                l1,
                evaluate(0.5, d)[0] - on,
                eb,
                abs(eb),
                unit * eb,
                objective(z[:, :, col] + gate * eb, d, y, k == "language")[0] - off,
                unit,
            )
        )
    np.savez(SUPPORT / f"detail-{k}.npz", **data)
    return data


def strata(a, mask, head):
    from itertools import product

    u = a["user"]
    x = a[head]
    out = []

    def record(label, m, channel):
        if not m.any():
            return
        ids, i = np.unique(u[m], return_inverse=True)
        values = np.column_stack((a["hist"], x[:, :-1], channel))[m]
        counts = np.bincount(i)
        avg = np.array([np.bincount(i, v) / counts for v in values.T])
        out.append(
            dict(
                cell=label,
                n=len(i),
                users=len(ids),
                event=values.mean(0).tolist(),
                equal=avg.mean(1).tolist(),
            )
        )

    focused = a["parts"][:, :, 1:] / 6 * x[:, None, None, -1]
    record("all", mask, focused.sum((1, 2)))
    for g, b in product(range(2), range(2)):
        key = ("new", "review")[g] + str((4, 16)[b])
        m = mask & (a["size"][:, g] > 0)
        rho, ess, v = a["stats"][:, g, b, :3].T
        direction = focused[:, g, b]
        record(key, m, direction)
        for axis, idx in (
            ("K", np.digitize(ess, [2, 4, 8])),
            ("rho", np.digitize(rho, [0.25, 0.5, 0.9], right=True)),
            ("V", np.digitize(v, [0, 1, 4], right=True)),
        ):
            for j in range(4):
                record(f"{key}/{axis}{j}", m & (idx == j), direction)
        for j in range(4):
            h = m & (np.digitize(a["hist"], [16, 64, 256]) == j)
            for label, sel in (("low", v <= 1), ("high", v > 1)):
                record(f"{key}/H{j}/{label}", h & sel, direction)
    return out


def support():
    import resource

    start = time.monotonic()
    torch.set_num_interop_threads(1)
    SUPPORT.mkdir(exist_ok=True)
    result = compression()
    for panel, keys in PANELS.items():
        threshold(result[panel], keys)
    write(SUPPORT / "scores.json", result)
    mid = time.monotonic()
    diagnostics = {}
    for panel, keys in PANELS.items():
        blocks = [diagnose(k) for k in keys]
        a = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
        diagnostics[panel] = {}
        for head in ("first", "instant", "curve"):
            m = a["new"] if head == "first" else ~a["new"]
            geometry = {}
            for j, name in enumerate(["8B", *[f"MRL{d}" for d in DIMS]]):
                x, ref = a[name][m], a["8B"][m]
                geometry[name] = [
                    *np.nanmean(a["geom"][m, j], axis=(0, 1)).tolist(),
                    float(np.corrcoef(x, ref)[0, 1]),
                    float(np.mean(x * ref < 0)),
                ]
            diagnostics[panel][head] = dict(
                geometry=geometry,
                rows=strata(a, m, "instant" if head == "first" else head),
            )
        print(panel, "diagnosed", flush=True)
    write(SUPPORT / "diagnostics.json", diagnostics)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    write(
        SUPPORT / "run.json",
        dict(
            seconds=time.monotonic() - start,
            compression=mid - start,
            cpu=usage.ru_utime + usage.ru_stime,
            rss=usage.ru_maxrss,
            threads=torch.get_num_threads(),
            source=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1:] == ["support"]:
        support()
        sys.exit(0)
    if len(sys.argv) == 1:
        assets()
    else:
        run(sys.argv[1])
