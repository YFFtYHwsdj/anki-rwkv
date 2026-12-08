"""Opt-in SEM02 scheduling and event primitives. Time is measured in days."""

from hashlib import blake2b
import json
import math
import numpy as np


def uniform(user, seed, card, k, kind):
    payload = json.dumps([user, seed, card, k, kind], separators=(",", ":")).encode()
    return (
        int.from_bytes(blake2b(payload, digest_size=8).digest(), "big") >> 11
    ) / 2**53


def crossing(grid, values, target):
    t, p = np.asarray(grid, float), np.asarray(values, float)
    if (
        t.ndim != 1
        or not len(t)
        or t.shape != p.shape
        or not np.all(np.isfinite(t))
        or t[0] <= 0
        or np.any(np.diff(t) <= 0)
        or not np.all((p >= 0) & (p <= 1))
        or not 0 < target < 1
    ):
        raise ValueError("Invalid candidate grid or probabilities")
    rises = int((np.diff(p) > 0).sum())
    hits = np.flatnonzero(p <= target)
    if not len(hits):
        return None, None, rises
    j = hits[0]
    continuous = (
        t[j]
        if not j
        else t[j - 1] + (t[j] - t[j - 1]) * (p[j - 1] - target) / (p[j - 1] - p[j])
    )
    return float(continuous), float(t[j]), rises


def ratings(intervals):
    if len(intervals) != 4:
        raise ValueError("Expected four ratings")
    return np.maximum.accumulate(intervals).tolist()


def simulate(
    days, new_days, flow, answer, schedule, *, skip=frozenset(), cap=None, stock=None
):
    """Run fixed due dates. The cap covers reviews only. Each learning step is an explicit event."""
    due = {}
    counts = {}
    result = dict(
        first=0,
        reviews=0,
        correct=0,
        learning=0,
        relearn=0,
        backlog=0,
        stock=[],
        queue=[],
    )
    for day in range(days):
        if day not in skip:
            ready = sorted((t, c) for c, t in due.items() if t <= day)
            events = [c for _, c in ready[:cap]]
            if day < new_days:
                events.extend(range(day * flow, (day + 1) * flow))
            for j, c in enumerate(events):
                k = counts.get(c, 0)
                t = day + 0.25 + 0.4 * j / max(1, len(events))
                y = answer(c, k, t)
                if k:
                    result["first"] += int(k == 1)
                    result["reviews"] += 1
                    result["correct"] += int(y)
                if not k or not y:
                    result["learning" if not k else "relearn"] += 1
                    t += 1 / 86400
                    y = answer(c, -k - 1, t)
                interval = schedule(c, k, t, y)
                if interval is None:
                    due[c] = math.inf
                elif interval > 0:
                    due[c] = day + math.ceil(interval)
                else:
                    raise ValueError("Nonpositive interval")
                counts[c] = k + 1
        result["backlog"] = sum(t <= day for t in due.values())
        result["queue"].append(result["backlog"])
        if stock and counts:
            result["stock"].append(
                float(np.mean([stock(c, day + 0.9) for c in counts]))
            )
    result["subsequent"] = result["reviews"] - result["first"]
    return result


def retention(dt, s):
    return (1 + (19 / 81) * dt / s) ** -0.5


def update(s, d, p, y, gain):
    return (
        s * (1 + gain * (11 - d) / 10 * (1 - p) ** 0.65) if y else max(0.05, 0.4 * s),
        min(10, max(1, d + 0.8 - 1.1 * y)),
    )


class World:
    """Oracle state uses only its own simulated outcomes and hidden concepts."""

    def __init__(self, name, user, seed, params, concepts):
        if name not in {"O0", "O1", "O2-first", "O2-stable", "O2-interference"}:
            raise ValueError(name)
        self.name, self.user, self.seed = name, user, seed
        self.base, self.initial, self.gain = params
        self.concepts = concepts
        self.cards = {}

    def transfer(self, c, t):
        if not self.name.startswith("O2"):
            return 0.0
        return math.tanh(
            sum(
                math.exp(-(t - last) / 10) * y
                for j, (last, s, d, y) in self.cards.items()
                if j != c and self.concepts[j] == self.concepts[c]
            )
            / 3
        )

    def stock(self, c, t):
        if c not in self.cards:
            sign = -1 if self.name == "O2-interference" else 1
            return min(0.99, max(0.01, self.base + sign * 0.2 * self.transfer(c, t)))
        last, s, d, y = self.cards[c]
        if t < last:
            raise ValueError("Time reversal")
        if self.name == "O0":
            return 0.9 ** ((t - last) / s)
        if self.name == "O2-interference":
            s *= math.exp(-self.transfer(c, t))
        return retention(t - last, s)

    def observe(self, c, t, y):
        if c in self.cards:
            _, s, d, _ = self.cards[c]
            if self.name == "O0":
                s = s * 1.8 if y else max(0.1, s * 0.5)
            else:
                s, d = update(s, d, self.stock(c, t), y, self.gain)
        else:
            s, d = self.initial * (1 if y else 0.35), 5 if y else 7
        if self.name == "O2-stable":
            s *= 1 + 0.4 * self.transfer(c, t)
        self.cards[c] = (t, s, d, y)

    def answer(self, c, k, t):
        y = int(uniform(self.user, self.seed, c, k, "answer") < self.stock(c, t))
        self.observe(c, t, y)
        return y


def calibrate():
    """Fit the independent model exclusively on KARL fold 2 training histories."""
    from scipy.optimize import minimize
    from scripts.experiment_provenance import process_provenance
    from . import KARL, PILOT

    source = process_provenance()
    users = json.loads((KARL / "prepare.json").read_text())["2tr"]["users"]
    histories = {}
    with np.load(KARL / "2tr.npz") as data:
        for u in range(len(users)):
            c, t, y = (data[f"{u}.{key}"] for key in ("cards", "elapsed", "labels"))
            for j, dt, label in zip(c, t, y, strict=True):
                histories.setdefault((u, int(j)), []).append(
                    (float(dt) / 86400, int(label))
                )
    first = [a[0][1] for a in histories.values()]

    def loss(params):
        initial, gain = params
        value = 0.0
        for a in histories.values():
            s, d = (initial, 5) if a[0][1] else (0.35 * initial, 7)
            for dt, y in a[1:]:
                p = retention(dt, s)
                value -= math.log(max(1e-12, p if y else 1 - p))
                s, d = update(s, d, p, y, gain)
        return value

    fit = minimize(
        loss, [1.0, 3.0], bounds=[(0.01, 100), (0.01, 10000)], method="Nelder-Mead"
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    record = dict(
        source=source,
        split="2tr",
        users=len(users),
        cards=len(first),
        events=sum(map(len, histories.values())),
        params=[float(np.mean(first)), *fit.x.tolist()],
        repeat_nll=fit.fun,
    )
    (PILOT / "sem02-closed-loop/o1.json").write_text(json.dumps(record, indent=2))
    print(record["params"], record["repeat_nll"])


def compare(on, control, target=None):
    """Resample users jointly, recomputing both crossings in every draw."""
    if on.shape != control.shape or on.ndim != 3 or on.shape[-1] != 4:
        raise ValueError("Expected paired user/threshold/metric arrays")
    n, m, _ = on.shape
    if (
        not n
        or (target is None and m != 1)
        or any(
            not np.isfinite(x).all() or (x[:, :, 0] <= 0).any() for x in (on, control)
        )
    ):
        raise ValueError("Undefined review rate or invalid fixed-threshold input")
    weights = (
        np.vstack(
            [
                np.ones(n),
                np.random.default_rng(3202).multinomial(n, np.full(n, 1 / n), 10000),
            ]
        )
        / n
    )
    result = {}
    for mode in ("equal", "pooled"):
        estimates = []
        for data in (on, control):
            totals = np.einsum("bu,utm->btm", weights, data)
            rates = (
                totals[:, :, 1] / totals[:, :, 0]
                if mode == "pooled"
                else np.einsum("bu,ut->bt", weights, data[:, :, 1] / data[:, :, 0])
            )
            if target is None:
                mix = np.ones((len(weights), 1))
            else:
                hits = (
                    (rates[:, :-1] <= target)
                    & (rates[:, 1:] >= target)
                    & (rates[:, 1:] > rates[:, :-1])
                )
                j = hits.argmax(1)
                row = np.arange(len(weights))
                lo, hi = rates[row, j], rates[row, j + 1]
                f = np.divide(
                    target - lo, hi - lo, out=np.zeros_like(lo), where=hi > lo
                )
                mix = np.zeros_like(rates)
                mix[row, j] = 1 - f
                mix[row, j + 1] = f
                mix[~hits.any(1)] = np.nan
            estimates.append(
                (
                    mix,
                    np.einsum("bt,btm->bm", mix, totals),
                    np.einsum("bt,bt->b", mix, rates),
                )
            )
        (ma, a, ra), (mb, b, rb) = estimates
        if not np.isfinite(ra[0] + rb[0]):
            result[mode] = None
            continue
        saving = 1 - a[:, 0] / b[:, 0]
        if mode == "equal":
            na = np.einsum("bt,ut->bu", ma, on[:, :, 0])
            nb = np.einsum("bt,ut->bu", mb, control[:, :, 0])
            saving = 1 - (weights * (na / nb)).sum(1)
        effects = np.column_stack(
            [saving, ra - rb, a[:, 2] - b[:, 2], a[:, 3] - b[:, 3]]
        )
        valid = np.isfinite(effects[1:]).all(1)
        ci = (
            np.quantile(effects[1:][valid], [0.025, 0.975], axis=0)
            if valid.any()
            else None
        )
        result[mode] = dict(
            saving=float(saving[0]),
            effects=effects[0].tolist(),
            ci=ci.tolist() if ci is not None else None,
            covered=int(valid.sum()),
            **{
                "pass": bool(
                    valid.all()
                    and saving[0] >= 0.02
                    and ci[0, 0] > 0
                    and min(ci[0, 1:3]) >= -0.005
                    and ci[1, 3] <= 0
                )
            },
        )
    return result


def evidence(sim, y, new, recalls, key):
    """Evaluate AD31 QA for a grid using one permutation per search."""
    if not len(y):
        return np.zeros(len(recalls))
    sim = np.array(sim, dtype=float, copy=True)
    masks = np.stack([new, ~new])
    if key is not None:
        rng = np.random.default_rng(key)
        for mask in masks:
            sim[mask] = rng.permutation(sim[mask])
    w = masks / masks.sum(1, keepdims=True).clip(1)
    kernels = [64 * w * (sim - (w * sim).sum(1, keepdims=True))]
    for beta in (4, 16):
        v = masks * np.exp(beta * (sim - 1))
        kernels.append(4 * v / v.sum(1, keepdims=True).clip(1e-30))
    centered = y - (w * y).sum(1, keepdims=True)
    qa = np.einsum("kgj,gj,tj->tkg", np.stack(kernels), centered, recalls)
    qa[:, 0] = np.arcsinh(qa[:, 0])
    return qa.astype("f").astype(float).mean((1, 2))


def choose(policy, arm, raw, shifts, target, first, initial):
    from scipy.special import expit, logit

    if policy not in ("A", "B", "C") or arm not in ("Base", "Off", "Perm", "On"):
        raise ValueError("Unknown policy or arm")
    grid = np.arange(1, raw.shape[1] + 1)
    base = raw.mean(0)
    delta = np.zeros_like(raw)
    if arm in ("On", "Perm"):
        if policy == "B":
            delta[:] = shifts
        elif policy == "C" and first:
            delta[:] = initial
    curve = expit(logit(raw) + delta).mean(0) if delta.any() else base
    cont, days, rises = crossing(grid, curve, target)
    raw_cont, raw_days, _ = crossing(grid, base, target)
    j = int(raw_days or len(grid)) - 1
    return dict(
        days=days,
        continuous=cont,
        rises=rises,
        delta=float(delta[:, j].mean()),
        probability=float(curve[j] - base[j]),
        raw_days=raw_days,
        raw_continuous=raw_cont,
    )


class Scheduler:
    """One isolated trajectory. The first model is the frozen Release."""

    def __init__(
        self,
        models,
        arm,
        policy,
        target,
        similarity,
        families,
        user,
        seed,
        *,
        batch_grid=True,
        anchored=True,
    ):
        self.models = models
        self.arm, self.policy, self.target = arm, policy, target
        self.sim, self.family = similarity, np.array(families)
        self.user, self.seed = user, seed
        self.batch_grid = batch_grid
        self.anchored = anchored
        self.anchor = [None] * len(models)
        self.pending = []
        self.rows = []
        self.states = [None] * len(models)
        self.latest = {}
        self.first = {}
        self.initial = {}
        self.trace = []
        self.params = {}

    def inputs(self, c, t, y=0):
        import torch
        from . import ad50

        row = (round(t * 86400000), c, 3 if y else 1, c, "")
        f = ad50.features([*self.rows, row])[-1]
        dt = (
            0
            if c not in self.latest
            else (row[0] - self.rows[self.latest[c]][0]) / 1000
        )
        h = np.zeros(42, "f")
        valid = self.visible(c)
        if len(valid):
            prior = self.latest.get(c, len(self.rows))
            new = np.array([self.rows[j][1] for j in valid])
            first = np.array([self.first_index(int(k)) for k in new]) == valid
            labels = np.array([self.rows[j][2] > 1 for j in valid])
            for j, mask in enumerate([valid >= 0, valid < prior, valid > prior]):
                for g, group in enumerate([first, ~first]):
                    sel = mask & group
                    k = 4 * j + 2 * g
                    h[k] = np.log1p(sel.sum()) / 4
                    h[k + 1] = labels[sel].mean() if sel.any() else 0.0
        return row, (
            torch.from_numpy(f[None, None]),
            torch.tensor([[c]]),
            torch.tensor([[dt]], dtype=torch.float32),
            torch.from_numpy(h[None, None]),
        )

    def first_index(self, c):
        return self.first[c]

    def visible(self, c):
        return np.array(
            [i for i, r in enumerate(self.rows) if self.family[r[1]] != self.family[c]],
            dtype=int,
        )

    def probability(self, c, t):
        from .sem02 import query

        _, args = self.inputs(c, t)
        return float(query(self.models[0][0], self.states[0], args)[0, 0, 1])

    def semantic(self, c, times, k):
        v = self.visible(c)
        if not len(v):
            return np.zeros(len(times))
        cards = np.array([self.rows[j][1] for j in v])
        unique, inv = np.unique(cards, return_inverse=True)
        w, s, d = (np.stack([self.params[j][0][i] for j in unique]) for i in range(3))
        dt = times[:, None] * 86400 - np.array(
            [self.rows[self.latest[j]][0] / 1000 for j in unique]
        )
        r = (w * np.exp(-d * np.log1p(dt[:, :, None] / s))).sum(2)
        y = np.array([self.rows[j][2] > 1 for j in v], float)
        new = np.array([self.first_index(int(j)) for j in cards]) == v
        key = (
            int(uniform(self.user, self.seed, c, k, "perm") * 2**53)
            if self.arm == "Perm"
            else None
        )
        return evidence(self.sim[c, cards], y, new, r[:, inv], key)

    def observe(self, c, t, y):
        from .association import curves, scaled
        from scipy.special import logit
        import torch

        if self.rows and round(t * 86400000) <= self.rows[-1][0]:
            raise ValueError("Expected a strictly later event")
        row, args = self.inputs(c, t, y)
        self.pending.append(args)
        current = (
            tuple(torch.cat(v, 1) for v in zip(*self.pending, strict=True))
            if self.anchored
            else args
        )
        pars = []
        shifts = []
        with torch.inference_mode():
            for j, (model, bias) in enumerate(self.models):
                p, state = model(
                    *current, self.anchor[j] if self.anchored else self.states[j]
                )
                self.states[j] = state
                pars.append(
                    tuple(
                        a[0] for a in curves(model, state.curve[0, c : c + 1].numpy())
                    )
                )
                if c not in self.latest and j:
                    shifts.append(scaled(logit(float(p[0, -1, 1])) + bias))
        if c not in self.latest:
            self.initial[c] = (
                np.array(shifts or [0.0])[:, None]
                * self.semantic(c, np.array([t]), 0)[0]
            )
        if len(self.pending) == 64 or not self.anchored:
            self.pending.clear()
            self.anchor = self.states.copy()
        self.params[c] = pars
        self.first.setdefault(c, len(self.rows))
        self.latest[c] = len(self.rows)
        self.rows.append(row)

    def grid_inputs(self, c, times):
        """Reuse candidate-invariant features across distinct future days."""
        from .ad50 import _phase, _elapsed

        origin = self.rows[0][0] // 86400000
        prev = self.rows[-1][0] // 86400000
        if any(round(t * 86400000) // 86400000 <= prev for t in times):
            raise ValueError("Candidate grid must start on a later day")
        args = [
            v.repeat(len(times), 1, *([1] * (v.ndim - 2)))
            for v in self.inputs(c, times[0])[1]
        ]
        first = self.rows[self.first_index(c)][0]
        last = self.rows[self.latest[c]][0]
        for j, t in enumerate(times):
            ms = round(t * 86400000)
            day = ms // 86400000
            dt = ms // 1000 - last // 1000
            age = ms // 1000 - first // 1000 - 1
            f = args[0][j, 0].numpy()
            f[:8] = (
                (_elapsed(day - last // 86400000) - 1.51) / 1.62,
                (_elapsed(day - first // 86400000 - 1) - 2.14) / 2.25,
                (_elapsed(dt) - 9.96) / 5.21,
                *_phase(dt, 86400),
                (_elapsed(age) - 10.86) / 5.80,
                *_phase(age, 86400),
            )
            f[16:18] = (
                math.log(math.log(math.e + day - prev)),
                ((day - origin) % 7 - 3) / 3,
            )
            for i, period in enumerate((3, 7, 30, 100, 365, 3650, 36500)):
                f[64 + 4 * i : 66 + 4 * i] = _phase(day - origin, period)
            args[2][j, 0] = (ms - last) / 1000
        return args

    def gates(self, c, times):
        from .sem02 import query

        model = self.models[0][0]
        state = self.states[0]
        if not self.batch_grid:
            candidates = [self.inputs(c, t)[1] for t in times]
            p = np.array(
                [query(model, state, args)[0, 0, 1] for args in candidates], float
            )
        else:
            from .text_long_model import ReplayState, LayerState

            n = len(times)

            def expand(x, index):
                return (
                    None
                    if x is None
                    else x[:, index : index + 1].expand(n, -1, *x.shape[2:])
                )

            layers = []
            for stream, layer in zip(state.streams, state.layers, strict=True):
                ix = c if stream in (0, 2) else 0
                layers.append(
                    LayerState(
                        *(
                            expand(x, ix)
                            for x in (layer.matrix, layer.shift, layer.channel_shift)
                        )
                    )
                )
            seen = np.ones((n, 1), bool)
            compact = ReplayState(
                tuple(layers), expand(state.curve, c), seen, seen, state.streams
            )
            args = self.grid_inputs(c, times)
            args[1].zero_()
            p = query(model, compact, args)[:, 0, 1].astype(float)
        return 4 * p * (1 - p)

    def schedule(self, c, k, t, y):
        from scipy.special import expit, logit

        grid = np.arange(1, 91)
        model = self.models[0][0]
        eps = model.c["prob_clamp"]
        raw = []
        for w, s, d in (
            self.params[c][:1]
            if self.arm == "Base"
            else self.params[c][1:] or self.params[c][:1]
        ):
            r = (w * np.exp(-d * np.log1p(grid[:, None] * 86400 / s))).sum(1)
            raw.append(expit(logit(eps + (1 - 2 * eps) * r) + eps))
        shift = 0
        if self.policy == "B" and self.arm in ("On", "Perm"):
            shift = self.gates(c, t + grid) * self.semantic(c, t + grid, k)
        result = choose(
            self.policy,
            self.arm,
            np.array(raw),
            shift,
            self.target,
            k == 0,
            self.initial[c],
        )
        self.trace.append(result)
        return result["days"]


def benchmark(*, full=False):
    """Paired CPU cost probe. Synthetic student, development text, no panel outcomes."""
    import torch
    from time import monotonic
    from scripts.experiment_provenance import process_provenance
    from . import PILOT, FOLDS, SEEDS, batches
    from .text_long_model import LongTextRWKV
    from .sem02 import OUT

    torch.set_num_threads(1)
    result = dict(source=process_provenance(), runs=[])
    start = monotonic()
    models = [(LongTextRWKV(42).eval(), 0.0)]
    for f in FOLDS:
        for seed in SEEDS:
            ck = torch.load(
                PILOT / "ad46" / f"R50_{f}_{seed}.pt",
                weights_only=True,
                map_location="cpu",
            )
            m = batches.init_model(seed).eval()
            m.load_state_dict(ck["model"])
            models.append((m, float(ck["bias"])))
    q = np.load(PILOT / "txt07/qwen.npy", mmap_mode="r")[:120]
    sim = (torch.from_numpy(q.copy()) @ torch.from_numpy(q.copy()).T).numpy()
    params = json.loads((OUT / "o1.json").read_text())["params"]
    result.update(setup=monotonic() - start, params=params)
    baseline = None
    variants = (
        [(True, True)]
        if full
        else [(True, True), (False, True), (True, False), (True, True)]
    )
    for batch, anchored in variants:
        policy = Scheduler(
            models,
            "On",
            "B",
            0.9,
            sim,
            range(120),
            "dev",
            0,
            batch_grid=batch,
            anchored=anchored,
        )
        world = World("O1", "dev", 0, params, range(120))
        timing = [0.0, 0.0]

        def answer(c, k, t):
            t0 = monotonic()
            y = world.answer(c, k, t)
            policy.observe(c, t, y)
            timing[0] += monotonic() - t0
            return y

        def schedule(*args):
            t0 = monotonic()
            days = policy.schedule(*args)
            timing[1] += monotonic() - t0
            return days

        start = monotonic()
        r = simulate(
            90 if full else 6, 60 if full else 4, 2, answer, schedule, stock=world.stock
        )
        elapsed = monotonic() - start
        history = [(c, g, t) for t, c, g, _, _ in policy.rows]
        decisions = [a["days"] for a in policy.trace]
        if baseline is None:
            baseline = (history, decisions)
        row = dict(
            batch=batch,
            anchored=anchored,
            elapsed=elapsed,
            commit=timing[0],
            search=timing[1],
            events=len(history),
            searches=len(decisions),
            events_per_second=len(history) / elapsed,
            identical=None if full else (history, decisions) == baseline,
            decisions=decisions,
            metrics=r,
        )
        result["runs"].append(row)
        print(
            {k: v for k, v in row.items() if k not in ("decisions", "metrics")},
            flush=True,
        )
        (OUT / ("cost90.json" if full else "throughput.json")).write_text(
            json.dumps(result, indent=2)
        )
        assert full or row["identical"]
