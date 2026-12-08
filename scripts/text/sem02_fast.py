"""SEM02-Fast-01. Run as a module with a fresh output directory."""

# Start the watchdog before importing the numerical runtime.
# ruff: noqa: E402
from time import monotonic

START = monotonic()
import json
import os
import sys
import math
from pathlib import Path
from hashlib import sha256
import subprocess
import signal


def supervise(dest):
    dest.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "scripts.text.sem02_fast",
            "--child",
            str(dest),
            str(START),
        ],
        env=env,
        start_new_session=True,
    )
    try:
        code = p.wait(timeout=max(0, 594 - (monotonic() - START)))
    except BaseException:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        code = 124
    (dest / "wall.json").write_text(
        json.dumps(dict(seconds=monotonic() - START, exit_code=code))
    )
    raise SystemExit(code)


if __name__ == "__main__" and len(sys.argv) == 2:
    supervise(Path(sys.argv[1]))

import numpy as np
import torch
from scipy.special import expit, logit
from . import PILOT, batches
from .ad50 import _elapsed, _phase
from .association import curves
from .sem02_loop import World, uniform, evidence, compare, simulate
from .text_long_model import LongTextRWKV, ReplayState, LayerState

DAY = 86400000
ARMS = ("Base", "Off", "B-On", "C-On", "C-Wrong")
WEIGHT = PILOT / "ad46/R50_3_2042.pt"
ROOT = PILOT / "sem02-closed-loop"
BAND = 1e-5


def interval(p, r):
    hits = np.flatnonzero(p <= r)
    return int(hits[0] + 1) if len(hits) else len(p) + 1


def needed(p, e, r):
    other = expit(logit(p) + e)
    return (np.minimum(p, other) <= r + BAND) & (np.maximum(p, other) >= r - BAND)


def first_shift(arm, y, k, delta):
    return (
        delta
        if k == 0 and (arm == "C-On" or (arm in ("C-Wrong", "C-Perm") and not y))
        else 0.0
    )


class History:
    """Incremental AD50 inputs and family-excluded behavior. Queries are read-only."""

    def __init__(self, families):
        self.family = np.asarray(families)
        rng = np.random.default_rng(0)
        self.shared = rng.integers(4, size=16) - 1.5
        self.codes = rng.integers(4, size=(len(families), 24)) - 1.5
        self.origin = None
        self.day = self.new = self.reviews = 0
        self.initial = {}
        self.last = {}
        self.total = np.zeros(4, int)
        self.by_family = {}
        self.events = []
        self.snap = {}

    def input(self, c, ms, y):
        sec = ms // 1000
        day = sec // 86400 - (self.origin if self.origin is not None else sec // 86400)
        new = self.new if day == self.day else 0
        rev = self.reviews if day == self.day else 0
        if c in self.last:
            fd, fs, ld, last, j, n, idx = self.last[c]
            days, seconds = day - ld, sec - last // 1000
            dn, dr = len(self.last) - n, len(self.events) - j - 1
            dt = (ms - last) / 1000
        else:
            fd, fs = day, sec
            days = seconds = -1
            dn = dr = dt = 0
            new += 1
            idx = len(self.last)
        age = sec - fs - 1
        f = np.zeros(92, "f")
        f[:8] = (
            (_elapsed(days) - 1.51) / 1.62,
            (_elapsed(day - fd - 1) - 2.14) / 2.25,
            (_elapsed(seconds) - 9.96) / 5.21,
            *_phase(seconds, 86400),
            (_elapsed(age) - 10.86) / 5.8,
            *_phase(age, 86400),
        )
        f[9 + 2 * y] = 1
        f[13:16] = 1
        f[16:22] = (
            math.log(math.log(math.e + day - self.day)),
            (day % 7 - 3) / 3,
            (math.log(3 + dn) - 2.945) / 2.011,
            (math.log(3 + dr) - 4.64) / 2.59,
            (math.log(3 + new) - 2.55) / 1.41,
            (math.log(3 + rev) - 4.59) / 1.30,
        )
        f[24:48], f[48:64] = self.codes[idx], self.shared
        for j, period in enumerate((3, 7, 30, 100, 365, 3650, 36500)):
            f[64 + 4 * j : 68 + 4 * j] = (*_phase(day, period), *_phase(fd, period))
        total = self.total - self.by_family.get(self.family[c], 0)
        before = self.snap.get(c, total)
        b = np.zeros(42, "f")
        for i, (a, u, n, v) in enumerate((total, before, total - before)):
            b[4 * i : 4 * i + 4] = (
                math.log1p(a) / 4,
                u / max(a, 1),
                math.log1p(n) / 4,
                v / max(n, 1),
            )
        return f, b, dt

    def commit(self, c, ms, y):
        if self.events and ms <= self.events[-1][1]:
            raise ValueError("Time reversal")
        sec = ms // 1000
        if self.origin is None:
            self.origin = sec // 86400
        day = sec // 86400 - self.origin
        if self.day != day:
            self.new = self.reviews = 0
        self.day = day
        fresh = c not in self.last
        self.new += fresh
        self.reviews += 1
        self.initial.setdefault(c, y)
        fd, fs, *_, idx = self.last.get(c, (day, sec, len(self.last)))
        self.last[c] = (fd, fs, day, ms, len(self.events), len(self.last) + fresh, idx)
        values = self.by_family.setdefault(self.family[c], np.zeros(4, int))
        self.snap[c] = self.total - values
        j = 0 if fresh else 2
        for a in (values, self.total):
            a[j] += 1
            a[j + 1] += y
        self.events.append((c, ms, y, fresh))


def models():
    torch.set_num_threads(1)
    release = LongTextRWKV(42).eval()
    r50 = batches.init_model(2042).eval()
    ck = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    r50.load_state_dict(ck["model"])
    return (
        (release, r50),
        float(ck["bias"]),
        json.loads((ROOT / "o1.json").read_text())["params"],
    )


def similarity(q):
    x = torch.from_numpy(q.copy())
    return (x @ x.T).numpy()


def development(index=0):
    q = np.load(PILOT / "txt07/qwen.npy", mmap_mode="r")
    offset = index * 140
    warm = [
        (120 + i, i * 10000, int(uniform("warm", index, i, 0, "dev") < 0.58))
        for i in range(20)
    ]
    return similarity(q[offset : offset + 140]), np.arange(140), warm


def panel():
    users = torch.load(PILOT / "ad39/seq.pt", weights_only=False)
    locked = json.loads((ROOT / "decks-locked.json").read_text())["ad49"]
    q = np.concatenate([np.load(PILOT / p / "qwen.npy") for p in ("txt07", "ad39")])
    family = {
        int(t): int(f)
        for s in users
        for t, f in zip(s["texts"], s["families"], strict=True)
    }
    result = {}
    for s, row in zip(users, locked, strict=True):
        prefix = list(map(int, s["texts"][:20]))
        prior = list(dict.fromkeys(prefix))
        ids = row["cards"] + prior
        assert len(set(ids)) == len(ids) == 120 + len(prior)
        warm = [
            (120 + prior.index(c), round(float(t) * 1000), int(y))
            for c, t, y in zip(prefix, s["time"][:20], s["labels"][:20], strict=True)
        ]
        result[int(s["user"])] = (
            similarity(q[ids]),
            np.array([family[i] for i in ids]),
            warm,
        )
    assert len(result) == 46
    return result


class Lane:
    def __init__(self, job, data, params, days):
        self.u, self.seed, self.arm, self.r = job
        self.sim, family, self.warm = data
        self.h = History(family)
        self.world = World("O1", self.u, self.seed, params, None)
        self.days = days
        self.base = (self.warm[-1][1] // DAY + 1) * DAY
        self.par = np.zeros((len(family), 3, 3))
        self.delta = {}
        self.due = {}
        self.stats = dict(
            user=self.u,
            seed=self.seed,
            arm=self.arm,
            target=self.r,
            events=0,
            reviews=0,
            correct=0,
            learning=0,
            relearn=0,
            first=0,
            first_correct=0,
            first_wrong=0,
            wrong_reviews=0,
            wrong_correct=0,
            wrong_first_correct=0,
            wrong_first=0,
            backlog=0,
            stock=[],
            candidates=0,
            queried=0,
            guards=0,
            changes=[0, 0, 0],
            decisions=[0, 0, 0],
            absolute_shift=[0.0, 0.0, 0.0],
            absolute_dp=[0.0, 0.0, 0.0],
            up=[0, 0, 0],
            down=[0, 0, 0],
        )
        self.digest = sha256()
        self.decisions = []
        self.stream = self.run()

    def run(self):
        for c, ms, y in self.warm:
            yield c, ms, y, -1, False
        s = self.stats
        count = [0] * 120
        for day in range(self.days):
            ready = sorted((d, c) for c, d in self.due.items() if d <= day)
            events = [c for _, c in ready]
            if day < 60:
                events.extend([2 * day, 2 * day + 1])
            for j, c in enumerate(events):
                k = count[c]
                ms = self.base + day * DAY + round(DAY * (0.25 + 0.4 * j / len(events)))
                y = self.world.answer(c, k, (ms - self.base) / DAY)
                if k:
                    wrong = 1 - self.h.initial[c]
                    s["reviews"] += 1
                    s["correct"] += y
                    s["wrong_reviews"] += wrong
                    s["wrong_correct"] += wrong * y
                    if k == 1:
                        s["first"] += 1
                        s["first_correct"] += y
                        s["wrong_first"] += wrong
                        s["wrong_first_correct"] += wrong * y
                else:
                    s["first_wrong"] += 1 - y
                extra = k == 0 or not y
                yield c, ms, y, k, not extra
                if extra:
                    s["learning" if not k else "relearn"] += 1
                    ms += 1000
                    y = self.world.answer(c, -k - 1, (ms - self.base) / DAY)
                    yield c, ms, y, k, True
                self.due[c] = day + self.decisions[-1]
                count[c] += 1
            s["backlog"] += sum(d <= day for d in self.due.values())
            s["stock"].append(
                sum(self.world.stock(c, day + 0.9) for c in self.due) / len(self.due)
            )
        s["digest"] = self.digest.hexdigest()
        s["endpoint"] = s["stock"][-1]
        s["mean_stock"] = float(np.mean(s["stock"]))

    def semantic(self, c, times, k):
        h = self.h
        rows = np.asarray(h.events, dtype=np.int64)
        if not len(rows):
            return np.zeros(len(times))
        rows = rows[h.family[rows[:, 0]] != h.family[c]]
        if not len(rows):
            return np.zeros(len(times))
        ids, inv = np.unique(rows[:, 0], return_inverse=True)
        w, s, d = self.par[ids].transpose(1, 0, 2)
        dt = (times[:, None] - np.array([h.last[j][3] for j in ids])) / 1000
        recall = (w * np.exp(-d * np.log1p(dt[:, :, None] / s))).sum(2)
        key = (
            int(uniform(self.u, self.seed, c, k, "perm") * 2**53)
            if self.arm.endswith("Perm")
            else None
        )
        return evidence(
            self.sim[c, rows[:, 0]],
            rows[:, 2].astype(float),
            rows[:, 3].astype(bool),
            recall[:, inv],
            key,
        )

    def record(self, c, k, n, raw, shift, dp):
        s = self.stats
        indexes = [int(k != 0)]
        if not k and not self.h.initial[c]:
            indexes.append(2)
        for j in indexes:
            s["decisions"][j] += 1
            s["changes"][j] += int(n != raw)
            s["up"][j] += int(n > raw)
            s["down"][j] += int(n < raw)
            s["absolute_shift"][j] += abs(float(shift))
            s["absolute_dp"][j] += abs(float(dp))
        self.decisions.append(n)
        self.digest.update(bytes([n]))


def pack(items):
    x, b, t, c = zip(*items)
    return (
        torch.from_numpy(np.stack(x)[:, None]),
        torch.tensor(c, dtype=torch.long)[:, None],
        torch.tensor(t, dtype=torch.float32)[:, None],
        torch.from_numpy(np.stack(b)[:, None]),
    )


def gates(model, state, requests):
    """Gather only the requested card and shared streams. No candidate is committed."""
    if not requests:
        return np.empty(0)
    i = torch.tensor([a[0] for a in requests])
    c = torch.tensor([a[1] for a in requests])
    layers = []
    for stream, layer in zip(state.streams, state.layers, strict=True):
        ix = c if stream in (0, 2) else 0
        layers.append(
            LayerState(
                *(
                    None if x is None else x[i, ix][:, None]
                    for x in (layer.matrix, layer.shift, layer.channel_shift)
                )
            )
        )
    seen = np.ones((len(i), 1), bool)
    compact = ReplayState(
        tuple(layers), state.curve[i, c][:, None], seen, seen, state.streams
    )
    args = pack([(*lane.h.input(card, time, 0), 0) for _, card, time, lane in requests])
    p = model(*args, compact)[0][:, 0, 1].numpy().astype(float)
    return 4 * p * (1 - p)


def raw_curve(par, model):
    w, s, d = par
    eps = model.c["prob_clamp"]
    r = (w * np.exp(-d * np.log1p(np.arange(1, 91)[:, None] * 86400 / s))).sum(1)
    return expit(logit(eps + (1 - 2 * eps) * r) + eps)


def reference(lane, models, c, k):
    """Reconstruct only the committed history for a guard-band decision."""
    ms = lane.h.events[-1][1]
    other = Lane(
        (lane.u, lane.seed, lane.arm, lane.r),
        (lane.sim, lane.h.family, lane.warm),
        models[2],
        0,
    )
    inputs = []
    for j, t, y, _ in lane.h.events:
        inputs.append((*other.h.input(j, t, y), j))
        other.h.commit(j, t, y)
    args = tuple(v.transpose(0, 1) for v in pack(inputs))
    model_list, bias, _ = models
    results = []
    for m in model_list:
        state = None
        ps = []
        for idx in range(0, len(inputs), 64):
            p, state = m(*(v[:, idx : idx + 64] for v in args), state)
            ps.append(p)
        params = np.stack(curves(m, state.curve[0].numpy()), 1)
        results.append((state, torch.cat(ps, 1), params))
    rel, _, par = results[0]
    other.par[: len(par)] = par
    raw = raw_curve(results[int(lane.arm != "Base")][2][c], model_list[0])
    if lane.arm.startswith("B-"):
        times = ms + np.arange(1, 91) * DAY
        shift = other.semantic(c, times, k) * gates(
            model_list[0], rel, [(0, c, t, other) for t in times]
        )
    elif lane.arm.startswith("C-") and k == 0:
        j = next(i for i, row in enumerate(lane.h.events) if row[0] == c)
        h = History(lane.h.family)
        for a, t, y, _ in lane.h.events[:j]:
            h.commit(a, t, y)
        other.h = h
        if j:
            st = None
            for i in range(0, j, 64):
                _, st = model_list[0](*(v[:, i : min(i + 64, j)] for v in args), st)
            par = np.stack(curves(model_list[0], st.curve[0].numpy()), 1)
            other.par[: len(par)] = par
        p = expit(logit(float(results[1][1][0, j, 1])) + bias)
        delta = (
            4 * p * (1 - p) * other.semantic(c, np.array([lane.h.events[j][1]]), 0)[0]
        )
        shift = first_shift(lane.arm, lane.h.initial[c], k, delta)
    else:
        shift = 0.0
    # Use the same reference arithmetic for both diagnostic endpoints.
    z = logit(raw)
    return expit(z), expit(z + shift)


@torch.inference_mode()
def group(
    bundle,
    data,
    jobs,
    days=90,
    *,
    anchored=False,
    exhaustive=False,
    deadline=math.inf,
    probe=None,
):
    model_list, bias, params = bundle
    lanes = [Lane(job, data[job[0]], params, days) for job in jobs]
    states = [None, None]
    anchor = [None, None]
    pending = []
    pad = (np.zeros(92, "f"), np.zeros(42, "f"), 0.0, -1)
    while True:
        if monotonic() > deadline:
            raise TimeoutError
        events = [next(a.stream, None) for a in lanes]
        if not any(events):
            break
        args = pack(
            [
                (*a.h.input(*ev[:3]), ev[0]) if ev else pad
                for a, ev in zip(lanes, events)
            ]
        )
        if anchored:
            pending.append(args)
            args = tuple(torch.cat(v, 1) for v in zip(*pending))
        cards = args[1][:, -1].clamp_min(0)
        ps = []
        pars = []
        for idx, m in enumerate(model_list):
            p, st = m(*args, anchor[idx] if anchored else states[idx])
            states[idx] = st
            ps.append(p[:, -1, :2].numpy())
            pars.append(
                np.stack(
                    curves(m, st.curve[torch.arange(len(cards)), cards].numpy()), 1
                )
            )
        if len(pending) == 64:
            anchor = states.copy()
            pending.clear()
        requests = []
        searches = []
        for i, (a, ev) in enumerate(zip(lanes, events)):
            if not ev:
                continue
            c, ms, y, k, schedule = ev
            if k == 0 and c not in a.h.initial and a.arm.startswith("C-"):
                z = expit(logit(float(ps[1][i, 1])) + bias)
                a.delta[c] = 4 * z * (1 - z) * a.semantic(c, np.array([ms]), 0)[0]
            a.h.commit(c, ms, y)
            a.par[c] = pars[0][i]
            if k < 0:
                continue
            a.stats["events"] += 1
            a.digest.update(f"{c},{ms},{y},{k};".encode())
            if not schedule:
                continue
            raw = raw_curve(pars[int(a.arm != "Base")][i], model_list[0])
            j = interval(raw, a.r)
            offset = len(requests)
            if a.arm.startswith("B-"):
                times = ms + np.arange(1, 91) * DAY
                e = a.semantic(c, times, k)
                mask = needed(raw, e, a.r)
                mask[min(j, 90) - 1] = True
                if exhaustive:
                    mask[:] = True
                a.stats["candidates"] += 90
                a.stats["queried"] += int(mask.sum())
                requests.extend((i, c, t, a) for t in times[mask])
            else:
                e = first_shift(a.arm, a.h.initial[c], k, a.delta.get(c, 0.0))
                mask = None
            searches.append((a, c, k, raw, j, e, offset, len(requests), mask))
        factors = gates(model_list[0], states[0], requests)
        for a, c, k, raw, j, e, start, end, mask in searches:
            if mask is not None:
                delta = 0.5 * e
                delta[mask] = e[mask] * factors[start:end]
            else:
                delta = e
            p = expit(logit(raw) + delta) if mask is not None or delta else raw
            if probe is not None:
                probe.append(p.copy())
            if np.any(abs(p[: interval(p, a.r)] - a.r) < BAND):
                a.stats["guards"] += 1
                raw, p = reference(a, bundle, c, k)
                j = interval(raw, a.r)
            n = interval(p, a.r)
            ix = min(j, 90) - 1
            a.record(c, k, n, j, logit(p[ix]) - logit(raw[ix]), p[ix] - raw[ix])
    return [a.stats for a in lanes]


def gate(bundle, days=14):
    data = {0: development()}
    jobs = [(0, 0, arm, 0.95) for arm in ARMS]
    p, q = [], []
    ref = group(bundle, data, jobs, days, anchored=True, exhaustive=True, probe=p)
    fast = group(bundle, data, jobs, days, exhaustive=True, probe=q)
    pruned = group(bundle, data, jobs, days)
    controls = group(
        bundle, data, [(0, 0, a, 0.95) for a in ("A-On", "A-Perm", "Off")], days
    )
    assert len({r["digest"] for r in controls}) == 1
    forks = sum(
        a["digest"] != b["digest"] or b["digest"] != c["digest"]
        for a, b, c in zip(ref, fast, pruned, strict=True)
    )
    assert not forks and len(p) == len(q)
    maximum = float(np.max(abs(np.array(p) - np.array(q))))
    assert maximum < BAND
    rates = {}
    for t in (0.90, 0.95, 0.975, 0.99):
        failures = [
            min(abs(x - t).min(), abs(y - t).min())
            for x, y in zip(p, q)
            if interval(x, t) != interval(y, t)
        ]
        rates[t] = dict(
            forks=len(failures), outside=sum(bool(f >= BAND) for f in failures)
        )
        assert not rates[t]["outside"]
    return dict(
        forks=forks,
        maximum=maximum,
        shadow=rates,
        decisions=len(p),
        events=[r["events"] for r in ref],
        policy_a=[r["digest"] for r in controls],
        digests=[r["digest"] for r in fast],
    )


def summarize(rows, arms):
    thresholds = sorted({a["target"] for a in rows})
    users = sorted({a["user"] for a in rows})
    seeds = sorted({a["seed"] for a in rows})
    lookup = {(a["user"], a["seed"], a["target"], a["arm"]): a for a in rows}
    assert (
        len(lookup)
        == len(rows)
        == len(users) * len(seeds) * len(thresholds) * len(arms)
    )
    arrays = {}
    rates = {}
    metrics = {}
    for arm in arms:
        cells = [
            [[lookup[u, s, t, arm] for s in seeds] for t in thresholds] for u in users
        ]
        data = np.array(
            [
                [
                    [
                        [r[k] for k in ("reviews", "correct", "endpoint", "backlog")]
                        for r in reps
                    ]
                    for reps in person
                ]
                for person in cells
            ],
            float,
        ).mean(2)
        arrays[arm] = data
        rates[arm] = (data[:, :, 1] / data[:, :, 0]).mean(0).tolist()
        metrics[arm] = {}
        for j, t in enumerate(thresholds):
            group_rows = [r for person in cells for r in person[j]]
            means = {
                k: np.mean([r[k] for r in group_rows], axis=0).tolist()
                for k in group_rows[0]
                if k not in ("arm", "seed", "user", "target", "digest", "stock")
            }
            means["rate"] = rates[arm][j]
            metrics[arm][str(t)] = means
    fixed = {str(t): {} for t in thresholds}
    matched = {}
    for a in arms:
        for b in ("Off", "Base"):
            if a == b:
                continue
            key = a + "/" + b
            for j, t in enumerate(thresholds):
                fixed[str(t)][key] = compare(
                    arrays[a][:, j : j + 1], arrays[b][:, j : j + 1]
                )
            matched[key] = compare(arrays[a], arrays[b], 0.90)
    return dict(
        metrics=metrics,
        rates=rates,
        coverage=[max(map(min, rates.values())), min(map(max, rates.values()))],
        fixed=fixed,
        matched=matched,
    )


def save(dest, name, data):
    tmp = dest / (name + ".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(dest / name)


def lock(rows):
    grid = sorted({a["target"] for a in rows})
    rates = {
        arm: [
            np.mean(
                [
                    a["correct"] / a["reviews"]
                    for a in rows
                    if a["arm"] == arm and a["target"] == t
                ]
            )
            for t in grid
        ]
        for arm in ARMS
    }
    # Use the narrowest common upward bracket, with the widest pair as fallback.
    choices = [
        (hi - lo, lo, hi)
        for i, lo in enumerate(grid)
        for j, hi in enumerate(grid)
        if j > i and all(x[i] <= 0.9 <= x[j] and x[i] < x[j] for x in rates.values())
    ]
    return dict(
        rates=rates,
        grid=grid,
        thresholds=list(min(choices)[1:]) if choices else [grid[0], grid[-1]],
        bracket=bool(choices),
    )


def init_worker():
    global BUNDLE, DATA
    BUNDLE = models()
    DATA = None


def worker(jobs, deadline, dev):
    global DATA
    if dev:
        data = {j[0]: development(j[0]) for j in jobs[:1]}
    else:
        if DATA is None:
            DATA = panel()
        data = DATA
    return group(BUNDLE, data, jobs, deadline=deadline)


def run_jobs(pool, jobs, deadline, dev=False):
    chunks = max(3, math.ceil(len(jobs) / 32))
    futures = [
        pool.submit(worker, jobs[i::chunks], deadline, dev)
        for i in range(chunks)
        if jobs[i::chunks]
    ]
    return [row for f in futures for row in f.result()]


def run(dest, start):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from scripts.experiment_provenance import process_provenance

    if not __debug__:
        raise RuntimeError("Checks must be enabled")
    result = dict(
        source=process_provenance(),
        checkpoint=sha256(WEIGHT.read_bytes()).hexdigest(),
        o1=sha256((ROOT / "o1.json").read_bytes()).hexdigest(),
        deck=sha256((ROOT / "decks-locked.json").read_bytes()).hexdigest(),
        levels=[],
    )

    def log(stage):
        result["elapsed"] = monotonic() - start
        save(dest, "run.json", result)
        print(stage, round(result["elapsed"], 2), flush=True)

    log("startup")
    bundle = models()
    result["gate"] = gate(bundle)
    log("decision gate")
    with ProcessPoolExecutor(
        3, mp_context=get_context("spawn"), initializer=init_worker
    ) as pool:
        dev = run_jobs(
            pool,
            [(0, 0, a, t) for t in (0.90, 0.95, 0.975, 0.99) for a in ARMS],
            start + 240,
            True,
        )
        w = World("O1", 0, 0, bundle[2], None)
        daily = simulate(90, 60, 2, w.answer, lambda *args: 1)
        result["development"] = lock(dev)
        result["development"]["daily"] = daily["correct"] / daily["reviews"]
        save(dest, "dev.json", dev)
        log("threshold lock")
        thresholds = result["development"]["thresholds"]
        users = sorted(
            panel(), key=lambda u: sha256(f"SEM02-Fast-01/{u}".encode()).digest()
        )
        result["order"] = users
        rows = []
        done = set()
        perm = []
        for level, (n, seeds) in enumerate(((4, 1), (8, 1), (12, 1), (12, 2))):
            tasks = [
                (u, s, a, t)
                for u in users[:n]
                for s in range(seeds)
                for t in thresholds
                for a in ARMS
                if (u, s) not in done
            ]
            if monotonic() >= start + 510:
                break
            begin = monotonic()
            try:
                extra = run_jobs(pool, tasks, start + 510)
            except TimeoutError:
                break
            duration = monotonic() - begin
            rows.extend(extra)
            done.update((u, s) for u, s, _, _ in tasks)
            result["levels"].append(
                dict(
                    level=level,
                    users=n,
                    seeds=seeds,
                    seconds=duration,
                    events=sum(r["events"] for r in extra),
                )
            )
            save(dest, "rows.json", rows)
            log(f"L{level}")
            if level == 0:
                begin = monotonic()
                try:
                    perm = run_jobs(
                        pool,
                        [
                            (u, 0, a, t)
                            for u in users[:4]
                            for t in thresholds
                            for a in ("B-Perm", "C-Perm")
                        ],
                        start + 510,
                    )
                except TimeoutError:
                    break
                result["perm_seconds"] = monotonic() - begin
                save(dest, "perm.json", perm)
                log("permutation")
    if rows:
        save(dest, "summary.json", summarize(rows, ARMS))
        if perm:
            save(
                dest,
                "control.json",
                summarize(
                    [r for r in rows if r["seed"] == 0 and r["user"] in users[:4]]
                    + perm,
                    (*ARMS, "B-Perm", "C-Perm"),
                ),
            )
    log("complete")


if __name__ == "__main__":
    run(Path(sys.argv[2]), float(sys.argv[3]))
