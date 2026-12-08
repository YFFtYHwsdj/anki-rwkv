import unittest
import numpy as np
from .sem02 import pairs, supply, diagnostic


class Gate(unittest.TestCase):
    def test_skipped_repeat(self):
        cards = [4, 5, 4, 4, 5]
        self.assertEqual(list(pairs(cards, [True, True, False, True, True])), [(1, 4)])
        self.assertEqual(supply(cards, 1), 1)
        self.assertEqual(supply(cards, 2), 0)

    def test_no_variation(self):
        rows = np.array([[u, 1, 100, 0.8, 0, 1, 0, 0] for u in range(5)])
        self.assertIsNone(diagnostic(rows)["slope"])


class Online(unittest.TestCase):
    def test_step(self):
        import torch
        from . import batches, sem02, PILOT

        torch.set_num_threads(1)
        s = torch.load(PILOT / "ad39/seq.pt", weights_only=False)[0]
        s["A"] = batches.behavior(s)
        inputs = tuple(x[:, :128] for x in batches.batch([s])[:4])
        model = batches.init_model(2041).eval()
        ref = batches.predict(model, inputs)[0]
        state = None
        predictions = []
        for i in range(ref.shape[1]):
            args = tuple(x[:, i : i + 1] for x in inputs)
            p = sem02.query(model, state, args)
            state = sem02.commit(model, state, args)
            predictions.append(p)
        self.assertLess(abs(np.concatenate(predictions, axis=1) - ref).max(), 1e-6)


class Deck(unittest.TestCase):
    def test_supply(self):
        from .sem02 import deck

        self.assertEqual(deck([0, 1, 0, 2, 2], range(4), 2, 2), [2, 3])
        with self.assertRaises(ValueError):
            deck([0], range(2), 1, 2)


class Schedule(unittest.TestCase):
    def test_grid(self):
        from .sem02_loop import crossing, ratings

        self.assertEqual(crossing([1, 2, 3], [0.89, 0.94, 0.88], 0.9), (1, 1, 1))
        self.assertEqual(crossing([1, 2], [0.95, 0.92], 0.9), (None, None, 0))
        self.assertEqual(ratings([4, 3, 1, 2]), [4, 4, 4, 4])

    def test_events(self):
        from .sem02_loop import simulate

        for success in (0, 1):
            r = simulate(
                3, 1, 2, lambda c, k, t: success, lambda c, k, t, y: 1, skip={1}
            )
            self.assertEqual(r["first"], 2)
            self.assertEqual(r["reviews"], 2)
            self.assertEqual(r["relearn"], 2 * (1 - success))
            self.assertEqual(r["correct"], 2 * success)
        r = simulate(3, 1, 2, lambda *a: 1, lambda *a: 1, cap=1)
        self.assertEqual(r["backlog"], 1)
        self.assertEqual(r["reviews"], 2)


class Prefix(unittest.TestCase):
    def test_hidden_answer_and_chunk(self):
        import torch
        from . import sem02, batches, PILOT

        torch.set_num_threads(1)
        m = batches.init_model(2041).eval()
        s = torch.load(PILOT / "ad39/seq.pt", weights_only=False)[-1]
        s["A"] = batches.behavior(s)
        x = tuple(v[:, :66] for v in batches.batch([s])[:4])
        original = batches.predict(m, x)[0]
        state = None
        for j in range(66):
            args = tuple(v[:, j : j + 1] for v in x)
            pred, state = sem02.prefix(m, state, args)
            np.testing.assert_allclose(pred, original[:, j : j + 1], atol=1e-6, rtol=0)
        self.assertEqual(state[1][0].shape[1], 2)


class Worlds(unittest.TestCase):
    def test_independence(self):
        from .sem02_loop import World, uniform

        self.assertEqual(uniform(2, 3, 4, 5, "r"), uniform(2, 3, 4, 5, "r"))
        self.assertNotEqual(uniform(2, 3, 4, 5, "r"), uniform(2, 3, 4, 5, "s"))
        for name in ("O0", "O1", "O2-first", "O2-stable", "O2-interference"):
            a = World(name, 1, 2, (0.5, 1, 2), [1, 1])
            b = World(name, 1, 2, (0.5, 1, 2), [1, 1])
            p = b.stock(1, 1)
            a.observe(0, 0, 1)
            self.assertEqual(p, b.stock(1, 1))
            self.assertLess(a.stock(0, 3), a.stock(0, 1))
            self.assertEqual(a.stock(1, 1) == p, name in ("O0", "O1"))


class Statistics(unittest.TestCase):
    def test_paired(self):
        from .sem02_loop import compare

        # Axes are user, threshold, metric (reviews, correct, endpoint, backlog).
        a = np.array(
            [
                [[100, 80, 0.90, 0], [100, 100, 0.94, 0]],
                [[200, 160, 0.9, 0], [200, 200, 0.94, 0]],
            ]
        )
        b = a.copy()
        b[0, :, :2] *= 0.9
        r = compare(b, a, 0.90)
        self.assertAlmostEqual(r["equal"]["saving"], 0.05)
        self.assertAlmostEqual(r["pooled"]["saving"], 1 / 30)
        self.assertFalse(r["equal"]["pass"])
        self.assertIsNone(compare(b, a, 0.79)["equal"])


class Dynamic(unittest.TestCase):
    def test_negative_control(self):
        from .sem02_loop import choose

        raw = np.array([[0.96, 0.89, 0.8], [0.98, 0.9, 0.81]])
        shifts = np.array([1.0, 2.0, 1.0])
        a = choose("A", "On", raw, shifts, 0.9, True, 0.5)
        self.assertEqual(a, choose("A", "Perm", raw, -shifts, 0.9, True, -0.5))
        self.assertEqual(a, choose("B", "Off", raw, shifts, 0.9, True, 0.5))
        self.assertEqual(a["days"], 2)
        self.assertIsNone(choose("B", "On", raw, shifts, 0.9, True, 0.5)["days"])
        self.assertEqual(a, choose("C", "On", raw, shifts, 0.9, False, 0.5))

    def test_semantic(self):
        from .sem02_loop import evidence

        args = (
            np.array([0.1, 0.6, 0.9]),
            np.array([1.0, 0.0, 1.0]),
            np.array([True, True, False]),
            np.array([[0.95, 0.98, 0.95], [0.2, 0.3, 0.4]]),
        )
        a = evidence(*args, None)
        b = evidence(*args, 42)
        np.testing.assert_array_equal(b, evidence(*args, 42))
        self.assertNotEqual(a[0], a[1])


class Frozen(unittest.TestCase):
    def test_history(self):
        import torch
        from . import batches
        from .sem02_loop import Scheduler

        torch.set_num_threads(1)
        base = batches.init_model(2041).eval()
        models = [(base, 0.0)]

        def build(arm):
            return Scheduler(models, arm, "A", 0.9, np.eye(4), [0, 1, 2, 3], 1, 2)

        a, b = build("On"), build("Perm")
        for i, c in enumerate([0, 1, 2, 1, 0]):
            t = i + 0.25
            for sim in (a, b):
                p = sim.probability(c, t)
                self.assertEqual(sim.probability(c, t), p)
                sim.observe(c, t, i % 2)
            self.assertEqual(a.schedule(c, i, t, 1), b.schedule(c, i, t, 1))
        a.observe(3, 6.0, 0)
        self.assertEqual(len(b.rows), 5)

    def test_compact(self):
        import torch
        from . import batches
        from .sem02_loop import Scheduler

        torch.set_num_threads(1)
        m = batches.init_model(2041).eval()
        a = Scheduler([(m, 0.0)], "On", "B", 0.9, np.eye(3), [0, 1, 2], 1, 2)
        for i, c in enumerate([0, 1, 1, 2, 1]):
            a.observe(c, i + 0.3, i % 2)
        times = np.array([5.3, 6.3, 19.3, 30.3])
        for j, v in enumerate(a.grid_inputs(1, times)):
            ref = torch.cat([a.inputs(1, t)[1][j] for t in times])
            torch.testing.assert_close(v, ref, atol=0, rtol=0)
        fast = a.gates(1, times)
        a.batch_grid = False
        np.testing.assert_allclose(fast, a.gates(1, times), atol=1e-6, rtol=0)


class Fast(unittest.TestCase):
    def test_incremental(self):
        from .sem02_fast import History
        from . import ad50, batches

        families = np.array([1, 1, 2, 3])
        h = History(families)
        rows = []
        for j in range(135):
            c = (j * j + j // 3) % 4
            ms = 123456789 + 997 * j + (j // 9) * 86400000
            y = j % 2
            rows.append((ms, c, 1 + 2 * y, c, ""))
            x, b, dt = h.input(c, ms, y)
            np.testing.assert_array_equal(x, ad50.features(rows)[-1])
            cards = np.array([r[1] for r in rows])
            s = dict(
                cards=cards,
                time=np.array([r[0] / 1000 for r in rows]),
                labels=np.array([r[2] > 1 for r in rows], float),
                families=families[cards],
                elapsed=~batches.first(cards),
            )
            np.testing.assert_array_equal(b, batches.behavior(s)[-1])
            self.assertEqual(dt == 0, bool(s["elapsed"][-1] == 0))
            h.commit(c, ms, y)
            self.assertEqual(
                h.initial[c], next(int(r[2] > 1) for r in rows if r[1] == c)
            )

    def test_pruning(self):
        from .sem02_fast import needed, interval, first_shift
        from scipy.special import expit, logit

        rng = np.random.default_rng(17)
        for _ in range(200):
            p = rng.uniform(0.5, 0.999, 90)
            e = rng.normal(size=90)
            g = rng.random(90)
            ref = interval(expit(logit(p) + g * e), 0.9)
            keep = needed(p, e, 0.9)
            q = np.where(keep, g, 0.5)
            self.assertEqual(interval(expit(logit(p) + q * e), 0.9), ref)
        self.assertEqual(first_shift("C-Wrong", 0, 0, 0.4), 0.4)
        self.assertEqual(first_shift("C-Wrong", 1, 0, 0.4), 0)
        self.assertEqual(first_shift("C-Wrong", 0, 1, 0.4), 0)

    def test_lanes(self):
        from .sem02_fast import models, group, development
        import torch

        torch.set_num_threads(1)
        m = models()
        d = development()
        jobs = [(i, 0, "B-On", 0.95) for i in range(32)]
        full = group(m, {i: d for i in range(32)}, jobs, days=4)
        solo = group(m, {0: d}, jobs[:1], days=4, exhaustive=True)
        self.assertEqual(full[0]["digest"], solo[0]["digest"])
        self.assertGreater(len({a["digest"] for a in full}), 1)
        self.assertGreater(full[0]["candidates"], full[0]["queried"])
        self.assertEqual(full[0]["first_wrong"], solo[0]["first_wrong"])

    def test_gate(self):
        from .sem02_fast import gate, models

        g = gate(models(), days=5)
        self.assertEqual(g["forks"], 0)
        self.assertLess(g["maximum"], 1e-5)

    def test_summary(self):
        from .sem02_fast import summarize, ARMS

        rows = []
        for u in range(3):
            for arm in ARMS:
                for t in (0.9, 0.95):
                    n = 100 if arm in ("Off", "Base") else 90
                    rows.append(
                        dict(
                            user=u,
                            arm=arm,
                            target=t,
                            seed=0,
                            reviews=n,
                            correct=n * (0.8 if t == 0.9 else 1),
                            endpoint=0.9,
                            backlog=0,
                            decisions=[10, 20, 3],
                            changes=[1, 2, 0],
                        )
                    )
        r = summarize(rows, ARMS)
        self.assertAlmostEqual(r["matched"]["B-On/Off"]["equal"]["saving"], 0.1)
        self.assertAlmostEqual(r["fixed"]["0.9"]["C-On/Base"]["pooled"]["saving"], 0.1)

    def test_candidate_state_and_guard(self):
        from unittest.mock import patch
        import torch
        from . import sem02_fast as fast

        bundle = fast.models()
        data = {0: fast.development()}
        jobs = [(0, 0, arm, 0.95) for arm in fast.ARMS]
        original = fast.gates
        calls = []

        def checked(model, state, requests):
            if not requests:
                return original(model, state, requests)
            tensors = [state.curve] + [
                v
                for layer in state.layers
                for v in (layer.matrix, layer.shift, layer.channel_shift)
                if v is not None
            ]
            copies = [t.clone() for t in tensors]
            histories = [
                (len(lane.h.events), len(lane.world.cards), lane.h.total.copy())
                for _, _, _, lane in requests
            ]
            answer = original(model, state, requests)
            for t, copy in zip(tensors, copies, strict=True):
                self.assertTrue(torch.equal(t, copy))
            for (events, cards, total), (_, _, _, lane) in zip(
                histories, requests, strict=True
            ):
                self.assertEqual(
                    (events, cards), (len(lane.h.events), len(lane.world.cards))
                )
                np.testing.assert_array_equal(total, lane.h.total)
            calls.append(len(requests))
            return answer

        baseline = fast.group(bundle, data, jobs, days=2, exhaustive=True)
        with patch.object(fast, "BAND", 1.0), patch.object(fast, "gates", checked):
            guarded = fast.group(bundle, data, jobs, days=2)
        self.assertTrue(calls)
        for a, b in zip(baseline, guarded, strict=True):
            self.assertEqual(a["digest"], b["digest"])
            self.assertEqual(sum(b["decisions"][:2]), b["guards"])
            if b["arm"] in ("Base", "Off"):
                self.assertEqual(sum(b["absolute_dp"]), 0.0)
                self.assertEqual(sum(b["absolute_shift"]), 0.0)
