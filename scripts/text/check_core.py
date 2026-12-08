"""Offline locked regression checks, always write replays to temporary directories."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from . import FOLDS, ad49, score_ad46
from . import batches as b
from . import sem01
from .ad17_qa import verify
from .ad46 import budgets, merge, step
from .association import card_permutations, recall, split
from .batches import behavior, first
from .training import setup


class Check(unittest.TestCase):
    def test_projection_then_budget(self):
        for rho in budgets.values():
            p, bias, c = [torch.nn.Parameter(torch.zeros(n)) for n in (2, 1, 1)]
            p.grad = torch.tensor([2.0, 0.0])
            c.grad = torch.tensor([10.0])
            alpha, scale, ratio = merge(
                [p, bias, c],
                [torch.tensor([-4.0, 3.0]), torch.tensor([7.0]), None],
                rho,
            )
            self.assertEqual(alpha, -2.0)
            self.assertAlmostEqual(scale, 2 * rho / 3)
            torch.testing.assert_close(p.grad, torch.tensor([2.0, 2 * rho]))
            self.assertEqual(float(bias.grad), 7.0)
            self.assertEqual(float(c.grad), 10.0)

    def test_parallel(self):
        p = torch.nn.Parameter(torch.zeros(2))
        p.grad = torch.tensor([1.0, 0.0])
        alpha, scale, _ = merge([p], [torch.tensor([0.1, 0.0])], 0.5)
        self.assertEqual((alpha, scale), (0.0, 1.0))
        p.grad.zero_()
        merge([p], [torch.tensor([1.0, 0.0])], 0.1)
        self.assertFalse(p.grad.any())

    def test_pc_parity(self):
        torch.set_num_threads(1)
        seq = sorted(setup(2)[1][0], key=lambda s: len(s["cards"]))[40:44]
        m = b.init_model(2041)
        bias = torch.nn.Parameter(torch.zeros(()))
        opt = torch.optim.Adam([*m.parameters(), bias], lr=0.001)
        step(m, seq, opt, bias, float("inf"))
        # Frozen pre-archive AD45 PC step on the same batch.
        self.assertEqual(
            b.parameter_sha256(m),
            "a62ee738071825413e17a7e7028c3ef118af42c1a8bc2d9b81a331fb99c35c6c",
        )
        self.assertEqual(bias.item(), -0.000999999581836164)


class LockedBenchmarks(unittest.TestCase):
    def test_ad17_qa(self):
        torch.set_num_threads(1)
        for domain in ("K", "X"):
            for fold in FOLDS:
                with self.subTest(domain=domain, fold=fold):
                    self.assertLess(verify(domain, fold), 1e-6)

    def compare(self, folder, original):
        expected = json.loads((original / "results.json").read_text())
        actual = json.loads((folder / "results.json").read_text())
        for key in ("first", "instant", "curve", "gate"):
            if key in expected:
                self.assertEqual(actual[key], expected[key], key)

    def test_ad46_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            score_ad46.run(folder)
            self.compare(folder, score_ad46.root)

    def test_ad49_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ad49.run(folder)
            self.compare(folder, ad49.out)
            with (
                np.load(folder / "pred.npz") as actual,
                np.load(ad49.out / "pred.npz") as ref,
            ):
                self.assertEqual(set(actual.files), set(ref.files))
                for key in ref.files:
                    np.testing.assert_array_equal(actual[key], ref[key])


class CachedScores(unittest.TestCase):
    def test_ad50_scores(self):
        from . import ad50

        with np.load(ad50.out / "pred.npz") as data:
            pred = {k: data[k] for k in ("Base", "Off", "On", "Perm")}
            actual = ad50.summarize(pred, data["y"], data["new"])
        self.assertEqual(
            actual, json.loads((ad50.out / "results.json").read_text())["scores"]
        )

    def test_sem01_scores(self):
        final = sem01.read(sem01.OUT / "4B-scores.json")

        panels = [sem01.NAMES[:i] for i in range(1, len(sem01.NAMES) + 1)]
        for names in [*panels, ["8B", "0.6B-matched"]]:
            with self.subTest(name=names[-1]):
                expected = sem01.read(sem01.OUT / f"{names[-1]}-scores.json")
                # Early runs predate evidence and screen. Verify those additions
                # against the final panel without dropping any recorded fields.
                for panel, row in expected.items():
                    if names == ["8B"]:
                        row.setdefault(
                            "evidence", {"8B": final[panel]["evidence"]["8B"]}
                        )
                    if names[-1] != "4B" and "screen" not in row:
                        row["screen"] = {
                            k: v
                            for k, v in final[panel]["screen"].items()
                            if k in names
                        }
                self.assertEqual(sem01.summarize(names), expected)


class Language(unittest.TestCase):
    def test_history(self):
        from .ad50 import visible

        t = np.array([1, 2, 3, 4, 5, 6, 6])
        c = np.array([6, 1, 2, 3, 4, 5, 6])
        n = np.array([1, 6, 2, 3, 4, 5, 6])
        x = ["x", "y", "abcdefghijkl", "abcdefghijklm", "other", "tie", "abcdefghijkl"]
        np.testing.assert_array_equal(visible(t, c, n, x)[-1], [0, 0, 0, 0, 1, 0, 0])

    def test_grades(self):
        from .ad50 import features

        x = features([(i, 1, i, 1, "x") for i in range(1, 5)])
        np.testing.assert_array_equal(x[:, 9:13], np.eye(4))

    def test_boundary(self):
        from .ad50 import clean, visible

        self.assertEqual(clean(["<b>Ａ</b>", "[sound:x]", "&amp; B"]), "a & b")
        a = np.arange(3)
        # Four common trigrams out of five, then four out of six.
        mask = visible(a, a, a, ["abcdefg", "abcdefgh", "abcdef"])
        np.testing.assert_array_equal(mask[-1], [False, True, False])


class HistoryTests(unittest.TestCase):
    def test_two_groups(self):
        sim = np.array([0.2, 0.7, 0.6, 0.9])
        y = np.array([0.0, 1.0, 1.0, 0.0])
        r = np.array([0.9, 0.2, 0.5, 0.8])
        mask = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], float)
        actual = split(sim, y, r, mask)[0]
        for i, group in enumerate(mask.astype(bool)):
            s = sim[group]
            v = (y[group] - y[group].mean()) * r[group]
            expected = [np.arcsinh(64 * np.mean((s - s.mean()) * v))]
            for beta in (4, 16):
                expected.append(4 * np.average(v, weights=np.exp(beta * s)))
            np.testing.assert_allclose(actual[i], expected, atol=1e-12)
        np.testing.assert_array_equal(split(sim, y, r, mask * 0)[0], 0)

    def test_strict_history(self):
        seq = dict(
            time=np.array([0, 1, 1, 2]),
            families=np.array([1, 2, 3, 1]),
            cards=np.array([1, 2, 3, 1]),
            elapsed=np.array([0, 0, 0, 2]),
            labels=np.array([0, 1, 0, 1]),
        )
        np.testing.assert_array_equal(first(seq["cards"]), [True, True, True, False])
        x = behavior(seq)
        np.testing.assert_allclose(x[:, 0], np.log1p([0, 1, 1, 2]) / 4)
        np.testing.assert_allclose(x[:, 1], [0, 0, 0, 0.5])

    def test_recall(self):
        state = tuple(np.array([row]) for row in ([0.2, 0.8], [1.0, 4.0], [1.0, 2.0]))
        self.assertAlmostEqual(recall(state, np.array([0]), np.array([4.0]))[0], 0.24)

    def test_matched_permutation(self):
        values = card_permutations(
            np.array([0.3, 0.3, 0.7, 0.7, 0.1]),
            np.array([1, 1, 2, 2, 3]),
            np.random.default_rng(1),
        )
        np.testing.assert_array_equal(values[:, 0], values[:, 1])
        np.testing.assert_array_equal(values[:, 4], 0.1)


class Device(unittest.TestCase):
    def test_order(self):
        self.assertNotEqual(sem01.order(["a", "bc"]), sem01.order(["ab", "c"]))
        with self.assertRaises(ValueError):
            sem01.require(False, "identity")

    def test_retention(self):

        for g in (0.001, 0.01):
            row = sem01.contrasts(
                {
                    "Off": np.full(101, 0.5),
                    "8B": np.full(101, 0.5 - g),
                    "m": np.full(101, 0.5 - 0.8 * g),
                    "m-Perm": np.full(101, 0.5),
                },
                "m",
            )
            self.assertAlmostEqual(row["T80"][0], 0)
            if g > 0.001:
                self.assertAlmostEqual(row["R"][0], 0.8)
            else:
                self.assertIsNone(row["R"])

    def test_isolation(self):
        from dataclasses import replace

        from .qwen import EncoderSpec, cached, vectors

        spec = EncoderSpec("repo", "rev", "model.gguf", "abc", 2)
        for v in ([[0, 0]], [[1]], [[float("nan"), 1]]):
            with self.assertRaises(ValueError):
                vectors([dict(index=0, embedding=v[0])], 1, 2)
        for ids in ([0, 0], [0], [0, 2]):
            with self.assertRaises(ValueError):
                vectors([dict(index=i, embedding=[3, 4]) for i in ids], 2, 2)
        words = ["abcdefgh", "second", "a"]
        calls = []

        def request(path, payload):
            if path == "/tokenize":
                return dict(tokens=list(payload["content"]) + [1])
            calls.append(payload["input"])
            if len(calls) == 2:
                raise RuntimeError("interruption")
            return dict(
                data=[
                    dict(index=i, embedding=[i + 1, 1])
                    for i in reversed(range(len(calls[-1])))
                ]
            )

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)

            def run(m=spec, w=words):
                return cached(m, w, dest, request, 5, 2, "runtime")

            with self.assertRaises(RuntimeError):
                run()
            self.assertEqual(words[0], "abcdefgh")
            self.assertEqual(calls[0], ["abcd"])
            with self.assertRaises(ValueError):
                run(replace(spec, revision="other"))
            with self.assertRaises(ValueError):
                run(w=words[::-1])
            mat, meta = run()
            self.assertEqual(len(meta["truncated"]), 2)
            self.assertEqual(mat.dtype, np.float32)
            np.testing.assert_allclose(np.linalg.norm(mat, axis=1), 1, atol=1e-6)
            self.assertEqual(calls.count(["abcd"]), 1)
            self.assertEqual(run()[1]["matrix_sha"], meta["matrix_sha"])
            bad = np.load(dest / "vectors.npy", mmap_mode="r+")
            bad[0] *= -1
            bad.flush()
            with self.assertRaises(ValueError):
                run()
        np.testing.assert_allclose(
            vectors(
                [dict(index=1, embedding=[0, 1]), dict(index=0, embedding=[1, 0])], 2, 2
            ),
            np.eye(2),
        )

    def test_mrl(self):

        a = np.array([[3, 4, 12]], "f")
        np.testing.assert_allclose(sem01.mrl(a, 2), [[0.6, 0.8]])
        self.assertEqual(a[0, 0], 3)
        with self.assertRaises(ValueError):
            sem01.mrl(a, 4)

    def test_geometry(self):

        from .qwen import geometry

        a = geometry(np.array([0.4, 0.4, 0.4]))
        np.testing.assert_allclose(a, [0, 1, 1, 1 / 3, 1 / 3], atol=1e-12)
        b = geometry(np.array([0.2, 0.9]))
        self.assertLess(b[2], b[1])
        self.assertGreater(b[4], b[3])

    def test_rank_control(self):

        a = np.array([0.1, 0.5, 0.3, 0.4])
        r = np.array([0.9, 0.7, 0.8, 0.6])
        g = np.array([True, False, True, False])
        np.testing.assert_array_equal(sem01.match(a, r, [g, ~g]), [0.8, 0.7, 0.9, 0.6])

    def test_no_encoder_alias(self):

        for name in ["0.6B", "4B", "typo"]:
            with self.assertRaises(ValueError):
                sem01.run(name)

    def test_gate(self):

        def row(r, g, s, d):
            return {
                "metrics": {
                    "m": dict(R=None if r is None else [r], G=[g], S=[s], D=[d])
                }
            }

        first = dict(event=row(0.8, 0.1, 0.1, 0), equal=row(None, 0.1, 0.1, 0))
        repeat = dict(event=row(None, 0, 0, 0.001), equal=row(None, 0, 0, 0.001))
        panel = dict(first=first, instant=repeat, curve=repeat)
        self.assertEqual(sem01.verdict(panel, "m"), "pass")
        first["event"] = row(None, 0.1, 0.1, 0)
        self.assertEqual(sem01.verdict(panel, "m"), "inconclusive")
        first["event"] = row(0.79, 0.1, 0.1, 0)
        self.assertEqual(sem01.verdict(panel, "m"), "fail")

    def test_preserve_encoding_record(self):

        from .qwen import record_run

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            record_run(path, dict(sha="abc", seconds=60))
            before = path.read_bytes()
            record_run(path, dict(sha="abc", seconds=0))
            self.assertEqual(before, path.read_bytes())
            with self.assertRaises(ValueError):
                record_run(path, dict(sha="different"))


class SupportTests(unittest.TestCase):
    def test_volume(self):
        x = np.array([0.0, 0.25, 0.5])
        c = np.arange(3)
        a = sem01.volume(x, c)
        np.testing.assert_allclose(a, sem01.volume(x + 2, c))
        b = sem01.volume(x.repeat(2), c.repeat(2))
        np.testing.assert_allclose(b[:, 0], 0.5)
        np.testing.assert_allclose(a[:, 1:3], b[:, 1:3])
        np.testing.assert_allclose(sem01.volume(x * 0, c)[:, :3], [[1, 3, 0]] * 2)
        self.assertFalse(sem01.volume(x[:0], c[:0]).any())
        self.assertTrue((a[:, 2] > 0).all())

    def test_background(self):
        x, y, r = np.array([[0.1, 0.2, 0.3, 0.4], [0, 1, 1, 0], [0.4, 0.2, 0.5, 0.8]])
        g = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], float)
        parts, bg = sem01.decompose(x, y, r, g)
        np.testing.assert_allclose(bg, [-0.2, -0.3])
        parts[:, 1:] += bg[:, None]
        np.testing.assert_allclose(parts, split(x, y, r, g)[0], atol=1e-7)

    def test_derivatives(self):
        z = np.array([[0.1, -2.0], [2.0, 0.3]])
        d = np.array([[0.5, 0.2], [-0.3, 0.7]])
        for lang in (False, True):
            for t in (0.0, 1.0):

                def f(h):
                    return sem01.objective(z + t * d + h * d, d, np.array([1, 0]), lang)

                np.testing.assert_allclose(
                    f(0)[1], (f(1e-5)[0] - f(-1e-5)[0]) / 2e-5, atol=1e-9
                )


if __name__ == "__main__":
    unittest.main()
