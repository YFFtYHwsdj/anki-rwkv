"""Offline locked regression checks, always write replays to temporary directories."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from . import ad49, score_ad46
from . import batches as b
from .ad17_qa import verify
from .ad46 import budgets, merge, step
from .artifacts import FOLDS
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
        from .ad50 import visible, clean

        self.assertEqual(clean(["<b>Ａ</b>", "[sound:x]", "&amp; B"]), "a & b")
        a = np.arange(3)
        # Four common trigrams out of five, then four out of six.
        mask = visible(a, a, a, ["abcdefg", "abcdefgh", "abcdef"])
        np.testing.assert_array_equal(mask[-1], [False, True, False])


if __name__ == "__main__":
    unittest.main()
