"""Independent formula and temporal boundary tests retained from the research phase."""

import unittest

import numpy as np

from .association import card_permutations, recall, split
from .batches import behavior, first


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


if __name__ == "__main__":
    unittest.main()
