"""Verify the historical 75-input QA head and extract frozen training corrections."""

import numpy as np
import torch
from torch import nn

from .artifacts import FOLDS, PILOT, SEEDS


def panel(domain, fold, split):
    """AD23 stores the original AD17 design matrix. AD26 independently stores its 18 QA columns."""
    if domain not in ("K", "X") or fold not in FOLDS or split not in (0, 1):
        raise ValueError((domain, fold, split))
    directory = PILOT / "ad23"
    with np.load(directory / f"{domain}{fold}_0.npz") as train:
        bias, slope = torch.tensor(train["cal"], dtype=torch.float64)
    with np.load(directory / f"{domain}{fold}_{split}.npz") as src:
        rows = {k: src[k] for k in ("u", "y", "x", "r", "dt")}
    root = PILOT / "ad26"
    if domain == "K":
        with np.load(root / "K.npz") as data:
            reference = np.concatenate(
                [data["wc"[split] + str(u)][:, 0] for u in dict.fromkeys(rows["u"])]
            )
    else:
        groups = []
        for i in range(5):
            if (i == fold) == bool(split):
                with np.load(root / f"panel{i}.npz") as data:
                    groups.append({k: data[k] for k in ("x", "y", "u")})
        for key in ("u", "y"):
            np.testing.assert_array_equal(
                rows[key], np.concatenate([group[key] for group in groups])
            )
        reference = np.concatenate([group["x"][:, 0] for group in groups])
    x = torch.tensor(rows["x"], dtype=torch.float32)
    r = torch.tensor(rows["r"], dtype=torch.float64)
    x[:, 13:15] = (r * slope + bias).float() / 3
    qa = x[:, 15:].reshape(-1, 6, 10)[:, :, 7:].reshape(-1, 18)
    np.testing.assert_allclose(qa.numpy(), reference.reshape(-1, 18), atol=1e-6, rtol=0)
    p = r[:, 1].sigmoid()
    delta = (qa[:, :6].double().mean(1) * (4 * p * (1 - p)).float().double()).float()
    return rows, x, delta


def verify(domain, fold, x=None):
    if x is None:
        _, x, _ = panel(domain, fold, 1)
    head = nn.Sequential(
        nn.Linear(75, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 2)
    )
    predictions = []
    with torch.no_grad():
        for seed in SEEDS:
            file = PILOT / "ad23" / f"{domain}{fold}_{seed}.pt"
            head.load_state_dict(
                torch.load(file, map_location="cpu", weights_only=True)
            )
            predictions.append((3 * x[:, 13:15] + head(x)).sigmoid().double().numpy())
    with np.load(PILOT / "ad16" / f"head{domain}{fold}.npz") as ref:
        expected = ref["QA"]
    actual = np.stack(predictions)
    assert actual.shape == expected.shape
    error = float(np.max(np.abs(actual - expected)))
    assert error < 1e-6, (domain, fold, error)
    return error


if __name__ == "__main__":
    torch.set_num_threads(1)
    for domain in ("K", "X"):
        for fold in FOLDS:
            print(domain, fold, verify(domain, fold))
