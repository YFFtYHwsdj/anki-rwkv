"""Frozen AD48 C, AD46 R50 and AD33 J on AD39 users, full history."""

import json
from hashlib import sha256
from pathlib import Path
from time import monotonic as clock

import numpy as np
import torch
from scipy.special import expit, logit

from scripts.experiment_provenance import process_provenance

from . import batches as b
from .artifacts import PILOT
from .artifacts import SEEDS as seeds
from .association import evidence, scaled
from .batches import behavior, first, predict
from .metrics import measures, stats
from .text_long_model import Capture

root = PILOT / "ad39"
OUT = PILOT / "txt07"
out = root.parent / "ad49"


@torch.no_grad()
def run(destination=None):
    output = out if destination is None else Path(destination)
    start = clock()
    torch.set_num_threads(1)
    output.mkdir(exist_ok=True)
    result = dict(source=process_provenance(), weights={})
    meta = json.loads((root / "ready.json").read_text())
    # The run manifest pins the original protocol. Pin its English translation separately.
    assert (
        meta["protocol"]
        == "cc7b8c155d89916e988ca29c04d39a086da120b2015fe895d3eea6626372a343"
    )
    assert (
        sha256(Path("docs/text/AD39_LOCK.md").read_bytes()).hexdigest()
        == "65214eeb97f5ef410be401b7ab5c5fdb9ab7ed7b234593656accfa947806db63"
    )
    dev = np.load(OUT / "qwen.npy", mmap_mode="r")
    extra = np.load(root / "qwen.npy")
    ref = json.loads((OUT / "qwen-run.json").read_text())
    assert meta["dev"] == ref["order"] and sha256(dev).hexdigest() == ref["matrix_sha"]
    assert sha256(extra).hexdigest() == meta["matrix_sha"]
    Q = np.concatenate([dev, extra])
    users = torch.load(root / "seq.pt", weights_only=False)
    old = np.load(root / "pred-1.npz")
    models = []
    for fold in (2, 3, 4):
        with np.load(root.parent / "ad40" / f"K{fold}.npz") as data:
            assert not set(data["u"]).intersection(old["u"])
        for seed in seeds:
            for arm, folder in [("C", "ad48"), ("R50", "ad46")]:
                file = root.parent / folder / f"{arm}_{fold}_{seed}.pt"
                result["weights"][str(file)] = sha256(file.read_bytes()).hexdigest()
                ck = torch.load(file, map_location="cpu", weights_only=True)
                model = b.init_model(seed)
                model.load_state_dict(ck["model"])
                models.append((arm, model.eval(), float(ck["bias"])))
    release = Capture(42).eval()
    rows = {}
    order = sorted(range(len(users)), key=lambda j: len(users[j]["cards"]))
    for start_ix in range(0, len(order), 8):
        ids = order[start_ix : start_ix + 8]
        batch = [users[j] for j in ids]
        for s in batch:
            s["A"] = behavior(s)
            s["new"] = first(s["cards"])
            np.testing.assert_array_equal(s["new"], s["elapsed"] == 0)
            s["score"] = s["score"] | s["new"]
        inputs = b.batch(batch)
        p, h = predict(release, inputs, True)
        preds = [(k, predict(m, inputs)[0], bias) for k, m, bias in models]
        for j, s in enumerate(batch):
            q = s["score"]
            new = s["new"][q]
            base = p[j, : len(q)][q].astype(float)
            d = evidence(s, h[j, : len(q)], release, p[j, : len(q)], Q)
            gate = scaled(logit(base[new, 1])).astype("f").astype(float)
            assert (gate > 0).all()
            E = d[new] / gate
            row = dict(
                u=np.full(q.sum(), s["user"]),
                y=s["labels"][q],
                new=new,
                Base=base[None],
                Post=expit(logit(base) + d[:, None])[None],
            )
            for k, prob, bias in preds:
                z = logit(prob[j, : len(q)][q].astype(float))
                z[new, 1] += bias
                row.setdefault(k + "Raw", []).append(expit(z))
                z[new, 1] += scaled(z[new, 1]) * E
                z[~new] += d[~new, None]
                row.setdefault(k, []).append(expit(z))
            rows[ids[j]] = row
    data = {
        k: np.concatenate(
            [rows[i][k] for i in range(len(users))],
            axis=0 if k in ("u", "y", "new") else 1,
        )
        for k in rows[0]
    }
    repeat = ~data["new"]
    for k in ("u", "y"):
        np.testing.assert_array_equal(data[k][repeat], old[k])
    result["error"] = max(
        float(abs(data[k][:, repeat] - old[k]).max()) for k in ("Base", "Post")
    )
    assert result["error"] < 1e-6 and repeat.sum() == 878
    np.savez(output / "pred.npz", **data)
    for head, mask, i in [
        ("first", ~repeat, 1),
        ("instant", repeat, 1),
        ("curve", repeat, 0),
    ]:
        panel = dict(u=data["u"][mask], y=data["y"][mask])
        for k in ("C", "R50", "CRaw", "Base", "Post"):
            panel[k] = data[k][:, mask, i]
        if head != "first":
            panel["Joint"] = old["Joint"][:, :, i]
        pairs = ["C:" + k for k in panel if k not in ("u", "y", "C")]
        scores = stats([panel], pairs, 1 if head == "first" else 2)
        scores.pop("folds")
        scores["by_seed"] = {
            k: [measures(panel["y"], panel[k][j::3])[0] for j in range(3)]
            for k in ("C", "R50", "CRaw")
        }
        result[head] = scores
        print(head, scores["n"], scores["scores"]["C"], flush=True)
    result["seconds"] = clock() - start
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
