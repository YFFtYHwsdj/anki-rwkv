"""Offline Qwen embedding cache via a loopback-only llama.cpp process."""

import hashlib
import json
import secrets
import subprocess
import time
import urllib.error
import urllib.request

import numpy as np

from .artifacts import PILOT

OUT = PILOT / "txt07"


def normalize(row):
    vec = np.asarray(row, dtype=np.float32)
    n = np.linalg.norm(vec)
    if not np.isfinite(n) or n <= 0:
        raise ValueError("invalid embedding")
    return vec / n


def encode(texts, meta, *, dest, port=18417, batch=24, context=None):
    model = OUT / "qwen.gguf"
    with model.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    assert digest == "3fcd3febec8b3fd64435204db75bf0dd73b91e8d0661e0331acfe7e7c3120b85"
    url = f"http://127.0.0.1:{port}"
    key = secrets.token_hex(24)
    args = [
        str(OUT / "llama-b13040/llama-server"),
        "-m",
        str(model),
        "--embedding",
        "--pooling",
        "last",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "4096",
        "-b",
        "2048",
        "-ub",
        "2048",
        "-np",
        "1",
        "--log-disable",
    ]
    if context:
        for flag in ("-c", "-b", "-ub"):
            args[args.index(flag) + 1] = str(context)
        # llama-server rejects requests exactly as long as its context.
        # Keep the input and microbatch caps unchanged.
        args[args.index("-c") + 1] = str(2 * context)
    meta.update(
        args=args, model_sha=digest, revision="69d0e58a13e463cd99a9b83e3f5fee7c10265fab"
    )
    cache = dest / "qwen.npy"
    record = dest / "encoding.json"
    if cache.exists():
        old = json.loads(record.read_text())
        previous_args = old["args"].copy()
        if context and previous_args[previous_args.index("-c") + 1] == str(context):
            previous_args[previous_args.index("-c") + 1] = str(2 * context)
        assert previous_args == args
        assert all(old[k] == meta[k] for k in ("order", "model_sha"))
        meta["previous"] = old
        mat = np.load(cache, mmap_mode="r+")
    else:
        mat = np.lib.format.open_memmap(
            cache, mode="w+", dtype="float32", shape=(len(texts), 4096)
        )
    record.write_text(json.dumps(meta, indent=2))
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, data=None):
        req = urllib.request.Request(
            url + path,
            data,
            {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        with client.open(req, timeout=180) as response:
            return json.load(response)

    proc = subprocess.Popen(args + ["--api-key", key])
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError("server exited")
            try:
                if request("/health").get("status") == "ok":
                    break
            except urllib.error.URLError:
                time.sleep(1)
        todo = np.flatnonzero(~np.isclose(np.linalg.norm(mat, axis=1), 1, atol=1e-5))
        start = time.monotonic()
        j = 0
        while j < len(todo):
            ids = todo[j : j + batch]
            if context:
                # Bound total tokens by UTF-8 bytes for ordinary batches.
                sizes = np.cumsum([len(texts[i].encode()) + 8 for i in ids])
                ids = ids[: max(1, int((sizes <= context).sum()))]
                i = ids[0]
                if sizes[0] > context:

                    def length(s):
                        return len(
                            request(
                                "/tokenize",
                                json.dumps(dict(content=s, add_special=True)).encode(),
                            )["tokens"]
                        )

                    if length(texts[i]) > context:
                        lo, hi = 0, len(texts[i])
                        while hi - lo > 1:
                            mid = (lo + hi) // 2
                            if length(texts[i][:mid]) <= context:
                                lo = mid
                            else:
                                hi = mid
                        texts[i] = texts[i][:lo]
                        meta.setdefault("truncated", []).append(int(i))
                        record.write_text(json.dumps(meta, indent=2))
            payload = json.dumps(
                dict(input=[texts[i] for i in ids], model="local")
            ).encode()
            try:
                rows = request("/v1/embeddings", payload)["data"]
            except urllib.error.HTTPError as e:
                print(e.read()[:300])
                raise
            assert sorted(x["index"] for x in rows) == list(range(len(ids)))
            for row in rows:
                mat[ids[row["index"]]] = normalize(row["embedding"])
            mat.flush()
            if j % 480 < len(ids):
                print(
                    j + len(ids),
                    len(todo),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            j += len(ids)
        assert np.allclose(np.linalg.norm(mat, axis=1), 1, atol=1e-5)
        meta["encoded"] = len(todo)
        meta["matrix_sha"] = hashlib.sha256(mat).hexdigest()
    finally:
        proc.terminate()
        proc.wait(timeout=30)
