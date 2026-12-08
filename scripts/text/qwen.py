"""Offline Qwen embedding cache via a loopback-only llama.cpp process."""

import ctypes
import hashlib
import json
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .sem01 import (
    NAMES,
    PILOT,
    digest,
    embeddings,
    inputs,
    process_provenance,
    read,
    report,
    require,
    score,
    write,
)
from .sem01 import OUT as SEM_OUT

OUT = PILOT / "txt07"


def normalize(row):
    vec = np.asarray(row, dtype=np.float32)
    n = np.linalg.norm(vec)
    if not np.isfinite(n) or n <= 0:
        raise ValueError("invalid embedding")
    return vec / n


def encode(texts, meta, *, dest, port=18417, batch=24, context=None):
    spec = MODELS["8B"]
    path = model("8B")
    verify_model(spec, path)
    args = server_args(path, context or 2048, port, metal=False)
    meta.update(args=args, model_sha=spec.sha, revision=spec.revision)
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
            cache, mode="w+", dtype="float32", shape=(len(texts), spec.dim)
        )
    record.write_text(json.dumps(meta, indent=2))
    with launch(args, port, None) as (request, *_):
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
                    texts[i], info = prefix(texts[i], request, context)
                    if info:
                        meta.setdefault("truncated", []).append(int(i))
                        record.write_text(json.dumps(meta, indent=2))
            payload = dict(input=[texts[i] for i in ids], model="local")
            try:
                rows = request("/v1/embeddings", payload)["data"]
            except urllib.error.HTTPError as e:
                print(e.read()[:300])
                raise
            mat[ids] = vectors(rows, len(ids), spec.dim)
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


@dataclass(frozen=True)
class EncoderSpec:
    repo: str
    revision: str
    filename: str
    sha: str
    dim: int


def vectors(rows, n, dim):
    if (
        len(rows) != n
        or any(type(r["index"]) is not int for r in rows)
        or sorted(r["index"] for r in rows) != list(range(n))
    ):
        raise ValueError("invalid response indices")
    result = np.empty((n, dim), np.float32)
    for r in rows:
        x = normalize(r["embedding"])
        if (
            x.shape != (dim,)
            or not np.isfinite(x).all()
            or abs(np.linalg.norm(x) - 1) > 1e-5
        ):
            raise ValueError("invalid dimension or norm")
        result[r["index"]] = x
    return result


def text_hash(words):
    return hashlib.sha256(json.dumps(words).encode()).hexdigest()


def prefix(word, request, cap):
    def length(s):
        return len(request("/tokenize", dict(content=s, add_special=True))["tokens"])

    n = length(word)
    if n <= cap:
        return word, None
    lo, hi = 0, len(word)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if length(word[:mid]) <= cap:
            lo = mid
        else:
            hi = mid
    s = word[:lo]
    if not s or length(s) > cap:
        raise ValueError("no valid prefix")
    return s, dict(original=n, kept=length(s), chars=len(s), sha=text_hash([s]))


def cached(spec, words, dest, request, cap, batch, runtime):
    """Commit only flushed batches. An interrupted tail is always re-encoded."""
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / "vectors.npy"
    record = dest / "state.json"
    identity = dict(
        model=asdict(spec),
        order=text_hash(words),
        rows=len(words),
        cap=cap,
        batch=batch,
        runtime=runtime,
        pooling="last",
        dtype="float32",
        special=True,
    )

    def save():
        tmp = record.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2))
        tmp.replace(record)

    shape = (len(words), spec.dim)
    if record.exists():
        meta = json.loads(record.read_text())
        if meta["identity"] != identity:
            raise ValueError("cache identity")
        i = meta["done"]
        mat = np.load(path, mmap_mode="r" if i == len(words) else "r+")
        if (
            mat.shape != shape
            or mat.dtype != np.float32
            or not 0 <= i <= len(words)
            or hashlib.sha256(mat[:i]).hexdigest() != meta["matrix_sha"]
        ):
            raise ValueError("corrupt cache")
    else:
        if path.exists():
            raise ValueError("orphan matrix")
        mat = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
        i = 0
        meta = dict(
            identity=identity,
            done=0,
            truncated={},
            matrix_sha=hashlib.sha256().hexdigest(),
        )
        save()
    texts = list(words)
    for ix, item in meta["truncated"].items():
        j = int(ix)
        texts[j] = texts[j][: item["chars"]]
        if text_hash([texts[j]]) != item["sha"]:
            raise ValueError("prefix digest")
    h = hashlib.sha256(mat[:i])
    while i < len(words):
        end = i
        size = 0
        for j in range(i, min(i + batch, len(words))):
            size += len(words[j].encode()) + 8
            if size > cap:
                break
            end += 1
        if end == i:
            end = i + 1
            texts[i], info = prefix(words[i], request, cap)
            if info:
                meta["truncated"][str(i)] = info
        rows = request("/v1/embeddings", dict(input=texts[i:end], model="local"))[
            "data"
        ]
        mat[i:end] = vectors(rows, end - i, spec.dim)
        mat.flush()
        h.update(mat[i:end])
        i = end
        meta.update(done=i, matrix_sha=h.hexdigest())
        if i == len(words):
            meta["effective"] = text_hash(texts)
        save()
        if i % 480 < batch:
            print("encoded", i, len(words), flush=True)
    if meta["effective"] != text_hash(texts) or not np.allclose(
        np.linalg.norm(mat, axis=1), 1, atol=1e-5, rtol=0
    ):
        raise ValueError("final validation")
    return mat, meta


def verify_model(spec, path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec.sha:
            raise ValueError("model hash")


def server_args(path, cap, port, *, metal):
    return [
        str(OUT / "llama-b13040/llama-server"),
        "-m",
        str(path),
        "--embedding",
        *(["--device", "MTL0", "-ngl", "all"] if metal else []),
        "--pooling",
        "last",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(2 * cap),
        "-b",
        str(cap),
        "-ub",
        str(cap),
        "-np",
        "1",
        "--log-disable",
    ]


@contextmanager
def launch(args, port, log):
    key = secrets.token_hex(24)
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(route, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}" + route,
            data,
            {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        with client.open(req, timeout=180) as r:
            return json.load(r)

    start = time.monotonic()
    proc = subprocess.Popen(args + ["--api-key", key], stdout=log, stderr=log)
    try:
        for _ in range(1200):
            if proc.poll() is not None:
                raise RuntimeError("server exited")
            try:
                if request("/health").get("status") == "ok":
                    break
            except urllib.error.URLError:
                pass
            time.sleep(0.1)
        else:
            raise TimeoutError("server not ready")
        yield request, proc, time.monotonic() - start, args
    finally:
        proc.terminate()
        proc.wait(timeout=30)


MODELS = {
    "0.6B": EncoderSpec(
        "Qwen/Qwen3-Embedding-0.6B-GGUF",
        "370f27d7550e0def9b39c1f16d3fbaa13aa67728",
        "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
        1024,
    ),
    "4B": EncoderSpec(
        "Qwen/Qwen3-Embedding-4B-GGUF",
        "f4602530db1d980e16da9d7d3a70294cf5c190be",
        "Qwen3-Embedding-4B-Q4_K_M.gguf",
        "2b0cf8f17b4c723c27303015383c27ec4bf2d8314bb677d05e920dd70bb0f16b",
        2560,
    ),
    "8B": EncoderSpec(
        "Qwen/Qwen3-Embedding-8B-GGUF",
        "69d0e58a13e463cd99a9b83e3f5fee7c10265fab",
        "Qwen3-Embedding-8B-Q4_K_M.gguf",
        "3fcd3febec8b3fd64435204db75bf0dd73b91e8d0661e0331acfe7e7c3120b85",
        4096,
    ),
}
RUNTIME = PILOT / "txt07/llama-b13040"


def model(name):
    return (
        PILOT / "txt07/qwen.gguf"
        if name == "8B"
        else SEM_OUT / "models" / MODELS[name].filename
    )


def geometry(a):
    ess = []
    top = []
    for beta in (4, 16):
        z = np.exp(beta * (a - a.max()))
        w = z / z.sum()
        ess.append(1 / (len(a) * w.dot(w)))
        top.append(w.max())
    return [a.std(), *ess, *top]


def diagnostics(rows, Q, long):
    groups = [[], []]
    hit = query = 0
    mass = 0.0
    for s in rows:
        ix = np.asarray(s["texts"])
        t = s["time"]
        vec = torch.from_numpy(Q[ix])
        keys = (vec @ vec.T).numpy()
        for i in np.flatnonzero(s["score"]):
            query += int(ix[i] in long)
            v = np.flatnonzero(
                s["valid"][i]
                if "valid" in s
                else (t < t[i]) & (s["families"] != s["families"][i])
            )
            rep = s["elapsed"][v] > 0
            if long:
                hit += int(np.isin(ix[v], long).any())
            for j, g in enumerate((~rep, rep)):
                a = keys[i, v[g]].astype(float)
                if not len(a):
                    continue
                if long:
                    w = np.exp(16 * (a - 1))
                    mass += float(w[np.isin(ix[v[g]], long)].sum() / w.sum())
                if len(a) > 1:
                    groups[j].append(geometry(a))
    return dict(
        groups=[
            dict(
                n=len(g),
                mean=np.mean(g, axis=0).tolist(),
                p95=np.percentile(g, 95, axis=0).tolist(),
            )
            for g in groups
        ],
        direct=query,
        visible=hit,
        mass16=mass,
    )


def footprint(pid, peak=False):
    buf = (ctypes.c_uint64 * 40)()
    require(
        ctypes.CDLL(None).proc_pid_rusage(pid, 4, ctypes.byref(buf)) == 0,
        "proc_pid_rusage",
    )
    return int(buf[30 if peak else 9])


@contextmanager
def serving(name, cap, tag):
    spec = MODELS[name]
    path = model(name)
    with (SEM_OUT / f"{name}-{tag}.log").open("ab") as log:
        verify_model(spec, path)
        args = server_args(path, cap, 18501, metal=True)
        with launch(args, 18501, log) as (request, p, cold, args):
            meta = dict(
                model=asdict(spec), bytes=path.stat().st_size, cold=cold, args=args
            )
            yield request, p, meta


def bench(name, words):
    source = process_provenance()
    items = []
    for pool in (words[0], words[2]):
        valid = [s for s in pool if 0 < len(s.encode()) <= 300]
        items.extend(
            valid[i]
            for i in np.random.default_rng(614).choice(len(valid), 32, replace=False)
        )
    with serving(name, 8192, "bench") as (req, p, meta):
        samples = [footprint(p.pid)]
        done = threading.Event()

        def monitor():
            while not done.wait(0.02):
                samples.append(footprint(p.pid))

        thread = threading.Thread(target=monitor)
        thread.start()

        def timed(batch):
            start = time.monotonic()
            v = vectors(
                req("/v1/embeddings", dict(input=batch, model="local"))["data"],
                len(batch),
                MODELS[name].dim,
            )
            return time.monotonic() - start, v

        try:
            first, _ = timed([items[0]])
            durations = []
            batched = []
            for i in range(0, len(items), 16):
                sec, v = timed(items[i : i + 16])
                durations.append(sec)
                batched.extend(v)
            single = []
            cosine = []
            for s, v in zip(items, batched):
                sec, x = timed([s])
                single.append(sec)
                cosine.append(float(np.sum(x[0].astype(float) * v)))
            tokens = sum(
                len(req("/tokenize", dict(content=s, add_special=True))["tokens"])
                for s in items
            )
            require(
                np.isfinite(cosine).all() and min(cosine) > 0.99, "batch disagreement"
            )
        finally:
            done.set()
            thread.join()
        meta.update(
            source=source,
            first=first,
            order=text_hash(items),
            tokens=tokens,
            throughput=len(items) / sum(durations),
            tokens_s=tokens / sum(durations),
            batch=durations,
            single=single,
            latency_ms=np.percentile(np.array(single) * 1000, [50, 95, 99]).tolist(),
            min_cos=min(cosine),
            footprint=footprint(p.pid, True),
            sampled=max(samples),
            idle=samples[0],
            samples=len(samples),
        )
    write(SEM_OUT / f"{name}-bench.json", meta)
    print("bench", name, meta["latency_ms"], flush=True)


def record_run(path, meta):
    """Keep original timing and provenance on verified cache hits."""
    if path.exists():
        require(read(path)["sha"] == meta["sha"], "encoding record mismatch")
        return
    write(path, meta)


def encode_device(name, words):
    spec = MODELS[name]
    runtime = {
        p.name: digest(p)
        for p in RUNTIME.iterdir()
        if p.name == "llama-server" or p.suffix == ".dylib"
    }
    qs = {}
    for tag, idx, cap, batch in [
        ("language", 2, 8192, 24),
        ("dev", 0, 2048, 24),
        ("extra", 1, 2048, 12),
    ]:
        dest = SEM_OUT / name / tag
        with serving(name, cap, tag) as (req, p, meta):
            start = time.monotonic()
            q, m = cached(spec, words[idx], dest, req, cap, batch, runtime)
            meta.update(
                seconds=time.monotonic() - start,
                sha=m["matrix_sha"],
                source=process_provenance(),
            )
            if tag == "language":
                require(
                    m["truncated"] == {"1888": read(SEM_OUT / "8B-prefix.json")},
                    "Language truncation",
                )
            else:
                require(not m["truncated"], "KARL truncation")
            record_run(dest / "run.json", meta)
            qs[tag] = np.array(q)
        if tag == "language":
            score("language", qs[tag], name)
    for k in ["2", "3", "4", "bucket"]:
        score(
            k,
            qs["dev"] if k != "bucket" else np.concatenate([qs["dev"], qs["extra"]]),
            name,
        )
    report(NAMES[: NAMES.index(name) + 1])


def diagnose(name):
    out = {}
    for k in ["language", "2", "3", "4", "bucket"]:
        q = embeddings(name, k)
        rows = torch.load(SEM_OUT / (k + ".pt"), weights_only=False)[0]
        out[k] = diagnostics(rows, q, [1888] if k == "language" else [])
    write(SEM_OUT / f"{name}-geometry.json", out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    action, name = sys.argv[1:]
    provenance = process_provenance()
    if action == "diagnose":
        diagnose(name)
    elif action == "bench":
        words = inputs()[1]
        bench(name, words)
        if name == "8B":
            with serving(name, 8192, "prefix") as (req, _, meta):
                _, info = prefix(words[2][1888], req, 8192)
                write(SEM_OUT / "8B-prefix.json", info)
    elif action == "encode":
        require(name != "8B", "original cache is read only")
        encode_device(name, inputs()[1])
    else:
        raise ValueError(action)
    write(
        SEM_OUT / f"{name}-{action}.json"
        if action != "bench"
        else SEM_OUT / f"{name}-timing-source.json",
        provenance,
    )
