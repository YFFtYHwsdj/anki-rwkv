"""Pinned small-model assets. Fetch only on explicit request."""

import argparse
import hashlib
import io
import os
import sys
import zipfile
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

if not __package__:  # Also support importing from scripts/ or running directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from release.package.common.reference.weights_io import load_package
from release.package.w64.reference.small_model_recurrent import RecurrentModel

TAG = "rwkv-family-2026-11-28"
NAME = "rwkv-small-two-head"
URL = f"https://github.com/JSchoreels/anki-rwkv/releases/download/{TAG}/{NAME}.zip"
HASHES = {
    "architecture.json": "9bd41f1189dc0113277d371223ce805612aaec07101804160fe86312eed15de3",
    "weights.f32.bin": "379168c80e8d546ebac892adda49e9a012b71c92b44cf8c9f94d4202f2530c3c",
}


def _package():
    return Path(
        os.environ.get(
            "ANKI_RWKV_PACKAGE", Path.home() / ".cache" / "anki-rwkv" / TAG / NAME
        )
    )


def _fetch():
    with urlopen(URL, timeout=60) as response:
        archive = response.read()
    if (
        hashlib.sha256(archive).hexdigest()
        != "251c17d5dab1e45cdcde2872a3a4fd4a7601167043289fb276d962ccde670955"
    ):
        raise ValueError("unexpected SHA256 for " + URL)
    dest = _package()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        for name in (*HASHES, "WEIGHTS-NOTICE.md"):
            (dest / name).write_bytes(bundle.read(f"{NAME}/{name}"))


@lru_cache(maxsize=1)
def _model(directory):
    for name, digest in HASHES.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(
                f"{path}: run python -m scripts.text.text_backbone --fetch for research use"
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path}: not the pinned {TAG}/{NAME} release")
    return RecurrentModel(*load_package(directory))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        _fetch()
    _model(_package())
