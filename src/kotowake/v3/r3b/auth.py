"""Pinned prior-run identity checked before importing the GPU runner."""
import gzip
from hashlib import sha256
import json

from ..research_data.seal import load_split

IDENTITY = "24eb1dcb8533bf8e8157fd86fd38367b94687aae7baecd497cdca121efd85de1"
MANIFEST = "6fcb0aa7e5350de85198106a3244cf6149c4cdaddc46c1cc79f5f12bf88ad214"
CHECKPOINTS = (
    "28e3a2cb8748fd979989379b656bf44426c8452032b27ac177a5289053cd9695",
    "633b846543c18fd69853615f8d466e6ba86dde7e245159dc99d0b34c9b3e610a",
    "9371fa5d7820afb6b97c5be3857bd7fe69d0593c7538ed52f7d5cf3dce682489",
)
TUNE = (
    "373f1e81447483a66468d23df0d5c0c553d51f59a6d9c3580cdda72b6a5fe200",
    "d1c49e92c3eba52c16ef3c2e50fb03c7a4803d755ba567816526a287af7bdf82",
    "595288e4b7d0808688b67fb1fc29b4c58f320e0a41b2bc8ad100d98be6fd117a",
)


def authenticate(root):
    prior = root / "data/v3/r3/run-1"
    settings = json.loads((prior / "settings.json").read_bytes())
    if sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest() != IDENTITY:
        raise ValueError("R3 settings identity mismatch")
    for path, digest in settings["source"].items():
        if sha256((root / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError(f"R3 source changed: {path}")
    data = root / "data/v3/r2/v2"
    rows = {split: load_split(data, manifest_sha256=MANIFEST, split=split, purpose=purpose)
            for split, purpose in (("train", "training"), ("dev_tune", "calibration"))}
    if len(rows["train"]) != 480 or len(rows["dev_tune"]) != 96:
        raise ValueError("unexpected diagnostic row counts")
    caches = []
    for seed in range(3):
        directory = prior / f"seed-{seed}"
        if sha256((directory / "checkpoint.pt").read_bytes()).hexdigest() != CHECKPOINTS[seed]:
            raise ValueError("checkpoint mismatch")
        cache = directory / "tune-heads.json.gz"
        raw = gzip.decompress(cache.read_bytes()) if cache.exists() else (directory / "tune-heads.json").read_bytes()
        if sha256(raw).hexdigest() != TUNE[seed]:
            raise ValueError("tune heads mismatch")
        values = json.loads(raw)
        if len(values) != 96:
            raise ValueError("tune heads length mismatch")
        caches.append(values)
    return rows, caches
