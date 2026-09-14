"""Authentication order and custody tested with synthetic artifacts only."""
import gzip
from hashlib import sha256
import json

import pytest

from kotowake.v3.r3b import auth


def fixture(tmp_path, monkeypatch):
    prior = tmp_path / "data/v3/r3/run-1"
    prior.mkdir(parents=True)
    source = tmp_path / "source.py"
    source.write_bytes(b"# reference\n")
    settings = {"source": {"source.py": sha256(source.read_bytes()).hexdigest()}}
    (prior / "settings.json").write_text(json.dumps(settings))
    monkeypatch.setattr(auth, "IDENTITY", sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest())
    checkpoint = b"synthetic checkpoint, not a pickle"
    heads = json.dumps([{"complete": False}] * 96).encode()
    monkeypatch.setattr(auth, "CHECKPOINTS", (sha256(checkpoint).hexdigest(),)*3)
    monkeypatch.setattr(auth, "TUNE", (sha256(heads).hexdigest(),)*3)
    for seed in range(3):
        directory = prior / f"seed-{seed}"
        directory.mkdir()
        (directory / "checkpoint.pt").write_bytes(checkpoint)
        (directory / "tune-heads.json.gz").write_bytes(gzip.compress(heads))
    calls = []
    def load(directory, *, manifest_sha256, split, purpose):
        calls.append((split, purpose))
        return [{}] * (480 if split == "train" else 96)
    monkeypatch.setattr(auth, "load_split", load)
    return prior, source, calls


def test_only_training_and_calibration_are_requested(tmp_path, monkeypatch):
    _, _, calls = fixture(tmp_path, monkeypatch)
    rows, caches = auth.authenticate(tmp_path)
    assert calls == [("train", "training"), ("dev_tune", "calibration")]
    assert len(rows["train"]) == 480 and len(caches) == 3


def test_settings_forgery_fails_before_loading_data(tmp_path, monkeypatch):
    prior, _, calls = fixture(tmp_path, monkeypatch)
    (prior / "settings.json").write_text('{"source":{}}')
    with pytest.raises(ValueError, match="identity"):
        auth.authenticate(tmp_path)
    assert calls == []


def test_source_edit_fails_before_loading_data(tmp_path, monkeypatch):
    _, source, calls = fixture(tmp_path, monkeypatch)
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source changed"):
        auth.authenticate(tmp_path)
    assert calls == []


@pytest.mark.parametrize("filename", ["checkpoint.pt", "tune-heads.json.gz"])
def test_checkpoint_and_cache_tampering_rejected(tmp_path, monkeypatch, filename):
    prior, _, _ = fixture(tmp_path, monkeypatch)
    path = prior / "seed-2" / filename
    path.write_bytes(gzip.compress(b"[]") if filename.endswith(".gz") else b"forged")
    with pytest.raises(ValueError, match="mismatch"):
        auth.authenticate(tmp_path)
