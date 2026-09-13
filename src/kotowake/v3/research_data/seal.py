"""Versioned artifacts with caller-pinned manifest identity and role gates."""
from hashlib import sha256
import json
from pathlib import Path


def sha(data):
    return sha256(data).hexdigest()


def write_new(path, data):
    """Reproducible artifact generation: identical reruns allowed, no overwrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"refuse to overwrite existing artifact: {path.name}")
        return
    with path.open("xb") as handle:
        handle.write(data)


def load_split(directory, *, manifest_sha256, split, purpose):
    allowed = {"training": "train", "calibration": "dev_tune", "evaluation": "dev_eval"}
    if purpose not in allowed or allowed[purpose] != split:
        raise ValueError("split is not authorized for this purpose")
    directory = Path(directory)
    manifest_bytes = (directory / "manifest.json").read_bytes()
    if type(manifest_sha256) is not str or len(manifest_sha256) != 64 or sha(manifest_bytes) != manifest_sha256:
        raise ValueError("manifest differs from caller's trusted commitment")
    manifest = json.loads(manifest_bytes)
    if manifest["schema"] != "r2-manifest.1" or manifest["status"] != "SEALED_CONTROLLED_PILOT":
        raise ValueError("unsealed or wrong manifest")
    entry = manifest["splits"][split]
    # Do not permit manifest-supplied arbitrary paths.
    data = (directory / f"{split}.jsonl").read_bytes()
    if sha(data) != entry["sha256"] or len(data) != entry["bytes"]:
        raise ValueError("dataset byte commitment mismatch")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != entry["rows"] or any(r["split"] != split or r["review_status"] != "independently_reviewed" for r in rows):
        raise ValueError("row role/count/review mismatch")
    return rows
