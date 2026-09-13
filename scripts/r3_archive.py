"""Losslessly archive raw R3 predictions/traces without committing checkpoints."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from kotowake.v3.research_data.seal import write_new


def main():
    root = Path(__file__).resolve().parents[1]
    directory = root / "data/v3/r3/run-1"
    if not (directory / "metrics.json").is_file():
        raise ValueError("archive only after the completed measurement")
    entries = []
    for seed in (0, 1, 2):
        for name in ("predictions.json", "tune-heads.json"):
            path = directory / f"seed-{seed}" / name
            raw = path.read_bytes()
            compressed = gzip.compress(raw, mtime=0)
            if gzip.decompress(compressed) != raw:
                raise ValueError("archive roundtrip failure")
            write_new(path.with_suffix(path.suffix + ".gz"), compressed)
            entries.append({"path": str(path.relative_to(directory)), "bytes": len(raw),
                            "sha256": sha256(raw).hexdigest(), "gzip_bytes": len(compressed),
                            "gzip_sha256": sha256(compressed).hexdigest()})
    report = {"schema": "r3-archive.1", "entries": entries,
              "checkpoints": "local_only; hashes in each training.json",
              "restore": "decompress .json.gz beside archive; never overwrite a different existing file"}
    write_new(directory / "archive.json", (json.dumps(report, sort_keys=True, indent=2) + "\n").encode())
    print(json.dumps(report))


if __name__ == "__main__":
    main()
