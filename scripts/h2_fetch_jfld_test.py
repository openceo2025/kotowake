"""Fetch the JFLD public test split once, verified against the pinned manifest.

The v2 materializer refuses external-only splits by design; that guard stays.
This script exists because the owner permitted the download on 2026-12-08 for
the H2 external comparison. It writes the files under
data/benchmarks/jfld/external/ and a custody record. It never parses or prints
their contents: the test is measured once, at the end, and is never used for
prompt tuning, rules, dictionaries or training.
"""

from datetime import datetime, timezone
import json
from pathlib import Path

from kotowake.v2.fld.manifest import load_manifest, verify_artifact
from kotowake.v2.fld.materialize import _write_verified_download


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    manifest = load_manifest(root / "data/benchmarks/jfld/manifest.json")
    destination_root = root / "data/benchmarks/jfld/external"
    records = []
    for item in manifest.files:
        if item.split != "test" or item.split not in manifest.external_only_splits:
            continue
        destination = destination_root / item.path
        if destination.is_file():
            check = verify_artifact(destination, item)
            if not check.ok:
                raise SystemExit(f"existing file fails verification, not overwritten: {item.path}")
            status = "already_verified"
        else:
            status = _write_verified_download(item, destination).status
        records.append({"config": item.config, "path": item.path, "size": item.size, "sha256": item.sha256,
                        "status": status})
        print(item.config, status, item.size)
    custody = destination_root / "custody.json"
    if not custody.exists():
        custody.write_text(json.dumps({
            "dataset": manifest.dataset, "revision": manifest.dataset_revision,
            "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "permission": "owner, 2026-12-08: external benchmark download permitted",
            "files": records, "contents_opened": False,
            "rule": "external comparison only: measure once at the end with a fixed method; "
                    "no prompt tuning, rules, dictionaries or training from these files",
        }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("custody:", custody.relative_to(root))
