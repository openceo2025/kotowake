from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_train_v6_rolecov import build_rows, load_rows, write_package  # noqa: E402
from kotowake.v2.eval_boundaries import load_boundary_manifest  # noqa: E402


def test_train_v6_rolecov_is_a_separate_valid_package(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    rows = build_rows(
        load_rows(root / "examples/v2_corpus_train_v5.jsonl"),
        load_rows(root / "examples/v2_corpus_train_rolecov_v1.jsonl"),
    )
    output = tmp_path / "train-v6.jsonl"
    manifest_path = tmp_path / "train-v6.boundary.json"
    write_package(rows, output, manifest_path)

    assert len(rows) == 2374
    assert output.exists()
    manifest = load_boundary_manifest(manifest_path)
    assert manifest.dataset_id == "active-train-v6-rolecov"
    assert manifest.record_count == 2374
    assert json.loads(output.read_text(encoding="utf-8").splitlines()[-1])["id"].startswith("rcq-v1-")
