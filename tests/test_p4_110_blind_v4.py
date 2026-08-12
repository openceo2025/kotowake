"""Static custody and contract checks for the consumed blind-v4 package."""

from __future__ import annotations

import json
from pathlib import Path

from kotowake.v2.blind_eval import load_blind_manifest


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples" / "blind_v4"
LABEL = "kotowake-blind-v4-20260811-v1"
PUBLIC = PACKAGE / f"{LABEL}.public.jsonl"
MANIFEST = PACKAGE / f"{LABEL}.manifest.json"
METADATA = PACKAGE / "blind-v4.public.metadata.json"
REPORT = ROOT / "docs" / "reports" / "v2-p4-110-blind-v4.json"
RECEIPTS = ROOT / "docs" / "evaluation" / "blind-v4" / "receipts"


def _rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_blind_v4_contract_and_public_surface():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    public = _rows(PUBLIC)
    manifest = load_blind_manifest(MANIFEST)

    assert report["evaluation"] == "blind-v4"
    assert report["annotation_contract"] == "jir-annotation-contract.v1+R6"
    assert report["record_count"] == 350
    assert report["capability_counts"] == {level: 50 for level in ("L0", "L1", "L2", "L3", "L4", "L5", "L6")}
    assert report["pilot_release_decision"] == "not_approved"
    assert manifest["record_count"] == 350
    assert manifest["report_policy"] == "aggregate_only_no_example_failures"
    assert len(public) == 350
    assert all(set(row) == {"schema_version", "package_id", "id", "input"} for row in public)
    assert metadata["record_count"] == 350
    assert metadata["capability_counts"] == report["capability_counts"]
    assert max(metadata["template_counts"].values()) == 5
    assert all("gold_jir" not in row and "target_jir" not in row for row in metadata["rows"])


def test_blind_v4_one_shot_receipt_and_aggregate_result():
    receipts = sorted(RECEIPTS.glob("*.receipt.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    aggregate = report["aggregate"]

    assert receipt["status"] == "complete"
    assert receipt["package_id"] == report["aggregate"]["package_id"]
    assert aggregate["total"] == 350
    assert aggregate["content_match"] == 40
    assert aggregate["parse_ok"] == 345
    assert aggregate["valid_ok"] == 345
    assert report["one_shot"] is True
    assert report["blind_v3_opened"] is False
    assert report["gold_plaintext_written_to_repository"] is False
