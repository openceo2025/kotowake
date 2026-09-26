"""Pinned, scorer-separated R3-G inputs derived only from R2 train/dev_tune."""

from hashlib import sha256
import json
from pathlib import Path

from ..research_data.seal import load_split, write_new
from .route import enumerate_targets, validate_world_query

R2_MANIFEST_SHA256 = "6fcb0aa7e5350de85198106a3244cf6149c4cdaddc46c1cc79f5f12bf88ad214"
# Independently reviewed corpus-1 manifest commitment (2026-09-27).
TRUSTED_R3G_MANIFEST_SHA256 = "a2502c7c32fd15fc084d4102c81c1051dbb8b35b3e345c02beef5fd9c443e799"
CONTRACT = "r3g-structured-oracle.1"
EXPECTED_SPLITS = {"train": 480, "dev_tune": 96}


def _canonical(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def _jsonl(rows: list[dict]) -> bytes:
    return b"".join(_canonical(row) for row in rows)


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _load_r2_rows(root: Path) -> dict[str, list[dict]]:
    source = root / "data/v3/r2/v2"
    rows = {
        "train": load_split(source, manifest_sha256=R2_MANIFEST_SHA256,
                            split="train", purpose="training"),
        "dev_tune": load_split(source, manifest_sha256=R2_MANIFEST_SHA256,
                               split="dev_tune", purpose="calibration"),
    }
    if len(rows["train"]) != 480 or len(rows["dev_tune"]) != 96:
        raise ValueError("unexpected R2 train/dev_tune row counts")
    return rows


def prepare_bundle(root: Path) -> dict:
    """Build immutable oracle inputs and a scorer-only gold sidecar."""
    root = Path(root)
    rows_by_split = _load_r2_rows(root)
    inputs: list[dict] = []
    scorer: list[dict] = []
    split_counts = {}
    seen_ids: set[str] = set()
    for split in ("train", "dev_tune"):
        rows = rows_by_split[split]
        roots = {row["root_id"] for row in rows}
        families = {row["family_id"] for row in rows}
        split_counts[split] = {"rows": len(rows), "root_count": len(roots), "family_count": len(families)}
        for row in rows:
            if type(row.get("row_id")) is not str or not row["row_id"].strip() or row["row_id"] in seen_ids:
                raise ValueError("R2 source row IDs must be nonempty and globally unique")
            if row.get("split") != split:
                raise ValueError("R2 row split differs from authenticated split")
            entity_ids, edges, _, _ = validate_world_query(row.get("world"), row.get("query"))
            enumerate_targets(entity_ids, edges, row["query"])
            seen_ids.add(row["row_id"])
            inputs.append({"row_id": row["row_id"], "split": split,
                           "world": row["world"], "query": row["query"]})
            gold = row["gold"]
            expected_gold = {"accepted_refs", "answer_sort", "names", "needs_clarification", "probabilities"}
            if type(gold) is not dict or set(gold) != expected_gold or gold["answer_sort"] != "name":
                raise ValueError("R2 gold does not match the expected name-answer contract")
            scorer.append({"row_id": row["row_id"], "gold": {
                "accepted_refs": gold["accepted_refs"],
                "names": gold["names"],
                "probabilities": gold["probabilities"],
                "needs_clarification": gold["needs_clarification"],
            }})

    input_bytes, gold_bytes = _jsonl(inputs), _jsonl(scorer)
    manifest = {
        "schema": CONTRACT,
        "source_manifest_sha256": R2_MANIFEST_SHA256,
        "splits": split_counts,
        "files": {
            "inputs.jsonl": {"rows": len(inputs), "bytes": len(input_bytes), "sha256": _sha(input_bytes)},
            "gold.jsonl": {"rows": len(scorer), "bytes": len(gold_bytes), "sha256": _sha(gold_bytes)},
        },
        "runtime_fields": ["row_id", "split", "world", "query"],
        "scorer_fields": ["row_id", "gold.accepted_refs", "gold.names",
                          "gold.probabilities", "gold.needs_clarification"],
    }
    manifest_bytes = _canonical(manifest)
    directory = root / "data/v3/r3g/corpus-1"
    write_new(directory / "inputs.jsonl", input_bytes)
    write_new(directory / "gold.jsonl", gold_bytes)
    write_new(directory / "manifest.json", manifest_bytes)
    return {"manifest_sha256": _sha(manifest_bytes), "manifest": manifest}


def _load_manifest(root: Path, expected_sha256: str) -> tuple[dict, bytes, Path]:
    directory = Path(root) / "data/v3/r3g/corpus-1"
    raw = (directory / "manifest.json").read_bytes()
    if _sha(raw) != expected_sha256:
        raise ValueError("R3-G manifest differs from caller-pinned digest")
    manifest = json.loads(raw)
    if (type(manifest) is not dict
            or set(manifest) != {"schema", "source_manifest_sha256", "splits", "files",
                                 "runtime_fields", "scorer_fields"}
            or manifest.get("schema") != CONTRACT
            or manifest.get("source_manifest_sha256") != R2_MANIFEST_SHA256):
        raise ValueError("R3-G manifest contract/source mismatch")
    if set(manifest["splits"]) != set(EXPECTED_SPLITS) or set(manifest["files"]) != {"inputs.jsonl", "gold.jsonl"}:
        raise ValueError("R3-G manifest split/file inventory mismatch")
    for split, expected_rows in EXPECTED_SPLITS.items():
        part = manifest["splits"][split]
        if (type(part) is not dict or set(part) != {"rows", "root_count", "family_count"}
                or part["rows"] != expected_rows
                or any(type(part[key]) is not int or part[key] < 0 for key in ("root_count", "family_count"))):
            raise ValueError("R3-G manifest split inventory is malformed")
    for identity in manifest["files"].values():
        if (type(identity) is not dict or set(identity) != {"rows", "bytes", "sha256"}
                or any(type(identity[key]) is not int or identity[key] < 0 for key in ("rows", "bytes"))
                or type(identity["sha256"]) is not str or len(identity["sha256"]) != 64):
            raise ValueError("R3-G manifest file identity is malformed")
    if any(manifest["files"][name]["rows"] != sum(EXPECTED_SPLITS.values())
           for name in ("inputs.jsonl", "gold.jsonl")):
        raise ValueError("R3-G manifest file row count mismatch")
    return manifest, raw, directory


def load_runtime_inputs(root: Path, *, expected_sha256: str | None = None) -> tuple[list[dict], dict]:
    """Authenticate and read runtime fields only; never open scorer gold."""
    pinned = TRUSTED_R3G_MANIFEST_SHA256 if expected_sha256 is None else expected_sha256
    if pinned == "UNPINNED":
        raise ValueError("R3-G bundle is not independently reviewed and pinned")
    manifest, _, directory = _load_manifest(root, pinned)
    raw = (directory / "inputs.jsonl").read_bytes()
    identity = manifest["files"]["inputs.jsonl"]
    if _sha(raw) != identity["sha256"] or len(raw) != identity["bytes"]:
        raise ValueError("R3-G runtime input commitment mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != identity["rows"]:
        raise ValueError("R3-G runtime input count mismatch")
    required = {"row_id", "split", "world", "query"}
    if any(type(row) is not dict or set(row) != required for row in rows):
        raise ValueError("R3-G runtime row contains missing or forbidden fields")
    if any(type(row["row_id"]) is not str or not row["row_id"].strip()
           or type(row["split"]) is not str or row["split"] not in EXPECTED_SPLITS for row in rows):
        raise ValueError("R3-G runtime row ID/split is invalid")
    counts = {split: sum(row["split"] == split for row in rows) for split in EXPECTED_SPLITS}
    if counts != EXPECTED_SPLITS or counts != {split: manifest["splits"][split]["rows"] for split in counts}:
        raise ValueError("R3-G runtime split counts mismatch")
    if len({row["row_id"] for row in rows}) != len(rows):
        raise ValueError("R3-G runtime row IDs are not unique")
    return rows, manifest


def load_scorer_gold(root: Path, *, expected_sha256: str | None = None) -> tuple[list[dict], dict]:
    """Read gold only after the caller has persisted every prediction."""
    pinned = TRUSTED_R3G_MANIFEST_SHA256 if expected_sha256 is None else expected_sha256
    if pinned == "UNPINNED":
        raise ValueError("R3-G bundle is not independently reviewed and pinned")
    manifest, _, directory = _load_manifest(root, pinned)
    raw = (directory / "gold.jsonl").read_bytes()
    identity = manifest["files"]["gold.jsonl"]
    if _sha(raw) != identity["sha256"] or len(raw) != identity["bytes"]:
        raise ValueError("R3-G scorer gold commitment mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != identity["rows"] or any(set(row) != {"row_id", "gold"} for row in rows):
        raise ValueError("R3-G scorer gold shape/count mismatch")
    for row in rows:
        gold = row["gold"]
        if (type(row["row_id"]) is not str or not row["row_id"].strip()
                or type(gold) is not dict
                or set(gold) != {"accepted_refs", "names", "probabilities", "needs_clarification"}
                or type(gold["accepted_refs"]) is not list
                or any(type(value) is not str or not value for value in gold["accepted_refs"])
                or len(set(gold["accepted_refs"])) != len(gold["accepted_refs"])
                or type(gold["names"]) is not list
                or any(type(value) is not str or not value for value in gold["names"])
                or len(set(gold["names"])) != len(gold["names"])
                or type(gold["probabilities"]) is not list
                or len(gold["probabilities"]) != len(gold["names"])
                or type(gold["needs_clarification"]) is not bool):
            raise ValueError("R3-G scorer gold fields are malformed")
        for pair in gold["probabilities"]:
            if (type(pair) is not list or len(pair) != 2
                    or any(type(value) is not int for value in pair) or pair[0] < 0 or pair[1] <= 0):
                raise ValueError("R3-G scorer probability must be a nonnegative rational pair")
    if len({row["row_id"] for row in rows}) != len(rows):
        raise ValueError("R3-G scorer gold row IDs are not unique")
    return rows, manifest
