"""Deterministic R3-F corpora derived from authenticated R3-E/R2 sources."""
from hashlib import sha256
import json
from pathlib import Path

from ..research_data.seal import write_new
from .auth import E_HASHES, R2_MANIFEST_SHA256, authenticate_inputs, payload
from .input import CANDIDATE_KEYS, encode, gold_key, rename_quotes


def save(path: Path, value) -> None:
    write_new(path, payload(value))


def _row(row: dict) -> dict:
    encoded = encode(row["text"])
    key = gold_key(row["gold"], encoded)
    return {
        "row_id": row["row_id"],
        "source_row_id": row["row_id"],
        "split": row["split"],
        "group": row["group"],
        "variant": row["variant"],
        "text": row["text"],
        "gold_key": list(key),
        "gold_index": CANDIDATE_KEYS.index(key),
    }


def _interventions(dev_rows: list[dict]) -> list[dict]:
    result = []
    for row in dev_rows:
        source = row["text"]
        original = encode(source)
        key = tuple(row["gold_key"])
        values = [quote.value for quote in original.quotes]
        for length in (1, 2, 4, 8):
            for direction, replacements in (
                ("forward", ("ア" * length, "オ" * length)),
                ("reverse", ("オ" * length, "ア" * length)),
            ):
                renamed = rename_quotes(source, replacements)
                encoded = encode(renamed)
                transported_gold = [key[0], replacements[key[1]], replacements[key[2]]]
                if gold_key(transported_gold, encoded) != key:
                    raise ValueError("intervention gold transport changed occurrence roles")
                result.append({
                    "row_id": f"{row['row_id']}:L{length}:{direction}",
                    "source_row_id": row["row_id"],
                    "split": "dev_tune",
                    "length": length,
                    "direction": direction,
                    "text": renamed,
                    "gold_key": list(key),
                    "gold_index": CANDIDATE_KEYS.index(key),
                    "source_values_sha256": sha256("\0".join(values).encode()).hexdigest(),
                })
    if len(result) != 224 * 8:
        raise ValueError("intervention count mismatch")
    counts = {(row["length"], row["direction"]): 0 for row in result}
    for row in result:
        counts[(row["length"], row["direction"])] += 1
    if any(value != 224 for value in counts.values()):
        raise ValueError("intervention condition balance mismatch")
    return result


def _documents(r2_documents: dict[str, list[dict]]) -> dict[str, list[dict]]:
    output = {}
    for split in ("train", "dev_tune"):
        output[split] = []
        for row in r2_documents[split]:
            # Keep only evidence text and scorer-only gold. Never copy query fields.
            output[split].append({
                "row_id": row["row_id"],
                "split": split,
                "text": row["text"],
                "gold_world": row["world"],
            })
    return output


def prepare(root: Path, *, corpus_name: str = "corpus-1", run_name: str = "run-1",
            contract: str = "r3f-opaque-identifiers.2", run_identity: str | None = None) -> dict:
    """Generate immutable experiment inputs; never overwrite an existing run."""
    root = Path(root)
    out = root / "data/v3/r3f"
    allowed = {
        ("corpus-1", "run-1", "r3f-opaque-identifiers.2", None),
        ("corpus-2", "run-2", "r3f-opaque-identifiers.3", "r3f-technical-remeasurement-1"),
    }
    if (corpus_name, run_name, contract, run_identity) not in allowed:
        raise ValueError("unsupported R3-F corpus/run identity")
    corpus_dir = out / corpus_name
    run_dir = out / run_name
    if corpus_dir.exists() or run_dir.exists():
        raise ValueError("R3-F corpus/run already exists; no automatic overwrite or retry")
    inputs = authenticate_inputs(root)
    train = [_row(row) for row in inputs["e"]["rows"]["train"]]
    dev = [_row(row) for row in inputs["e"]["rows"]["dev_tune"]]
    if len(train) != 224 or len(dev) != 224:
        raise ValueError("R3-E row count changed")
    interventions = _interventions(dev)
    documents = _documents(inputs["r2_documents"])

    raw_skeletons = {split: {encode(row["text"], opaque=True).model_text for row in rows}
                     for split, rows in (("train", train), ("dev_tune", dev))}
    intervention_raw_texts = {row["text"] for row in interventions}
    intervention_skeletons = {encode(row["text"], opaque=True).model_text for row in interventions}
    if ({split: len(values) for split, values in raw_skeletons.items()} != {"train": 4, "dev_tune": 4}
            or len(intervention_raw_texts) != 32 or len(intervention_skeletons) != 4):
        raise ValueError("pinned skeleton/input cardinality mismatch")
    if [len(documents[split]) for split in ("train", "dev_tune")] != [40, 8]:
        raise ValueError("R2 document count mismatch")

    artifacts = {
        "train.json": train,
        "dev_tune.json": dev,
        "interventions.json": interventions,
        "documents.json": documents,
    }
    split_records = {}
    for name, value in artifacts.items():
        raw = payload(value)
        save(corpus_dir / name, value)
        split_records[name] = {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}
    manifest = {
        "contract": contract,
        "source_artifacts": E_HASHES,
        "r2_manifest_sha256": R2_MANIFEST_SHA256,
        "files": split_records,
        "counts": {"train": len(train), "dev_tune": len(dev),
                   "interventions": len(interventions),
                   "documents_train": len(documents["train"]),
                   "documents_dev_tune": len(documents["dev_tune"])},
        "intervention_conditions": {f"L{length}_{direction}": 224
                                    for length in (1, 2, 4, 8)
                                    for direction in ("forward", "reverse")},
        "skeletons": {"train": 4, "dev_tune": 4,
                      "intervention_raw_texts": 32, "intervention_opaque_texts": 4},
        "independence_claim": False,
    }
    if run_identity is not None:
        manifest["run_identity"] = run_identity
    save(corpus_dir / "manifest.json", manifest)
    return {"manifest": manifest, "manifest_sha256": sha256(payload(manifest)).hexdigest(),
            "corpus_dir": corpus_dir}


def prepare_v3(root: Path) -> dict:
    """Create the separately identified technical remeasurement corpus."""
    return prepare(
        root,
        corpus_name="corpus-2",
        run_name="run-2",
        contract="r3f-opaque-identifiers.3",
        run_identity="r3f-technical-remeasurement-1",
    )
