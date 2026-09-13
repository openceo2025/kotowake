"""Build only new versioned R2 files after independent template approval."""
from pathlib import Path
import json
import math

from kotowake.v3.research_data.generate import draft_rows, encoded
from kotowake.v3.research_data.audit import audit_rows, gold
from kotowake.v3.research_data.experiment import SPEC
from kotowake.v3.research_data.seal import sha, write_new


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v3/r2"
OUTPUT = DATA / "v2"  # Preserve preliminary root-level artifacts; never overwrite.


def source_sha(relative):
    return sha((ROOT / relative).read_bytes().replace(b"\r\n", b"\n"))


def validate_resource(resource):
    if (resource["schema"] != "r2-resource-probe.1" or type(resource["updates"]) is not int
            or resource["updates"] != 3 or resource["synthetic_only"] is not True
            or resource["spec_sha256"] != sha(encoded(SPEC))
            or resource["probe_script_lf_sha256"] != source_sha("scripts/r2_resource_probe.py")
            or type(resource["batch"]) is not int or resource["batch"] != SPEC["training"]["batch"]
            or type(resource["input_bytes"]) is not int
            or resource["input_bytes"] != SPEC["encoder"]["max_bytes_including_bos_eos"]
            or type(resource["seconds"]) not in (int, float) or not math.isfinite(resource["seconds"])
            or not 0 < resource["seconds"] <= SPEC["training"]["wall_seconds_per_seed_arm"]
            or any(type(resource[k]) is not int or resource[k] <= 0 for k in ("peak_allocated_bytes", "peak_reserved_bytes"))
            or resource["peak_allocated_bytes"] > resource["peak_reserved_bytes"]
            or resource["peak_reserved_bytes"] > SPEC["training"]["max_vram_bytes"]):
        raise ValueError("resource preflight failed")


def build():
    from kotowake.v3.research_data.surface_review import review_surface
    approval_bytes = (DATA / "surface-approval.json").read_bytes()
    approval = json.loads(approval_bytes)
    if (approval["schema"] != "r2-surface-approval.1" or approval["status"] != "PASS"
            or approval["reviewer"] == "root" or approval["hash_normalization"] != "utf8_lf"
            or approval["generator_sha256"] != source_sha("src/kotowake/v3/research_data/generate.py")
            or approval["reviewer_sha256"] != source_sha("src/kotowake/v3/research_data/surface_review.py")):
        raise ValueError("independent template approval missing or stale")
    resource_bytes = (DATA / "resource-probe-v2.json").read_bytes()
    resource = json.loads(resource_bytes)
    validate_resource(resource)
    rows = draft_rows()
    for row in rows:
        issues = review_surface(row)
        if issues:
            raise ValueError(f"quarantine: {row['row_id']}: {issues}")
        row["gold"] = gold(row["world"], row["query"])
        row["review_status"] = "independently_reviewed"
        row["review_method"] = "independent_template_semantics_and_independent_surface_roundtrip"
    audit = audit_rows(rows)
    outputs = {}
    payloads = {}
    for split in ("train", "dev_tune", "dev_eval"):
        selected = [r for r in rows if r["split"] == split]
        data = b"".join(encoded(r) + b"\n" for r in selected)
        payloads[split + ".jsonl"] = data
        outputs[split] = {"sha256": sha(data), "bytes": len(data), "rows": len(selected), "families": audit["by_split"][split]["families"]}
    review = {"schema": "r2-review.1", "rows_checked": len(rows), "errors": 0,
              "approval_sha256": sha(approval_bytes), "scope": approval["scope"]}
    payloads["audit.json"] = encoded(audit) + b"\n"
    payloads["review.json"] = encoded(review) + b"\n"
    sources = ["generate.py", "world_reference.py", "surface_review.py", "audit.py", "adapter.py", "experiment.py", "seal.py"]
    manifest = {"schema": "r2-manifest.1", "status": "SEALED_CONTROLLED_PILOT", "splits": outputs,
                "comparison": SPEC, "sources_lf_sha256": {f: source_sha("src/kotowake/v3/research_data/" + f) for f in sources},
                "contract_lf_sha256": source_sha("docs/v3/tasks/R2-contrastive-data.md"),
                "approval_sha256": sha(approval_bytes), "resource_probe_sha256": sha(resource_bytes),
                "audit_sha256": sha(payloads["audit.json"]), "review_sha256": sha(payloads["review.json"])}
    payloads["manifest.json"] = encoded(manifest) + b"\n"
    # Validate all existing targets before any writes; never partially overwrite.
    for name, data in payloads.items():
        path = OUTPUT / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"refuse to replace existing {name}")
    for name, data in payloads.items():
        write_new(OUTPUT / name, data)
    print(json.dumps({"rows": len(rows), "audit": audit, "manifest_sha256": sha(payloads["manifest.json"])}, ensure_ascii=False))


if __name__ == "__main__":
    build()
