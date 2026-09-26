"""Authenticate the pinned R3-E/R2 inputs and R3-F run attestation."""
from hashlib import sha256
import json
from pathlib import Path


E_HASHES = {
    "corpus-1/manifest.json": "ccda0264a0b65ae9a6becef34f333d7efe6f1112a4e814cf5b2d4e7045bd9f9f",
    "corpus-1/train.json": "4d7bf55a9baa11b8130b408277d6cf6aff49a6015278824fa7773c19bd5387c6",
    "corpus-1/dev_tune.json": "7d8dd5c226498ffff00fefaa238de70ba087945906497fa153b46df4190e47a2",
    "run-1/settings.json": "cce51648257f7c919db02c00f8ca05874a2b01ebf3568b6a86d2e5c9fca1ebd1",
    "run-1/summary.json": "1c8eb1a4f9e204a90b52ad384ff91a57c12fa84ea10b4973b62a49c3f28ddaa4",
    "run-1/training-complete.json": "02ce49420eea1c63776fb92b412b596392764f43a450139342c6929abee2d848",
    "run-1/seed-0/checkpoint.pt": "76c054611d5de52d7b2c31fe20c15f05d0ab59ac251f9b512edc7a5536a37df8",
    "run-1/seed-1/checkpoint.pt": "05454d2491b384f11abd11182ddab069e7390812abecdb6a7e97e1fe961d3af0",
    "run-1/seed-2/checkpoint.pt": "8044b48a6f5bd096ed063445f69722d49ccbaf098e3797b31dd602af45132154",
    "run-1/seed-0/report.json": "10229e7300a54d05703d0cf7c5c7ba2f598a892d817bb9a59c4afaf107ecc3d1",
    "run-1/seed-1/report.json": "99cb8f3c313d8574a812c50342db1eb10d665837a00faab43c349ce28fde95d5",
    "run-1/seed-2/report.json": "55da058e718d01b9428039d5cda83515d1e710308702cf0cb745c0ca8e367cd7",
    "run-1/seed-0/world-predictions.json": "1a9e44a2eba06bb5fe171247de1d78c79a04cff320044be73452e94d06d53349",
    "run-1/seed-1/world-predictions.json": "3512cd8084c34ac573576b60e7a340db0d89ca329ff366e92bfcd3d689b2a07f",
    "run-1/seed-2/world-predictions.json": "e0399e73188117cfcb1b26fd5b54a245042068eb7dd32464312e62568307f521",
}
R2_MANIFEST_SHA256 = "6fcb0aa7e5350de85198106a3244cf6149c4cdaddc46c1cc79f5f12bf88ad214"


def file_sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def payload(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def source_fingerprints(root: Path, *, preregistration_doc: str | None = None) -> dict[str, str]:
    paths = set((root / "src/kotowake/v3/r3f").glob("*.py"))
    paths.update((root / "scripts").glob("r3f_*.py"))
    paths.update((root / "tests/v3").glob("test_r3f_*.py"))
    paths.update({
        root / "src/kotowake/v3/r3e/model.py",
        root / "src/kotowake/v3/r3e/worlds.py",
        root / "src/kotowake/v3/r3b/auth.py",
        root / "src/kotowake/v3/research_data/seal.py",
    })
    contract = (root / preregistration_doc if preregistration_doc else
                root / "docs/v3/tasks/R3-F-opaque-identifiers.md")
    paths.add(contract)
    result = {}
    for path in sorted(paths):
        if not path.is_file():
            raise ValueError(f"missing reviewed source: {path}")
        relative = path.relative_to(root).as_posix()
        result[relative] = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if not result or not any(path.startswith("src/kotowake/v3/r3f/") for path in result):
        raise ValueError("R3-F source set is incomplete")
    return result


def source_fingerprints_v3(root: Path) -> dict[str, str]:
    """Fingerprint the immutable v3 preregistration, not the mutable result card."""
    return source_fingerprints(
        root,
        preregistration_doc="docs/v3/tasks/R3-F-v3-preregistered-remeasurement.md",
    )


def authenticate_e(root: Path) -> dict:
    """Check all pinned R3-E artifacts before any model/GPU import."""
    base = root / "data/v3/r3e"
    for relative, expected in E_HASHES.items():
        path = base / relative
        if file_sha(path) != expected:
            raise ValueError(f"R3-E SHA-256 mismatch: {relative}")

    settings = json.loads((base / "run-1/settings.json").read_bytes())
    if settings.get("contract") != "r3e-local-facts.1" or settings.get("torch") != "2.7.1+cu118":
        raise ValueError("unexpected R3-E run settings")
    for relative, expected in settings.get("source", {}).items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("unsafe R3-E source path")
        source = root / path
        if not source.is_file() or sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"R3-E source fingerprint mismatch: {relative}")

    manifest = json.loads((base / "corpus-1/manifest.json").read_bytes())
    if manifest.get("contract") != "r3e-local-facts.1":
        raise ValueError("unexpected R3-E corpus contract")
    rows = {}
    for split, expected_count in (("train", 224), ("dev_tune", 224)):
        rows[split] = json.loads((base / f"corpus-1/{split}.json").read_bytes())
        entry = manifest.get("splits", {}).get(split, {})
        if len(rows[split]) != expected_count or entry.get("rows") != expected_count:
            raise ValueError(f"R3-E {split} row count mismatch")
        ids = [row.get("row_id") for row in rows[split]]
        if len(set(ids)) != expected_count or any(row.get("split") != split for row in rows[split]):
            raise ValueError(f"R3-E {split} row identity mismatch")

    from ..r3e.data import payload as e_payload, schedule
    reports = []
    for seed in range(3):
        report = json.loads((base / f"run-1/seed-{seed}/report.json").read_bytes())
        batches = schedule(rows["train"], seed)
        batch_sha = sha256(e_payload(batches)).hexdigest()
        if report.get("seed") != seed or report.get("updates") != 2000 or report.get("batch_sha256") != batch_sha:
            raise ValueError(f"R3-E seed-{seed} schedule/report mismatch")
        reports.append(report)
    complete = json.loads((base / "run-1/training-complete.json").read_bytes())
    if complete.get("checkpoints") != [r["checkpoint_sha256"] for r in reports]:
        raise ValueError("R3-E checkpoint chain mismatch")
    return {"rows": rows, "reports": reports, "settings": settings, "manifest": manifest}


def authenticate_r2(root: Path) -> dict:
    from ..r3b.auth import MANIFEST, authenticate

    if MANIFEST != R2_MANIFEST_SHA256:
        raise ValueError("R2 authenticator differs from the pinned manifest")
    rows, _ = authenticate(root)
    docs = {}
    for split, count in (("train", 40), ("dev_tune", 8)):
        docs[split] = [row for row in rows[split] if row.get("variant") == "context_a"]
        if len(docs[split]) != count:
            raise ValueError(f"R2 {split} context_a count mismatch")
    if set(rows) != {"train", "dev_tune"}:
        raise ValueError("R2 authenticator exposed an unexpected split")
    return docs


def authenticate_inputs(root: Path) -> dict:
    """Authenticate E first; only then invoke the existing R2 boundary."""
    e = authenticate_e(root)
    r2 = authenticate_r2(root)
    return {"e": e, "r2_documents": r2}


def verify_run_review(root: Path, manifest_sha256: str, *, review_name: str = "review.json",
                      source: dict[str, str] | None = None, contract: str | None = None,
                      corpus_name: str | None = None, run_name: str | None = None) -> dict:
    path = root / "data/v3/r3f" / review_name
    review = json.loads(path.read_bytes())
    reviewer = review.get("reviewer")
    review_method = review.get("review_method")
    if (review.get("status") != "APPROVED_TO_RUN"
            or not isinstance(reviewer, str) or not reviewer.strip()
            or not isinstance(review_method, str) or not review_method.strip()
            or review.get("source") != (source if source is not None else source_fingerprints(root))
            or review.get("corpus_manifest_sha256") != manifest_sha256
            or review.get("r2_manifest_sha256") != R2_MANIFEST_SHA256):
        raise ValueError("missing or stale independent R3-F run review")
    if (contract is not None and review.get("contract") != contract
            or corpus_name is not None and review.get("corpus_name") != corpus_name
            or run_name is not None and review.get("run_name") != run_name):
        raise ValueError("R3-F review identity mismatch")
    return review
