# Evaluation v2 isolation and blind-package contract

This contract replaces the practice of calibrating on a residual-only dev set
and then repeatedly consulting the same frozen benchmark.  It does not reopen
or supersede `examples/v2_eval_phaseA.jsonl`; that legacy set is consumed and
represented only by its hash-only seal and boundary manifest.

## Three different evaluation roles

The new pool is split by the connected components of `root_example_id` and
`ast_family_id`, before any review or model measurement:

| split | permitted use | gold visibility |
|---|---|---|
| `calibration` | threshold and policy selection | visible after independent review |
| `internal_test` | release gate; measure rule-correct breaks and rule-wrong fixes | visible to the evaluation harness, not used for tuning |
| `blind_frozen_v2` | future one-shot final measurement only | encrypted; aggregate output only |

These are three independent sets.  `internal_test` is not renamed or reused as
`blind_frozen_v2`.

The split is deterministic and group-aware.  Candidate ID, normalized input,
semantic root, and canonical AST family must be globally unique in the new
pool and pairwise disjoint across all three splits.  They must also be disjoint
from the supplied train, existing-dev, and consumed Phase-A manifests.

## Boundary evidence

Boundary manifests contain hashes, opaque IDs transformed with a domain hash,
counts, and derivation descriptions.  They contain no natural inputs or gold
JIR.  Every axis reports both unique and duplicate counts.

Durable manifests:

- `docs/evaluation/v2-boundaries/train-active-v3.boundary.json`
- `docs/evaluation/v2-boundaries/existing-dev-active-v4.boundary.json`
- `docs/evaluation/v2-boundaries/frozen-phaseA.boundary.json`

The frozen manifest is converted from
`docs/reports/v2-eval-phaseA-seal.json`.  Conversion does not read the legacy
dataset.  Its normalized-input representation remains exactly
`sha256(NFKC + collapsed whitespace)`, so the old commitment can be compared
without reconstructing input text.

## Authoring and independent review

`public_eval_seeds.py` expands only the public JIR format, architecture, and
L0-L6 capability specifications.  The initial 2,100 rows, the rule-safe
supplement, and the L1-L6 residual supplement are drafting candidates, not
accepted truth.  Independent per-row review made the visible calibration and
internal-test partitions usable for their intended roles.  It did **not** make
the generated blind partition secret: tracked deterministic code reproduced
all 787 of its candidate IDs and normalized inputs.  Therefore
`kotowake-blind-v2-20260801-v1` is compromised and revoked; it must never be
scored or cited as a blind result.

The current evaluation-v2 materialization contains:

```text
calibration       1,187
internal_test       496
blind_frozen_v2     180
```

The calibration set combines broad residual cases with an explicitly marked
rule-safe stratum.  It was not mixed to reproduce the legacy frozen set's
26.8% marginal score.  The internal test combines 400 pre-split rule-safe
roots with 96 L1-L6 roots that were not filtered through the converter.

The custodian-attested blind successor was authored under external custody in a
session separate from both repository-tracked generators and its reviewer.
The author supplied 210 L0-L6 cases.  Independent semantic review approved
180 and rejected 30: 12 IF/ONLY_IF reversals and 18 unsupported argument
additions.  Only the 180 approved rows were materialized and sealed.  The
external authoring recipe, review response, approved plaintext, and key are
not stored in the checkout.

Every draft begins with:

```text
review_status = pending
review_method = ""
review_actor_id = ""
review_session_id = ""
independence_basis = ""
corpus_tier = quarantine
```

Promotion requires a complete response covering every candidate.  The review
session must differ from the authoring session.  Confidence must be between 0
and 1, and each rejection must have a reason.  A missing verdict, unknown ID,
self-review session, or malformed field fails the entire operation closed.

No generated row is training data.  Approved rows are marked
`evaluation_only`; they are never exported through the train corpus path.

## Internal-test statistical capacity

The internal release gate separates:

- `rule_correct`: examples the deterministic rule layer already gets right;
- `rule_wrong`: examples on which a candidate override may produce a fix.

An internal dataset is statistically eligible only when independent review is complete and it has at
least 299 `rule_correct` examples plus at least one `rule_wrong` example.  With
zero observed breaks over 299 opportunities, the rule of three gives a 95%
upper bound below approximately 1%.  This capacity check is aggregate-only and
does not emit example IDs.

The model gate must report breaks over `rule_correct` and fixes over
`rule_wrong` separately.  Aggregate accuracy cannot substitute for zero
breaks.

The v1 internal test was measured once with the shipping rule-only policy and
no neural alternatives.  It contained 400 rule-correct and 96 rule-wrong
examples.  There were zero overrides, zero breaks, and zero fixes.  The exact
one-sided 95% upper bound after 0/400 breaks is 0.746%.  Because no override or
positive net gain was observed, the override release decision is `false`.
This is safety evidence for the current rule-only shipment, not evidence that
an NN improves it, and the internal set is now consumed.

## Blind-frozen-v2 package

Independent review is necessary but not sufficient for a blind package.
Inputs and targets must originate under external custody and must not be
reproducible from repository-tracked code, specifications, seeds, or
deterministic generators.  The sealing API rejects in-repository candidate
paths even when Git ignores them, rejects known tracked-generator provenance,
and requires a self-hashed materialization/custody audit bound to the exact
external source hash and count.

Package schema v3 also recomputes the source AST family and mechanical checks,
compares all four isolation axes against a versioned snapshot of every tracked
evaluation generator, pins the active train/dev/Phase-A boundaries, and binds
the complete manifest with a domain-separated HMAC.  Candidate-supplied family
IDs, mechanical flags, or unkeyed manifest edits are not trusted.

Only independently approved `blind_frozen_v2` rows that pass those custody
checks can be sealed.  The package contains:

- public JSONL inputs;
- an AES-256-CBC/PBKDF2 encrypted gold JSONL payload;
- an HMAC-SHA256 authentication tag;
- SHA-256 commitments to public inputs, ciphertext, plaintext gold, reviewed
  source rows, the materialization audit, and all three boundary manifests;
- a self-hashed manifest;
- a deterministic receipt filename.

The passphrase lives in a restrictive, exclusive-created file outside the
repository.  Neither its value nor its absolute path appears in the manifest.
The suggested custodian location is outside the checkout; the CLI reports only
the key filename and never its contents.

Authoritative public rows expose only `schema_version`, `package_id`, `id`,
and `input`.  Capability, semantic root, AST-family hash, specification
reference, JIR, and answer remain non-public because they can leak target
structure.  A reconstructible package is revoked even if its ciphertext and
cryptographic commitments are valid.

The operational one-run evaluator verifies every commitment and prediction ID
before it atomically creates a receipt in the repository's fixed registry.  It
then decrypts gold only in memory, prints
aggregate metrics, and records the aggregate report in the receipt.  It never
writes decrypted gold or per-example errors.  A second invocation against the
same fixed registry fails because the receipt already exists.

Local receipts cannot defend against a custodian deleting the receipt or using
a different directory.  Operationally, the receipt directory must therefore
be append-only and retained with the release evidence.

This is operational same-host custody, not adversarial OS isolation.  The
current Codex/Claude process runs as the same Windows user that owns the
external plaintext and key, so instructions and custodian discipline still
matter.  A benchmark that must resist the key holder requires a different OS
principal, machine, or scoring service with an append-only receipt store.

## Reproducible commands

Run in WSL2.  The first three commands reproduce public drafting and boundary
mechanics only; none opens the frozen JSONL.  Any `blind_frozen_v2` rows emitted
from a tracked public spec are non-authoritative probes and cannot be sealed.
They may be used only for visible diagnostics.

```bash
.venv/bin/python scripts/eval_v2_dataset.py draft-spec \
  --output data/evaluation_v2/public-spec-draft.json

.venv/bin/python scripts/eval_v2_dataset.py import-phase-a-seal \
  --seal docs/reports/v2-eval-phaseA-seal.json \
  --output data/evaluation_v2/boundaries/frozen-phaseA.boundary.json

.venv/bin/python scripts/eval_v2_dataset.py build \
  --spec data/evaluation_v2/public-spec-draft.json \
  --train-manifest docs/evaluation/v2-boundaries/train-active-v3.boundary.json \
  --existing-dev-manifest docs/evaluation/v2-boundaries/existing-dev-active-v4.boundary.json \
  --frozen-manifest docs/evaluation/v2-boundaries/frozen-phaseA.boundary.json \
  --output-directory data/evaluation_v2/pending
```

The custodian-attested blind authoring and review occur outside the checkout.  After
the independent reviewer returns a complete response, apply it with the
`review` subcommand, then materialize the exact external approved source with
the visible calibration/internal sources and all three active boundary
manifests.  The resulting audit commits to the external source without exposing
its path.  The unsealed approved blind candidate file remains custodian-only
and must not be committed.

Create a fresh external key and seal the same reviewed source against that
materialization audit:

```bash
.venv/bin/python scripts/materialize_eval_v2.py \
  --calibration \
    data/evaluation_v2/reviewed/calibration/calibration.approved.jsonl \
    data/evaluation_v2/supplement_v2/reviewed/calibration/calibration.approved.jsonl \
    data/evaluation_v2/residual_supplement/reviewed/calibration/calibration.approved.jsonl \
  --internal-test \
    data/evaluation_v2/supplement_v2/reviewed/internal/internal_test.approved.jsonl \
    data/evaluation_v2/residual_supplement/reviewed/internal/internal_test.approved.jsonl \
  --blind-frozen-v2 /custodian/path/blind_frozen_v2.approved.jsonl \
  --train-manifest docs/evaluation/v2-boundaries/train-active-v3.boundary.json \
  --existing-dev-manifest docs/evaluation/v2-boundaries/existing-dev-active-v4.boundary.json \
  --frozen-manifest docs/evaluation/v2-boundaries/frozen-phaseA.boundary.json \
  --output-directory examples/evaluation_v2/20260801-v2 \
  --dataset-id kotowake-evaluation-v2-20260801-v2

.venv/bin/python scripts/blind_v2.py keygen \
  --key-file /external/path/blind-v2-20260801-v3.key

.venv/bin/python scripts/blind_v2.py seal \
  --candidates /custodian/path/blind_frozen_v2.approved.jsonl \
  --train-manifest docs/evaluation/v2-boundaries/train-active-v3.boundary.json \
  --existing-dev-manifest docs/evaluation/v2-boundaries/existing-dev-active-v4.boundary.json \
  --frozen-manifest docs/evaluation/v2-boundaries/frozen-phaseA.boundary.json \
  --materialization-audit examples/evaluation_v2/20260801-v2/materialization-audit.json \
  --key-file /external/path/blind-v2-20260801-v3.key \
  --output-directory examples/blind_v2 \
  --package-label kotowake-blind-v2-20260801-v3
```

The tracked final handoff consists of reviewed calibration/internal-test JSONL,
their audit, and the blind package's public inputs, encrypted gold, manifest,
and non-secret custody audits.  Authoring code or specifications capable of
reconstructing blind targets, the key, and unsealed blind gold never enter the
repository.  A fresh successor always uses a fresh package label and key; the
revoked v1 rows must not be resealed.

## Historical v1 and current sealed artifacts

- Historical v1 materialization retained for valid calibration and consumed
  internal-test evidence: `examples/evaluation_v2/20260801-v1/`
- Internal one-shot report: `docs/reports/v2-internal-test-v2-release.json`
- v1 revocation proof: `docs/reports/v2-blind-v1-revocation.json`
- Current materialization: `examples/evaluation_v2/20260801-v2/`
- Blind public input: `examples/blind_v2/kotowake-blind-v2-20260801-v3.public.jsonl`
- Blind encrypted gold: `examples/blind_v2/kotowake-blind-v2-20260801-v3.gold.enc`
- Blind manifest: `examples/blind_v2/kotowake-blind-v2-20260801-v3.manifest.json`
- Public custody audit: `docs/reports/v2-blind-v3-custody-audit.json`

The revoked v1 package artifacts and all non-empty v1 blind plaintext files
were removed from the checkout and retained only in the custodian's external
revocation archive.  The current schema-v3 package contains 180 rows.  Its deterministic
receipt does not exist, so this custodian-attested successor remains sealed
and unconsumed.  An earlier unconsumed schema-v2 package was superseded and
moved outside the checkout before this HMAC-bound schema-v3 package was made
current.
