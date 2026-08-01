# Safe override boundary and evaluation-v2 closeout

Date: 2026-08-01

## Decision

The shipping configuration remains the deterministic rule layer.  Its only
consumed Phase-A frozen measurement is 99/369 = 26.8%.  Neither historical NN
arm is authorized for production, and the new conservative override policy is
implemented but not enabled by default.

The N5 result does not prove that neural candidate ranking can never help.  It
proves that the two measured integrations and their old dev-calibrated
thresholds were unsafe: they repaired three rule failures per seed while
breaking 14--42 rule successes.  The old dev result of 0/29 breaks had a
one-sided 95% upper bound of about 9.8%, so it never established a low break
probability.

Matching a new dev set's marginal rule accuracy to the observed frozen 26.8%
would not repair this problem.  It would neither reproduce the conditional
error distribution nor the linguistic distribution, and it would feed a
consumed benchmark statistic back into development-set construction.

## Completed safeguards

### 1. Rule-only shipping default

`kotowake.v2.inference_policy` defines `rule_only` as the default production
mode.  `kotowake.v2.e2e` routes production candidates through that policy, and
the CLI also defaults to `rule_only`.

### 2. Corpus quality gate order

The tier rebuild applies schema, provenance, mechanical, review, duplicate,
and leakage gates before held-out assignment.  It preserved all 3,423 source
rows while moving 103 invalid dev rows, two duplicate dev rows, and two
duplicate train rows to quarantine.  The active exports are:

- train: `examples/v2_corpus_train_v3.jsonl`, 2,370 rows;
- dev: `examples/v2_corpus_dev_tierfix_v4.jsonl`, 366 rows.

The historical source was not overwritten.  Detailed evidence is in
`docs/reports/v2-corpus-tierfix-v4.md`.

### 3. Independently reviewed semantic-root data

Every final evaluation row was judged individually in a reviewer session
separate from its authoring session.  Approved rows are `evaluation_only` and
cannot enter the train tier.

| split | approved rows | use |
|---|---:|---|
| calibration | 1,187 | policy and threshold development |
| internal_test | 496 | one-shot safety release gate |
| blind_frozen_v2 | 180 | future final aggregate-only measurement |

The final calibration and consumed internal JSONL files remain valid under
`examples/evaluation_v2/20260801-v1/`.  The old 787-row blind partition does
not: tracked deterministic generators reproduce all 787 candidate IDs and
normalized inputs.  Encryption and independent semantic review did not create
blind custody, so package v1 is revoked and must never be scored.

The replacement blind pool was authored outside the checkout in a session
separate from its independent reviewer.  Of 210 candidates, 180 were accepted
and 30 were rejected for substantive errors: IF/ONLY_IF reversal or arguments
not supported by the Japanese text.  Only the accepted external-custody rows
were used in `examples/evaluation_v2/20260801-v2/`; no blind plaintext or
authoring recipe was written there.

### 4. Four-axis isolation

The materializer groups before measurement and rejects any duplicate on:

1. candidate ID;
2. normalized input;
3. `root_example_id`;
4. `ast_family_id`.

All 1,863 current rows are unique on all four axes.  Pairwise overlap between
calibration, internal, and the replacement blind set is zero, and overlap with
active train-v3, dev-v4, and the consumed Phase-A seal is zero.  The v2
self-hashed audit
commitment is:

```text
sha256:2ce8468ceea36a05e2d632e7f822bd825ae96dafaf77883ce3e0e4f1af68b7b8
```

The historical v1 materialization also had four-axis isolation.  That remains
valid evidence for calibration and the already-consumed internal test, but it
is not evidence of blind custody and does not rehabilitate the revoked v1
blind partition.

### 5. Conditional break/fix measurement

Historical N5 aggregate counts were re-expressed on their correct
denominators without reopening the old frozen gold.  Selector break rates
were 31.3--42.4% over 99 rule-correct cases; matcher break rates were
14.1--22.2%.  Every arm fixed 3/270 = 1.1% of rule-wrong cases and had negative
net gain.  Wilson intervals are recorded in
`docs/reports/v2-n5-conditional-safety.md`.

The fresh internal set was then consumed once with the current shipping policy
and no neural alternatives:

| quantity | result |
|---|---:|
| total | 496 |
| rule correct / wrong | 400 / 96 |
| overrides | 0 |
| breaks | 0/400 |
| fixes | 0/96 |
| exact one-sided 95% break upper bound | 0.746% |
| two-sided 95% Wilson break interval | 0--0.951% |
| two-sided 95% Wilson fix interval | 0--3.848% |

The 80.6% rule score on this deliberately stratified safety set is not a new
general benchmark and must not be compared directly with Phase-A's 26.8%.
The release decision is `false` because no override and no positive net gain
were observed.  Evidence and the immutable claim receipt are in
`docs/reports/v2-internal-test-v2-release.json` and
`docs/evaluation/internal-test-v2/receipts/`.

### 6. Conservative override gate

A model score alone cannot replace a valid rule result.  The opt-in gate opens
only when rule-side evidence says that the rule candidate is:

- empty;
- parse/validation/grounding-invalid;
- semantically unknown; or
- explicitly marked low-confidence by the rule layer itself.

After the gate opens, alternative candidates still require an ID, a finite
score in [0, 1], and a parsed, valid, grounded, non-unknown JIR.  Production
selection rejects `expected_jir`, so gold cannot enter the inference path.
Release additionally requires untouched-internal evidence, zero observed
breaks, an upper break bound at most 1%, at least one override, and positive
net gain.

### 7. Frozen succession

The old 369-row Phase-A set is hash-sealed as `state=consumed`; its N5 script
now refuses a second measurement before importing model code or reading the
dataset.

The first attempted successor, `kotowake-blind-v2-20260801-v1`, is revoked.
Repository generators reproduce its 685 public-seed rows plus 102 residual
rows exactly, for 787/787 reconstructible candidate IDs and inputs.  Its three
package artifacts and all non-empty v1 blind plaintext files were removed from
the checkout and archived externally.  The aggregate-only revocation evidence
is `docs/reports/v2-blind-v1-revocation.json`; it does not read or decrypt gold.

The custodian-attested replacement contains 180 independently approved,
external-custody rows:

- public inputs: `examples/blind_v2/kotowake-blind-v2-20260801-v3.public.jsonl`;
- encrypted gold: `examples/blind_v2/kotowake-blind-v2-20260801-v3.gold.enc`;
- self-hashed and HMAC-bound manifest:
  `examples/blind_v2/kotowake-blind-v2-20260801-v3.manifest.json`.

The package uses AES-256-CBC/PBKDF2 plus HMAC-SHA256.  Its external key is not
stored in the repository or manifest.  The reviewed-source commitment matches
the v2 materialization audit.  Public rows expose only package/schema IDs,
candidate ID, and Japanese input; no capability, root, AST-family,
specification reference, JIR, or answer is present.  Regenerating all five
tracked seed families produced zero overlap on candidate ID, normalized input,
semantic root, and AST family.  That four-axis audit is recomputed before seal
and HMAC-bound into the manifest.  Gold JIR is reparsed and its AST family is
recomputed rather than trusting candidate metadata.  The independent
non-decrypting audit is `docs/reports/v2-blind-v3-custody-audit.json`.  No
receipt exists in the fixed registry, so the package is sealed and unconsumed.

The earlier unconsumed schema-v2 prototype was moved to an external superseded
archive after review found that its manifest was not keyed and its receipt
directory was caller-selectable.  Schema v3 rejects v1/v2 manifests, pins the
active boundary policy, validates a versioned tracked-generator snapshot, and
authenticates package and receipt identity before receipt creation or gold
decryption.

This remains operational same-host custody, not adversarial isolation.  The
same Windows principal can technically access the external plaintext/key or
delete a local receipt.  Resistance to the key holder requires a different OS
principal, machine, or one-shot scoring service with an append-only registry.

## Next development cycle

Use only the visible calibration split to build or choose neural alternatives.
Because this internal set has now been consumed, a later NN release needs a
fresh independently reviewed internal successor.  Freeze the entire policy
before producing predictions for the current schema-v3 blind package.  Never
produce or score predictions against revoked v1 or superseded schema v2.
Consume v3 only once through the fixed registry for the final aggregate
measurement.

## Verification

- WSL2 test suite: `1201 passed`, with only two existing third-party SWIG
  deprecation warnings;
- `git diff --check`: passed;
- consumed Phase-A file hash:
  `c715a0e09d603f7e6ea38513a699692e825e0d33d86af8af64d6ca71dbba6865`,
  exactly matching its seal, with zero file diff;
- current materialization audit:
  `sha256:2ce8468ceea36a05e2d632e7f822bd825ae96dafaf77883ce3e0e4f1af68b7b8`;
- current public-custody audit:
  `sha256:2814a3d91370274a51c99b42b4e03c78840e491d8372313a26e4fb9d5d7bec03`;
- current blind public rows: 180; v1 non-empty blind plaintext rows/files remaining in
  the checkout: zero; schema-v3 one-run receipt: absent.
