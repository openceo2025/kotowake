# V3-M2 Result — Fixed Role-Binding Representation Experiment

Status: **READY FOR INDEPENDENT REVIEW** (not accepted; no arm selected)

Task card: [V3-M2.md](V3-M2.md)

Accepted M1 predecessor: `f243ce5`

Implementation base commit: `7416306312c5c57b7c128208187ff099cd17284f`

Implementation commit: `2e2af0044cfba03e6d2bc82f84d86bce52e412a2`

Normative mathematical contract: `v3-math-core.3`

## Delivered scope

Implemented the fixed, standard-library-only comparison required by the M2
card:

- exact tensor-product role binding (`TPR`) with shape `(512, 8)`;
- phase-vector comparison arm (`PHASE_VSA`) with 2,048 complex coordinates;
- the same 4,096 binary64 real-scalar budget for both arms;
- typed registries and fail-closed atom/spec/encoding validation;
- canonical registry SHA-256 commitments that prevent a different predicate or
  constant registry from reusing the same ordinal codes silently;
- canonical `float.hex()` JSON encoding and strict decoding;
- a fixed opaque M0 corpus with 128 train and 64 dev-eval cases;
- binding-permutation, filler-swap, recovery, serialization, and
  cross-process reproducibility measurements;
- a no-input JSON CLI and its private digest-only reproducibility worker.

No training occurs. The train partition fixes the known candidate pools only.

## Fixed corpus

```text
all cases                    192
train                        128
dev_eval                      64
canonical atom overlap         0
train constant coverage       64 / 64
dev_eval constant coverage    64 / 64
train predicate coverage      42 / 42
dev_eval predicate coverage   42 / 42
shared roles                   7
shared sort                    1
```

The corpus uses opaque typed IDs only. It contains no Japanese, JIR, truth
label, dialogue state, model input, or protected evaluation example.

## Measured metrics

The canonical machine-readable result is
[V3-M2-metrics.json](V3-M2-metrics.json). All floating-point values below are
the exact `float.hex()` strings emitted by the fixed CLI.

| arm | seed | permutation | swaps changed | predicate top-1 | role top-1 | total top-1 | MRR | minimum margin | mean correct similarity | max contraction error | round-trip | subprocess |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| tpr | 0 | 151/151 | 64/64 | 64/64 | 292/292 | `0x1.0000000000000p+0` | `0x1.0000000000000p+0` | `0x1.0000000000000p+0` | `0x1.0000000000000p+0` | `0x0.0p+0` | true | true |
| tpr | 1 | 151/151 | 64/64 | 64/64 | 292/292 | `0x1.0000000000000p+0` | `0x1.0000000000000p+0` | `0x1.0000000000000p+0` | `0x1.0000000000000p+0` | `0x0.0p+0` | true | true |
| tpr | 2 | 151/151 | 64/64 | 64/64 | 292/292 | `0x1.0000000000000p+0` | `0x1.0000000000000p+0` | `0x1.0000000000000p+0` | `0x1.0000000000000p+0` | `0x0.0p+0` | true | true |
| phase_vsa | 0 | 151/151 | 64/64 | 64/64 | 292/292 | `0x1.0000000000000p+0` | `0x1.0000000000000p+0` | `0x1.2199f328420f7p-2` | `0x1.ac7749ec42942p-2` | null | true | true |
| phase_vsa | 1 | 151/151 | 64/64 | 64/64 | 292/292 | `0x1.0000000000000p+0` | `0x1.0000000000000p+0` | `0x1.14b4c8844315fp-2` | `0x1.ad257faf49a9dp-2` | null | true | true |
| phase_vsa | 2 | 151/151 | 64/64 | 64/64 | 292/292 | `0x1.0000000000000p+0` | `0x1.0000000000000p+0` | `0x1.1ed40c77cd3f8p-2` | `0x1.ac254655d703ep-2` | null | true | true |

The TPR hard gates all passed exactly. Phase-VSA results are measurements only;
their perfect top-1 result on this small fixed codebook is not a product claim
and does not select that arm.

## Verification

```text
M2 targeted suite              78 passed
representation compileall      passed
full official WSL2 suite     1858 passed, 2 known SWIG deprecation warnings
git diff --check               passed
implementation allowlist       passed; exactly 12 declared M2 paths
canonical metrics artifact     byte-identical to normal CLI stdout plus LF
independent pre-commit audit   passed after the recorded fixes
protected artifacts accessed   no
runtime dependencies added     no
v2 or M1 source changed         no
```

The source-boundary test confirms that representation source imports M0 types
only through `kotowake.v3.core.types`, with no direct M1, v2, old-vector,
NumPy, PyTorch, Transformers, JIR, ranker, or `expected_jir` dependency.

## Audit findings resolved before commit

The first implementation audit found that a spec identified only roles, seed,
arm, and budget. Two registries with identical role IDs but different
predicates or constants could therefore share ordinal codes. A separate
contract-only commit (`7416306`) fixed the exact registry commitment before the
implementation was changed. Both encoders now reject a serialized encoding
from such a foreign registry.

The audit also required the complete negative-test matrix for wrapper, tuple,
shape, finiteness, optional/incomplete atom, constructor mismatch, serializer,
zero-norm, and row-major placement paths. A final audit found that an extreme
hex exponent leaked `OverflowError`; it is now wrapped as
`EncodingFormatError` and has a regression test. The final pre-commit audit
reported no remaining contract deviation.

## Contract and stop flags

```text
contract changed before implementation    yes; isolated commit 7416306
contract changed by implementation         no
mathematical formula/threshold changed     no
TPR hard-stop condition reached            no
audit blocker left unresolved              no
arm selected                               no
M3 authorized                              no
```

## Files changed by the implementation commit

```text
docs/v3/tasks/V3-M2-metrics.json
scripts/evaluate_v3_m2.py
src/kotowake/v3/representation/__init__.py
src/kotowake/v3/representation/common.py
src/kotowake/v3/representation/evaluation.py
src/kotowake/v3/representation/phase_vsa.py
src/kotowake/v3/representation/synthetic.py
src/kotowake/v3/representation/tpr.py
tests/v3/test_m2_common.py
tests/v3/test_m2_experiment.py
tests/v3/test_m2_phase_vsa.py
tests/v3/test_m2_tpr.py
```

This result document is recorded separately so it can name the immutable
implementation commit.

## Limitations

M2 demonstrates deterministic role binding and recovery only on one fixed,
synthetic, opaque, typed corpus. It does **not** demonstrate Japanese
understanding, natural-language parsing, logical truth, uncertainty
calibration, factor inference, dialogue quality, generalization, or product
readiness. TPR is an exact finite reference under this fixture; phase-VSA is an
approximate bundled representation diagnostic. Neither arm is accepted or
selected here. A separate Sol/high review must accept or reject M2 and decide
whether an eligible representation may be used by M3.
