# R3-H one-shot result

Date: 2026-09-27  
Contract: `r3h-oracle-routes.2`  
Status: **PASS; independent read-only result audit approved**

## Scope

R3-H compares three finite calculations over the sealed R3-G structured-oracle
bundle: independent `WORLD_REFERENCE`, one joint M1 factor over `(ref,name)`,
and the R1 candidate-mixture route. It does not parse Japanese, train a model,
estimate learned interpretation probabilities, or establish generalization.

The one-shot run is preserved at `data/v3/r3h/run-1/`. It was not rerun during
the result audit.

## Measured result

| Split | Rows | All routes pass | Incomplete | Same-name multi-ref ANSWER | Different-name multi-ref CLARIFY |
|---|---:|---:|---:|---:|---:|
| train | 480 | 480 | 0 | 47/47 | 217/217 |
| dev_tune | 96 | 96 | 0 | 8/8 | 44/44 |
| **Total** | **576** | **576** | **0** | **55/55** | **261/261** |

Maximum absolute probability differences against `WORLD_REFERENCE`:

- `JOINT_FACTOR`: `1.1102230246251565e-16` on each split (within `1e-12`).
- `R1_CANDIDATE_MIXTURE`: `0.0` on each split.
- Supports, reference sets, and ANSWER/CLARIFY routes agree on all 576 rows.
- All 576 joint traces are complete and use one factor with scope `(ref,name)`.
- Unresolved mass is zero. Total feasible assignments: 971; total assignments
  and factor cells: 1,942.

Candidate-count histogram across the bundle: 1 candidate: 260 rows; 2: 243;
3: 67; 4: 6. Thus the pre-run singleton-only stop condition was false.

## Artifact and independent audit

The H result reports `PASS`, 576 per-row results, and 480/96 split sizes. The
independent reviewer confirmed exact row/split alignment among G inputs,
predictions, and H outputs; all 21 recorded H code hashes; and the G/H input
and prediction commitments. The pinned G bundle manifest is
`a2502c7c32fd15fc084d4102c81c1051dbb8b35b3e345c02beef5fd9c443e799`, its
input SHA-256 is
`6156b83c9c0956ba01d80d50238b59b4615accddd259121a318c3eab30d75de2`, and
its saved prediction SHA-256 is
`d915054af4bd99f31d34eccdebbd3ec85ad4fda3c2ed3884188b23080f2efb2a`.
H predictions are 1,500,471 bytes / 576 rows with
SHA-256 `a7db8aec6660cf54adb996f817c6831ae47046fd0095251b3f75096d0b1a876b`,
matching both the stored commitment and result. The stored split aggregates
were recomputed from per-row results without mismatch. The H result's gold
digest matches the G manifest metadata; the reviewer did not inspect the gold
content. No failure artifact is present.

The reviewer did not independently rescore gold-dependent row flags from gold
contents. It did not open scorer-gold contents, R2 data, R3-F artifacts, or
protected evaluations; nor did it rerun inference, tests, or training. The
audit therefore confirms custody, arithmetic aggregation, routes, traces, and
internal consistency of saved comparisons, not an independent re-annotation of
the source-world gold.

## Conclusion

For this finite structured-oracle input, the three specified computation
routes agree within the registered tolerance, and the joint M1 trace is
complete. This is an arithmetic/implementation cross-check only. It is not
evidence of Japanese understanding, model learning, a learned-model advantage,
or product readiness. R3-F v3 passed only its fixed-template local-reader
gates; R3-H neither extends nor replaces that result.
