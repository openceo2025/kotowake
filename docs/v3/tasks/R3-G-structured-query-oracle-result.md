# R3-G — structured-query oracle result

Date: 2026-09-27
Contract: r3g-structured-oracle.1
Run: data/v3/r3g/run-1/
Status: **PASS_ONE_SHOT**

## Measured result

The one-shot run consumed only the independently pinned structured bundle.
Across 576 rows, every candidate-set, name-distribution, probability,
support/route, and Trace check passed; incomplete rows: 0.

| Split | Rows | Passed | Maximum probability delta vs reference | Candidate-count histogram |
|---|---:|---:|---:|---|
| train | 480 | 480 | 0.0 | 1: 216, 2: 209, 3: 49, 4: 6 |
| dev_tune | 96 | 96 | 0.0 | 1: 44, 2: 34, 3: 18 |

The singleton-only stop condition was false: 316/576 rows had multiple
candidates. This permitted the preregistered R3-H comparison to proceed.

## Artifact identity and audit boundary

| Artifact | SHA-256 |
|---|---|
| R2 manifest | 6fcb0aa7e5350de85198106a3244cf6149c4cdaddc46c1cc79f5f12bf88ad214 |
| G bundle manifest | a2502c7c32fd15fc084d4102c81c1051dbb8b35b3e345c02beef5fd9c443e799 |
| Runtime inputs | 6156b83c9c0956ba01d80d50238b59b4615accddd259121a318c3eab30d75de2 |
| Scorer gold | 8da39474b979c55923d679ba2b3a849ca7f9e6598142f4590e6d0208afec4053 |
| Saved predictions | d915054af4bd99f31d34eccdebbd3ec85ad4fda3c2ed3884188b23080f2efb2a |

The pre-run bundle/implementation review approved runtime/gold separation,
candidate generation, the R1 route, and the caller-pinned digest. The later
R3-H read-only audit confirmed G/H identities, row alignment, and the saved
G prediction commitment. That audit did not independently rescore G against
scorer gold; the 576/576 figure is the saved G run result.

## Interpretation

G starts from an already structured world and query. It does not parse
Japanese, train a model, estimate learned probabilities, or demonstrate
generalization. It establishes that the specified finite route/reference
implementation agrees on this sealed bundle. The result is not evidence of
natural-language understanding or product readiness.
