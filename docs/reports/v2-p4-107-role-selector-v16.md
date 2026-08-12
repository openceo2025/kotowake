# P4-107 M3 role selector v3

status: **fail**

rule-only baseline: 28.6% (20/70)

| arm | seed | gated content | logic | fix | break | gate open | role macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 28.6% | 65.7% | 0 | 0 | 0 | 77.2% |
| A | 1 | 28.6% | 65.7% | 0 | 0 | 0 | 70.0% |
| A | 2 | 28.6% | 65.7% | 0 | 0 | 0 | 78.9% |
| B | 0 | 28.6% | 65.7% | 0 | 0 | 0 | 93.0% |
| B | 1 | 28.6% | 65.7% | 0 | 0 | 0 | 81.7% |
| B | 2 | 28.6% | 65.7% | 0 | 0 | 0 | 82.7% |

The two arms share candidate sets, budget, seed policy, and threshold selection. The holdout was opened only after the receipt was claimed.
