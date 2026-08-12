# P4-107 M3 role selector v3

status: **fail**

rule-only baseline: 28.6% (20/70)

| arm | seed | gated content | logic | fix | break | gate open | role macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 28.6% | 28.6% | 0 | 0 | 0 | 91.4% |
| A | 1 | 28.6% | 28.6% | 0 | 0 | 0 | 100.0% |
| A | 2 | 28.6% | 28.6% | 0 | 0 | 0 | 100.0% |
| B | 0 | 55.7% | 55.7% | 19 | 0 | 19 | 98.6% |
| B | 1 | 94.3% | 94.3% | 46 | 0 | 49 | 94.2% |
| B | 2 | 34.3% | 34.3% | 4 | 0 | 4 | 97.1% |

The two arms share candidate sets, budget, seed policy, and threshold selection. The holdout was opened only after the receipt was claimed.
