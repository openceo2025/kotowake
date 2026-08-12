# P4-107 M3 role selector v3

status: **pass**

rule-only baseline: 28.6% (20/70)

| arm | seed | gated content | logic | fix | break | gate open | role macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 87.1% | 87.1% | 41 | 0 | 41 | 100.0% |
| A | 1 | 68.6% | 68.6% | 28 | 0 | 28 | 89.8% |
| A | 2 | 88.6% | 88.6% | 42 | 0 | 42 | 100.0% |
| B | 0 | 95.7% | 95.7% | 47 | 0 | 49 | 95.7% |
| B | 1 | 91.4% | 91.4% | 44 | 0 | 46 | 92.6% |
| B | 2 | 95.7% | 95.7% | 47 | 0 | 49 | 97.1% |

The two arms share candidate sets, budget, seed policy, and threshold selection. The holdout was opened only after the receipt was claimed.
