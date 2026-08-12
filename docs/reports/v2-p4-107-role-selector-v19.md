# P4-107 M3 role selector v3

status: **pass**

rule-only baseline: 28.6% (20/70)

| arm | seed | gated content | logic | fix | break | gate open | role macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 100.0% | 100.0% | 50 | 0 | 50 | 100.0% |
| A | 1 | 98.6% | 98.6% | 49 | 0 | 49 | 97.1% |
| A | 2 | 100.0% | 100.0% | 50 | 0 | 50 | 100.0% |
| B | 0 | 100.0% | 100.0% | 50 | 0 | 50 | 100.0% |
| B | 1 | 100.0% | 100.0% | 50 | 0 | 50 | 100.0% |
| B | 2 | 100.0% | 100.0% | 50 | 0 | 50 | 100.0% |

The two arms share candidate sets, budget, seed policy, and threshold selection. The holdout was opened only after the receipt was claimed.
