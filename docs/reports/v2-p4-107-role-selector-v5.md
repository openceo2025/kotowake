# P4-107 M3 role selector v3

status: **fail**

rule-only baseline: 28.6% (20/70)

| arm | seed | gated content | logic | fix | break | gate open | role macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 28.6% | 28.6% | 0 | 0 | 0 | 18.4% |
| A | 1 | 28.6% | 28.6% | 0 | 0 | 0 | 19.8% |
| A | 2 | 28.6% | 28.6% | 0 | 0 | 0 | 20.7% |
| B | 0 | 28.6% | 28.6% | 0 | 0 | 0 | 63.1% |
| B | 1 | 28.6% | 28.6% | 0 | 0 | 0 | 54.9% |
| B | 2 | 28.6% | 28.6% | 0 | 0 | 0 | 54.7% |

The two arms share candidate sets, budget, seed policy, and threshold selection. The holdout was opened only after the receipt was claimed.
