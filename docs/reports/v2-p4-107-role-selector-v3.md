# P4-107 M3 role selector v3

status: **fail**

rule-only baseline: 28.6% (20/70)

| arm | seed | gated content | logic | fix | break | gate open | role macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 28.6% | 28.6% | 0 | 0 | 0 | 75.7% |
| A | 1 | 28.6% | 28.6% | 0 | 0 | 0 | 48.6% |
| A | 2 | 28.6% | 28.6% | 0 | 0 | 0 | 21.4% |
| B | 0 | 28.6% | 28.6% | 0 | 0 | 0 | 54.3% |
| B | 1 | 28.6% | 28.6% | 0 | 0 | 0 | 50.8% |
| B | 2 | 28.6% | 28.6% | 0 | 0 | 0 | 54.2% |

The two arms share candidate sets, budget, seed policy, and threshold selection. The holdout was opened only after the receipt was claimed.
