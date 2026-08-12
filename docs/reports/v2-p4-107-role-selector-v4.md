# P4-107 M3 role selector v3

status: **fail**

rule-only baseline: 28.6% (20/70)

| arm | seed | gated content | logic | fix | break | gate open | role macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 28.6% | 28.6% | 0 | 0 | 0 | 74.3% |
| A | 1 | 34.3% | 34.3% | 4 | 0 | 11 | 48.6% |
| A | 2 | 28.6% | 28.6% | 0 | 0 | 0 | 20.3% |
| B | 0 | 31.4% | 31.4% | 3 | 1 | 6 | 51.1% |
| B | 1 | 34.3% | 34.3% | 5 | 1 | 7 | 56.7% |
| B | 2 | 30.0% | 30.0% | 2 | 1 | 5 | 46.9% |

The two arms share candidate sets, budget, seed policy, and threshold selection. The holdout was opened only after the receipt was claimed.
