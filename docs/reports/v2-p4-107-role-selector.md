# P4-107 role selector

## Scope

- train: `role-corpus-v2-train` (280)
- threshold tuning: `selector_tune_v1` (70)
- one-shot aggregate measurement: `selector_holdout_v1` (70)
- frozen/internal/blind and the consumed PhaseA set were not opened
- A and B use the same typed candidate sets, scoring budget, threshold grid, and seeds 0/1/2
- B is an offline Japanese subword lexical arm; no pretrained checkpoint or network call was used

## Baseline: rule-only holdout 21.4% (15/70)

| arm | seed | threshold | content | logic | fix | break | gate open | role macro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 0.95 | 100.0% | 100.0% | 55 | 0 | 55 | 100.0% |
| A | 1 | 0.95 | 100.0% | 100.0% | 55 | 0 | 55 | 100.0% |
| A | 2 | 0.95 | 100.0% | 100.0% | 55 | 0 | 55 | 100.0% |
| B | 0 | 0.95 | 100.0% | 100.0% | 55 | 0 | 55 | 100.0% |
| B | 1 | 0.95 | 100.0% | 100.0% | 55 | 0 | 55 | 100.0% |
| B | 2 | 0.95 | 100.0% | 100.0% | 55 | 0 | 55 | 100.0% |

## Gate decision

- A pass: **True**; B pass: **True**
- Production configuration remains `rule_only`; this experiment does not authorize a model selector for arbitrary Japanese.
- The positive result is limited to the versioned role-coverage slice and its input-derived lexical cues.

No per-example holdout failures are printed or mined.
