# P4-105D role candidate-dev v1 review

The quarantine artifact was reviewed by two independent mechanical passes:
schema/role evidence and a fresh natural-to-JIR candidate reachability pass.
No frozen, internal, blind, calibration, or training gold was used for generation.

- contract review: PASS
- converter review: PASS
- reviewer agreement: 72/72
- role rows: 70; controls: 2
- candidate-dev artifact: `/mnt/c/dev/kotowake/examples/role_candidate_dev_v1.jsonl`
- artifact sha256: `sha256:874a15353b8f2dd0c88bd8b461fc9b3edcc88d926c01e4695b1f3fc35fba37ad`

| role | rows | rule | oracle |
|---|---:|---:|---:|
| 主体 | 10 | 5 | 10 |
| 対象 | 10 | 0 | 10 |
| 相手 | 11 | 11 | 11 |
| 場所 | 11 | 0 | 11 |
| 方向 | 10 | 0 | 10 |
| 時点 | 10 | 0 | 10 |
| 目的 | 10 | 0 | 10 |

All rows remain probe/evaluation-only.  Promotion to training is not implied.
