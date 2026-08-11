# P4-106 role corpus v2

## Review result

- reviewer: `independent_mechanical_contract_v2+converter_reachability_v2`
- rows: **490**
- predicate roots: **245**
- template varieties: **48**, maximum **18 rows (<=5%)**
- all rows: parse/validate/logic and typed-candidate reachability passed
- all rows promoted with `review_status=approved`; no self-review or external evaluation was used

| role | rows |
|---|---:|
| 主体 | 70 |
| 対象 | 70 |
| 相手 | 70 |
| 場所 | 70 |
| 方向 | 70 |
| 時点 | 70 |
| 目的 | 70 |

| split | rows | sha256 |
|---|---:|---|
| role_corpus_v2_train | 280 | `cc285ca59e56f7bc35e42941b9d7480d87e52bc6d027f55ba94d00030ba20074` |
| candidate_dev_v2 | 70 | `3e0571b41ccd53f097ae13ce4e58125db8a0790cc883de7eec146ac790e9e384` |
| selector_tune_v1 | 70 | `fd36eb7f23858f879f02b9cbac507c9f1da4b1d21e0f6236a8514d7d1b2c8f64` |
| selector_holdout_v1 | 70 | `d4c81f087cada4e42b61cf163756660a82eac3c9846aa39ec1a1f8f6ae320a8e` |

## Reachability

- rule-only hits: 105/490
- typed candidate reachable: 490/490
- candidate-dev, selector-tune, and selector-holdout are held out from training; the holdout is read only by the P4-107 aggregate runner.

Historical evaluation, frozen, internal, and blind artifacts were not opened or mined.
