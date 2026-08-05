# G2 — 型付き候補の oracle@k

データ: `examples/v2_dev_v4.jsonl`  409 件
候補上限: 64  実際の候補数 平均 16.1 / 最大 64

```text
rule-only  109/409 = 26.7%
oracle@k   118/409 = 28.9%
差         +9
```

## 文型別

| 文型 | 件数 | rule-only | oracle@k | 差 |
|---|---|---|---|---|
| CARDINALITY | 5 | 0 | 0 | 0 |
| CHAIN | 11 | 0 | 0 | 0 |
| CLOSED_WORLD | 25 | 3 | 3 | 0 |
| CONFLICT | 3 | 0 | 0 | 0 |
| CONJUNCTION | 5 | 0 | 0 | 0 |
| COPULA | 4 | 0 | 0 | 0 |
| DATE_CONSTRAINT | 9 | 6 | 6 | 0 |
| EXCEPTION | 46 | 1 | 1 | 0 |
| EXISTS | 25 | 11 | 11 | 0 |
| FOCUS | 24 | 0 | 0 | 0 |
| FORALL | 26 | 1 | 1 | 0 |
| GROUND | 56 | 34 | 40 | +6 |
| IF_THEN | 38 | 11 | 13 | +2 |
| MISSING | 16 | 2 | 3 | +1 |
| MODAL | 15 | 2 | 2 | 0 |
| NEGATION | 7 | 5 | 5 | 0 |
| NUMERIC_CONSTRAINT | 28 | 20 | 20 | 0 |
| PERIOD_CONSTRAINT | 4 | 4 | 4 | 0 |
| PRIORITY | 5 | 0 | 0 | 0 |
| QUERY | 8 | 2 | 2 | 0 |
| SET_CONSTRAINT | 7 | 0 | 0 | 0 |
| VARIABLE_RULE | 42 | 7 | 7 | 0 |

## 能力層別

| 層 | 件数 | rule-only | oracle@k | 差 |
|---|---|---|---|---|
| L0 | 90 | 41 | 47 | +6 |
| L1 | 51 | 13 | 16 | +3 |
| L2 | 53 | 1 | 1 | 0 |
| L3 | 55 | 7 | 7 | 0 |
| L4 | 51 | 12 | 12 | 0 |
| L5 | 54 | 5 | 5 | 0 |
| L6 | 55 | 30 | 30 | 0 |

## 届かせた操作

```text
role_relabel    8
role_relabel+compound_split1
```

## ゲート

複数の文型で oracle@k > rule-only: **達成**（改善した文型 3 種）

