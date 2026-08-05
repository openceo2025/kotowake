# R6 監査 — 「主体は動作主」に反する疑いのある gold

契約: `jir-annotation-contract.v1` + R6

疑いの条件: 「が」に付く項が `主体` で、同じアトムに `対象` が無く、
述語が状態述語でもない。**疑いであって断定ではない**
（非対格でない自動詞もここに入る）。

| ファイル | 走査 | 疑い | 述語（上位） |
|---|---|---|---|
| calibration.v2.jsonl | 1187 | 68 | 点灯×68, 作動×68 |
| internal_test.v2.jsonl | 496 | 32 | 点灯×32, 作動×32 |
| v2_corpus_train.jsonl | 2283 | 6 | 認証基盤管理者×3, 事前承認あり×1, 認可×1, 開発部所属×1 |
| v2_corpus_train_tierfix_v3.jsonl | 2281 | 6 | 認証基盤管理者×3, 事前承認あり×1, 認可×1, 開発部所属×1 |
| v2_corpus_train_tierfix_v4.jsonl | 2281 | 6 | 認証基盤管理者×3, 事前承認あり×1, 認可×1, 開発部所属×1 |
| v2_corpus_train_v1.jsonl | 2372 | 6 | 認証基盤管理者×3, 事前承認あり×1, 認可×1, 開発部所属×1 |
| v2_corpus_train_v2.jsonl | 2370 | 6 | 認証基盤管理者×3, 事前承認あり×1, 認可×1, 開発部所属×1 |
| v2_corpus_train_v3.jsonl | 2370 | 6 | 認証基盤管理者×3, 事前承認あり×1, 認可×1, 開発部所属×1 |
| v2_corpus_train_v4.jsonl | 2370 | 6 | 認証基盤管理者×3, 事前承認あり×1, 認可×1, 開発部所属×1 |
| v2_dev_v3.jsonl | 394 | 3 | 成立×1, 受け付ける×1, 許す×1 |
| v2_dev_v4.jsonl | 409 | 3 | 溢れる×1, 折れる×1, 保留×1 |
| v2_candidates_l0_l3.jsonl | 59 | 2 | 到着×1, 帰宅×1 |
| v2_corpus_dev.jsonl | 471 | 2 | 管理職就任×2 |
| v2_corpus_dev_tierfix_v3.jsonl | 366 | 2 | 管理職就任×2 |
| v2_corpus_dev_tierfix_v4.jsonl | 366 | 2 | 管理職就任×2 |
| v2_golden_expanded.jsonl | 59 | 2 | 到着×1, 帰宅×1 |
| v2_dev_pool_v2.jsonl | 90 | 1 | 有給休暇認可×1 |
| v2_golden.jsonl | 5 | 1 | 帰宅×1 |

合計 160 行 / 走査 21135 行

## 扱い

```text
書き換えない  手掛かりの精度は train 90.7% / dev_v4 86.4%。
              13% の誤りを gold へ入れることになる
隔離する      採点の分母から外し、決定として再注釈する対象を示す
```

