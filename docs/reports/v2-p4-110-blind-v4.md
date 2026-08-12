# P4-110 / M6 blind-v4 measurement

実行日: 2026-08-11

## 判定

P4-110の評価資産作成、封緘、one-shot測定は完了した。M6の「契約整合した
blind-v4を一度測る」という測定ゲートは通過したが、pilot / releaseは承認しない。
固定構成 `rule_only` のexact JIR content matchが40/350に留まり、製品投入を支持する
根拠ではないためである。

## 評価契約

- `jir-annotation-contract.v1+R6`
- 350件、L0〜L6を各50件
- L0比率14.3%、最大テンプレート5/350 = 1.43%
- train / existing-dev / frozenとの4軸境界重複0
- authoring sessionとreview sessionを分離
- goldは暗号化封緘し、公開側には入力と能力メタデータだけを置いた
- blind-v3、旧internal、frozenのgoldは開いていない

## 測定結果

| 指標 | 結果 |
|---|---:|
| 総数 | 350 |
| parse_ok | 345/350 |
| valid_ok | 345/350 |
| exact content_match | 40/350 = 11.4% |
| predicate accuracy | 35.6% |
| role F1 | 43.2% |
| truth-value accuracy | 59.2% |

失敗例は保持していない。receiptは一回限りの消費済み記録であり、再測定しない。

## 成果物

- `docs/reports/v2-p4-110-blind-v4.json`
- `examples/blind_v4/kotowake-blind-v4-20260811-v1.public.jsonl`
- `examples/blind_v4/kotowake-blind-v4-20260811-v1.gold.enc`
- `examples/blind_v4/kotowake-blind-v4-20260811-v1.manifest.json`
- `examples/blind_v4/blind-v4.public.metadata.json`
- `docs/evaluation/blind-v4/receipts/blindv2-f8dee36b12c3ea89.receipt.json`

出荷構成は引き続き `rule_only`。次はM6合格を理由に一般化せず、管理文体のpilot候補を
人間が選び、別の小規模運用評価を設計する段階である。
