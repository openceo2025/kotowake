# P4-111C: JFLD development-slice balance audit

実施日: 2026-08-14
状態: **DONE (audit gate / balanced slice not established)**

## 目的

P4-111Bで作った意味族分割は、漏洩を0件にできても、深さや判定ラベルが一方の
splitへ偏る可能性がある。そこで行を移動せず、次の3軸を同じ契約で監査する
`audit_split_balance.py` を追加した。

- capability（JFLDの深さ設定 `D1_minus` / `D1` / `D3` / `D8`）
- world-assumption label（`PROVED` / `DISPROVED` / `UNKNOWN`）
- proof-tree family（具体的なIDではなく証明木の形）

要求層が不足した場合は終了コード2で失敗する。意味族を壊す再配置や、評価集合に
合わせた行の削除・水増しは行わない。

## 入力と契約

入力は4深さから各1,000行を採取し、adapterで変換できた3,835行である。quarantine
165行は入力に含めていない。意味族分割の結果は次のとおり。

```text
train      3,745
dev_tune      45
dev_eval      45
semantic overlap 0
```

監査ポリシーは次の通り。

```text
dev_tune / dev_eval: 4 capabilityを各1件以上
dev_tune / dev_eval: 3 labelを各1件以上
proof-tree family: 2種類以上
最大proof-tree family占有率: 80%以下
```

## 実測結果

| split | 件数 | capability | label | proof family | 判定 |
|---|---:|---|---|---:|---|
| dev_tune | 45 | D3=4, D8=41（D1/D1_minus=0） | 15/11/19 | 36 | **FAIL** |
| dev_eval | 45 | D3=3, D8=42（D1/D1_minus=0） | 15/16/14 | 40 | **FAIL** |

proof-treeの最大占有率は `dev_tune=5/45=11.1%`、`dev_eval=3/45=6.7%` で、
証明木とラベルの条件は満たした。一方、両splitで `D1` と `D1_minus` が0件のため、
深さ条件の違反は4件（各split×2 capability）となった。

## 判断

このスライスは、行数45件と意味族重複0だけを理由にモデル比較へ使ってはいけない。
D3/D8だけの結果は、4深さに対する入力層の性能を表さない。分割器を深さ均衡のために
変更すると、今回の安全境界（root / AST / normalized input / proof / template /
predicate signatureのgroup isolation）を壊す可能性があるため、再配置はしない。

次の候補は、(1)不足深さを含む十分な意味族を追加して同じゲートを再実行する、または
(2) JFLDを外部アンカーに留め、設備点検語彙の独立controlled corpusを作る、の二つで
ある。どちらを選ぶ場合も、JFLD公開 `test`、既存blind、既存internalを開発調整へ戻さない。

## 再現コマンド

```powershell
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python scripts/audit_jfld_balance.py `
  --input data/benchmarks/jfld/materialized/validation-combined.sample1000.adapted.jsonl `
  --report data/benchmarks/jfld/materialized/combined-balance-audit.json `
  --required-capability D1_minus --required-capability D1 --required-capability D3 --required-capability D8 `
  --required-label PROVED --required-label DISPROVED --required-label UNKNOWN `
  --minimum-per-capability 1 --minimum-per-label 1 --minimum-proof-families 2 `
  --max-proof-dominance 0.8
```

このコマンドは現入力に対して意図的に終了コード2となる。これは失敗を隠さず、
モデル比較を止めるための正常なゲート動作である。
