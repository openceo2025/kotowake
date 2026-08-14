# P4-111E: controlled maintenance corpus

実施日: 2026-08-14
状態: **DONE (corpus gate pass / model evaluation not started)**

## 目的

P4-111Dで、JFLD validationは意味族隔離契約の下で安全な4深さdev_evalを作れない
ことが分かった。JFLDを無理に再配置せず、設備点検・保全の開発ループを検証するため、
JFLDとは別の決定的controlled corpusを作った。

これは自然日本語の性能ベンチマークではない。JIR/AST/logic/Trace配管、候補選択、
split/balanceゲートを安全に試すための候補集合である。

## 生成契約

```text
dataset       kotowake-controlled/maintenance-v1
revision      controlled-maintenance-v1
families      20
surface variants 2
capabilities  D1_minus (0), D1 (1), D3 (3), D8 (8)
labels        PROVED, DISPROVED, UNKNOWN
```

各familyは全深さ・全ラベル・全表層variantを持つ。proof skeleton familyはsplit間で
共有させず、同じfamilyに属する行をまとめて分割する。生成後、各行を既存の
`adapt_jfld_row`へ通し、変換後のlogic labelがgold labelと一致しない場合は停止する。

## 実測

```text
generated/adapted  480
conversion issues    0
train               336
dev_tune             72
dev_eval             72
semantic overlap      0
```

各開発splitの分布は同一である。

```text
capability  D1=18, D1_minus=18, D3=18, D8=18
label       PROVED=24, DISPROVED=24, UNKNOWN=24
proof       6 families, largest 16/72 = 22.2%
```

`balance_ok=true`、`overlap_ok=true` となり、corpus gateはpassした。

ローカル生成物のSHA-256（生成物自体は`data/`配下でGit追跡しない）は次の通り。

```text
maintenance-v1.adapted.jsonl
51db448cf5f52be2ba5e7c8dbd247fcfcaa37e9285b19f02c3f57631eba9b548

maintenance-v1-report.json
890c6cff0430e0037e44bec03eb3136f715d18c0c6acc49676239bc0307228da
```

## 制限と次のゲート

表層文は決定的テンプレートから生成されるため、この結果は自然日本語の汎化や
製品性能を意味しない。次は、同じ意味族を共有しない独立した表層variantを追加し、
機械検査に加えて独立レビューを行う。その後に初めて `rule_only` のベースラインを
測る。候補selector、NN統合、JFLD公開`test`、既存blind/internalの再利用には進まない。

## 再現コマンド

```powershell
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python scripts/generate_controlled_corpus.py `
  --families 20 --surface-variants 2 `
  --output data/benchmarks/controlled/maintenance-v1.adapted.jsonl `
  --split-dir data/benchmarks/controlled/maintenance-v1-split `
  --report data/benchmarks/controlled/maintenance-v1-report.json
```

gateが不合格なら終了コード2で停止し、行を再配置しない。
