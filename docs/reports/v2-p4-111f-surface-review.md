# P4-111F: controlled surface variant independent review

実施日: 2026-08-14
状態: **DONE (mechanical review / model evaluation not started)**

## 目的

P4-111Eの2表層variantに加え、別の2表層variantを追加した。生成器が自分で
「正しい」と判定するだけにならないよう、レビュアは生成器をimportせず、適応済み
JSONLの自然入力から設備名・深さ・variant番号を抽出して検査する。

このレビューは、プロジェクトの独立レビュー契約で認めた機械的レビューである。
人間による意味保存の確認ではないため、レビュー合格を自然日本語の正確さや
汎化性能の証拠として扱わない。

## 実測

```text
generated/adapted       960
train                   672
dev_tune                144
dev_eval                144
variant 0/1/2/3         各240
semantic groups         240
overlap                 0
balance                 pass
```

レビュアの検査結果:

```text
missing variant         0
duplicate surface       0
entity binding error    0
forbidden marker        0
empty/malformed input   0
```

ローカル生成物は`data/benchmarks/controlled/`に置き、Git履歴には入れていない。
SHA-256は次の通り。

```text
maintenance-v1-surface4.adapted.jsonl
8ac24cae6ad03b792e62e5c48850252d5ba5027776d98c8f87586f6cb46af652

maintenance-v1-surface4-report.json
3505f2afc8e1651a390eaeb060d0ac8b514cf7b424b053da74f845fa30c406

maintenance-v1-surface4-review.json
64c45a40c84549fff0fd95bcaa005d718dffe128ffcc12c1753fcce4449126d8
```

## 次の境界

機械レビューは「同じ対象が事実文と仮説文に現れる」「4 variantが重複しない」ことを
確認するが、自然な日本語が形式論理の意味を保つことまでは保証しない。次は追加表層
型の意味レビューを行い、その後にのみ `rule_only` のcontrolled baselineを測る。
NN selector、出荷構成変更、JFLD公開`test`、既存blind/internalの再利用は行わない。

## 再現コマンド

```powershell
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python scripts/generate_controlled_corpus.py `
  --families 20 --surface-variants 4 `
  --output data/benchmarks/controlled/maintenance-v1-surface4.adapted.jsonl `
  --split-dir data/benchmarks/controlled/maintenance-v1-surface4-split `
  --report data/benchmarks/controlled/maintenance-v1-surface4-report.json

wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python scripts/review_controlled_surface.py `
  --input data/benchmarks/controlled/maintenance-v1-surface4.adapted.jsonl `
  --report data/benchmarks/controlled/maintenance-v1-surface4-review.json
```
