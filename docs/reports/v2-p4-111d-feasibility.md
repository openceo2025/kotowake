# P4-111D: JFLD validation 全件での開発slice実現可能性監査

実施日: 2026-08-14
状態: **DONE (JFLD dev slice は成立せず)**

## 目的

P4-111Cでは4深さ各1,000行を統合しても、`dev_tune` と `dev_eval` に
`D1` / `D1_minus` が入らなかった。サンプル数の不足なのか、JFLD validationの
意味族構造そのものなのかを切り分けるため、D1とD1_minusのvalidation全件を
quarantine付きで適応し、同じsplit契約を適用した。

## 適応結果

```text
D1        5,000入力 -> 4,960 adapted / 40 quarantined
D1_minus  5,000入力 -> 4,199 adapted / 801 quarantined
```

quarantine行は形式式を安全に解釈できないため、推測変換せず除外した。公開`test`は
取得・読込していない。

## 意味族分割結果

`root`、正規AST、正規化入力、proof tree、template、predicate signatureを
Union-Findで結合する既存契約を変更せずに分割した。

```text
adapted total  9,159
groups         1
largest group  9,159 (100.0%)
train          9,159
dev_tune           0
dev_eval           0
overlap            0
```

構成別の内訳は、D1が1グループ4,960件、D1_minusが1グループ4,199件である。
つまりD1/D1_minusをdevへ出せない理由は、サンプルが少ないことではなく、同じ
証明木・テンプレート・述語シグネチャをtrainとdev_evalで共有させない安全契約に
より、validation全体が一つの連結成分になることである。

## 判断

分割器を緩めたり、D1/D1_minusの一部だけをdevへ移したりすると、意味族の重複を
許して評価独立性を失う。そのため、このJFLD validationから4深さを含む
`dev_eval`を作ることは**不成立**と判定する。D3/D8だけの評価を4深さの性能へ
一般化してはならない。

JFLDは公開外部アンカーとして保持し、次の工程では設備点検・保全を対象にした
独立controlled corpusを設計する。そこでは4深さ、3ラベル、複数のproof tree、
複数の日本語表層型を最初から意味族単位で設計し、生成後に同じbalance/overlap
ゲートを通す。JFLD公開`test`、既存blind、既存internalは開発調整へ戻さない。

## 再現

```powershell
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python scripts/split_jfld.py `
  --input data/benchmarks/jfld/materialized/d1-dev-source.adapted.jsonl `
  --output-dir data/benchmarks/jfld/materialized/d1-split `
  --report data/benchmarks/jfld/materialized/d1-split-audit.json
```

出力は `{"train": 9159}` となり、意味族重複監査は空である。これは分割成功では
なく、開発splitを安全に作れないことを示す結果である。
