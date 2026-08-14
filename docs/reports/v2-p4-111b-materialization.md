# P4-111B: JFLD validation materialization

実施日: 2026-08-14
状態: **DONE (bounded materialization / not a model evaluation)**

## 実施内容

- manifest digest: `afe419ac85d94d5b8a584b47fc3110adec1d1aff8b997cb0f5f68d6c9bcc1a06`
- dataset revision: `3dd1d25a00dc0898922d4370c29f761cd63a87e4`
- materialized: `D3/validation-00000-of-00001.parquet`
- size: `8,606,467` bytes
- SHA-256: `0a78ee844700844d92ec9bfa645737aeb80c4827e2d19042523f3d98caf0d3a1`
- exported rows: `5,000`
- adapted rows: `4,980`
- quarantined rows: `20`

`test`は取得していない。Parquet本体と生成JSONLはローカル評価用であり、リポジトリへ
コミットしない。

## 変換監査

20件のquarantineはすべて `FormulaParseError` だった。`facts_formula`欄に形式式ではなく
日本語表層文が残る行であり、推測変換は行わず隔離した。`--on-error quarantine` を追加し、
残りの行を失敗で止めずに監査できるようにした。既定の `--on-error fail` は維持している。

## 意味族分割

`D3/validation` 単独の分割結果は次のとおり。

```text
groups     35
train      4969
dev_tune   6
dev_eval   5
overlap    0
```

漏洩はありませんが、`dev_eval=5` はモデル比較に小さすぎる。したがって、この結果を
精度として公表したり、selectorの採否判断に使ったりしない。

## 次の単位

`D1_minus`、`D1`、`D3`、`D8` のvalidationを統合した新しい開発スライスを作り、
意味族分割後の `dev_eval` 件数・深さ別分布・変換quarantine率を再監査する。十分な
意味族数が得られない場合は、JFLDを無理に評価集合へせず、設備点検語彙の独立した
controlled dev corpusを作る。公開test、既存blind、既存internalは開かない。

4深さから各1,000行を探索用に取り出した統合結果も確認した。

```text
入力             4,000 rows
adapted          3,835 rows
quarantined      165 rows
train            3,745
dev_tune         45
dev_eval         45
overlap          0
```

ただし `dev_eval` の内訳は `D8=42, D3=3, D1=0, D1_minus=0` で、深さ分布が偏る。
これは「45件あるから評価可能」とは言えない証拠であり、次はgroupを壊さずに深さ・
ラベル・proof treeを均衡させられる入力スライスを設計する。selector学習、JFLD
公開test、製品構成変更には進まない。
