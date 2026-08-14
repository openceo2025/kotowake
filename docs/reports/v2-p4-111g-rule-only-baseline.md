# P4-111G: controlled `rule_only` baseline

実施日: 2026-08-14
状態: **DONE (recorded baseline / not a release gate)**

## 目的と境界

P4-111Fで表層の機械レビューに合格した4variant版について、現行の本番候補で
ある規則層（`rule_only`）を一度だけ測定した。変換器へ渡したのは各行の自然文
`input`だけであり、`target_jir`、gold formula、gold label、gold traceは変換時に
参照していない。学習・閾値調整・NN統合は行っていない。

測定前に次を再検証した。

- 生成reportのschema / dataset / revision / split割当
- 4variant、4深さ、3ラベルの契約
- 表層review reportと独立再計算したreviewの一致
- gold JSONL、生成report、review reportのSHA-256 seal

sealが一致しない場合は測定を拒否する実装にしている。評価対象は再計算した
`dev_eval` 144件だけで、train / dev_tune / JFLD公開test / frozen / internal / blindは
読んでいない。

## 固定した入力

```text
gold JSONL       960行 / dev_eval 144行
gold SHA-256     8ac24cae6ad03b792e62e5c48850252d5ba5027776d98c8f87586f6cb46af652
generation SHA   3505f2afc8e1651a390eaeb060d0ac8b51468cf7b424b053da74f845fa30c406
review SHA       64c45a40c84549fff0fd95bcaa005d718dffe128ffcc12c1753fcce4449126d8
dev_eval IDs     6de5f37a373448d5307e69262d2fa05964092c4793e26ca2ec20fc53e35a83a1
prediction SHA   9e43170bce7211b482bf2723d796ab2082f7291daf8060b0d1387e980e443902
report SHA       f94252711bf506b027269f2d675b0aba5f22080b735d244fd82028c0a3ab399a
```

`dev_eval`の内訳は、D1_minus / D1 / D3 / D8 が各36件、PROVED / DISPROVED /
UNKNOWNが各48件、variant 0〜3が各36件である。

## 結果

| 指標 | 結果 |
|---|---:|
| label accuracy | 0/144 = 0.0% |
| content match | 0/144 = 0.0% |
| logic result match | 0/144 = 0.0% (applicable 144) |
| parse ok | 144/144 |
| valid ok | 144/144 |
| trace exact match | 0/144 |
| trace grounded | 0/144 |
| unsafe false positive | 0/96 |
| conversion exception / empty JIR | 0 |
| pipeline exception | 0 |

変換結果は144件すべてで予測labelが`MISSING`、生成された質問数が0件だった。
`parse_ok`と`valid_ok`は、生成されたJIRの構文・validatorが通ったことだけを意味し、
意味が合っていることや質問に答えられたことを意味しない。

## 解釈

現行の自然文変換器は、例えば次のようなcontrolled入力を受け取った。

```text
設備02-D1_minus-0について点検記録を確認した。
仮説: 設備02-D1_minus-0の最終状態を判定する。
```

この入力は現在の変換器では、`確認(対象=0)`や`判定(対象=最終状態)`のような事実へ
分解され、評価に必要な`質問`としては出力されない。variant 1〜3にも同型の表層
解釈ずれがある。したがって今回の0%は、論理コアの性能や一般日本語の性能を示す
ものではない。一方で、**この表層をそのまま入力層の評価に使えない**という実装上の
事実は示している。

P4-111Fのレビューは設備名の対応、variantの欠落・重複、禁止記号などを検査したが、
自然文が現行converterの文型契約と意味的に互換であることまでは検査していなかった。
その境界がP4-111Gで露出した。

さらに、controlled生成器では自然文の`_surface_text`と、goldの形式式
（`c..._base...` / `..._goal`）が別の決定的経路で生成される。現在の自然文には、goldの
任意の述語名・深さ・ラベルを一意に復元する情報が含まれていない。このため、converter
を質問文対応へ修正するだけではgold意味への一致は保証されない。評価集合として使う
には、自然文がどの事実・規則・質問を表すかという表層→JIR契約を先に定義し、独立に
意味レビューする必要がある。

## 判定と次工程

P4-111Gは測定器と基準値取得として完了する。同一のsealed inputで実装確認のため再実行
した結果は同一で、最後の出力を記録している。ただし、このcontrolled
`dev_eval`を使ったモデル比較・NN学習・出荷構成変更は**不承認**とする。

次はP4-111Hとして、`dev_eval`を変更せず、`dev_tune`または別の小さなprobeで
次を独立に確認する。

1. 4variantの日本語が、現行converterの入力文型契約に入るか。
2. 事実文と仮説文を、質問を含む正しいJIRへ落とせるか。
3. 自然文にgold意味を一意に拘束する情報があるか。無い場合は新しいprobe/corpusを
   作り、設備名・深さ・ラベルを表層から推測せず、入力に根拠のある候補として扱う。

互換性を直す場合も、まずtune/probeで変更前後を測り、`dev_eval`を再生成・改変して
数値を上げることはしない。互換性が成立しないなら、このcontrolled corpusは
自然文baselineではなく、JIR/logic adapterの構造テストとして扱う。

再現コマンド:

```powershell
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python scripts/measure_controlled_baseline.py
```

実装: `src/kotowake/v2/fld/baseline.py`、`scripts/measure_controlled_baseline.py`。
生成prediction/reportは`data/`以下のローカルartifactであり、履歴corpusや既存の
frozen/internal/blind artifactは変更していない。
