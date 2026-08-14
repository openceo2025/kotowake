# P4-111H: natural-surface compatibility probe

実施日: 2026-08-14
状態: **DONE (mechanical contract probe / not a benchmark)**

## 目的

P4-111Gで判明した「controlledの自然文とgold形式式が結び付いていない」問題を、
既存の`dev_eval`を変更せずに切り分けるため、自然文と期待JIRを明示的に対にした
小規模probeを作った。probeは生成器やcontrolled corpusから作っていない。

各ケースには次を独立に記述した。

- 自然日本語の`input`
- 入力が表すと契約した`expected_jir`
- `expected_logic_result`

converterへ渡すのは`input`だけである。期待JIR・期待logic resultは変換時には使わず、
変換後の採点にだけ使う。レビュー状態は`mechanical_contract_only`であり、人間による
意味レビュー完了や一般日本語性能を意味しない。

## 契約監査

```text
cases                    9
families                 5
fact-question variants  4
rule-question variants  2
expected JIR parse/valid 9/9
surface traceability/speech-act gate pass
```

probeは版付きJSON objectで固定し、入力にJIR行や改行を埋め込めないようにしている。
variant family内の期待JIRは評価用semantic keyで同一であることを確認する。

```text
probe SHA-256  8bd5c1937b12cdd4601597ecab20023d0a12fb1101046eacfba5cdfe63702613
report SHA-256 b910898562b089e5189fb72f0814b198f80bbf85aa80a87e31572238e714e797
```

## 現行converterの測定

| 指標 | 結果 |
|---|---:|
| cases | 9 |
| parse / valid | 9/9 / 9/9 |
| content match | 9/9 = 100.0% |
| logic result match | 9/9 = 100.0% |
| logic applicable | 9 |
| questions generated | 9/9 |
| Trace grounded | 9/9 |
| conversion / pipeline errors | 0 / 0 |

確認できた範囲では、現行converterは次の狭い契約を保持した。

- 助詞による主体・対象の保持
- 語順の入れ替え
- 分裂文
- 「については」による話題化
- 条件規則と事実からの質問
- 真・偽・不明の区別

## 途中で発見・修正した既存バグ

「とは限らない」による不明結果では、rendererがTraceを回答本文へ含めていなかった。
そのためlogic結果は正しくてもgroundingが落ちた。未知結果にも根拠列を出す最小修正を
`src/kotowake/jir/renderer.py`へ加え、回帰テストを追加した。修正後は9件すべてが
groundedになった。

## 解釈と限界

このprobeは、P4-111Gのcontrolled corpusが自然文評価として未成立だったことを
覆さない。9件は明示的に意味を設計した小規模probeで、語彙・文型の汎化性能を示さない。
また、期待JIRの意味レビューは機械的契約確認までで、人間による独立承認はまだない。

したがって、出荷構成は`rule_only`のまま、controlled `dev_eval`へのNN学習・モデル比較・
blind/internal評価は行わない。

## 次工程

P4-111Iとして、probeの代表ケースを別レビュー（ユーザー確認、別セッション、または
独立機械検査の組合せ）へ回し、意味契約を承認する。その後、設備点検語彙を使った
新しい小規模データを`dev_tune`相当として作り、自然文→JIRの契約が成立することを
確認してから、controlled corpusを作り直すか、JIR/logic adapter専用テストとして
固定するかを判断する。P4-111Gの`dev_eval`は変更しない。

再現コマンド:

```powershell
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python scripts/audit_surface_probe.py
```

実装: `src/kotowake/v2/fld/surface_probe.py`、`scripts/audit_surface_probe.py`。
