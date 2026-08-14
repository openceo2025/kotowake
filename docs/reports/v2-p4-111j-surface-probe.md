# P4-111J: equipment-domain natural-surface probe

実施日: 2026-08-14
状態: **DONE (diagnostic probe, not evaluation data)**

P4-111Hと重ならない設備語彙で24件の自然文probeを新規作成した。肯定事実、規則、
否定、不明を含み、元のprobeやdev_evalを上書きしていない。

成果物: [`surface-probe-v2.json`](../evaluation/surface-probe-v2.json)

## 独立レビュー

```text
cases       24
matched     24
errors      0
```

証跡: [`v2-p4-111j-independent-review.json`](v2-p4-111j-independent-review.json)

## rule-only 測定

```text
content match       24/24
logic result         24/24 (applicable 24)
parse / valid        24/24
questions            24/24
Trace grounded       24/24
conversion errors     0
pipeline errors       0
```

これは限定された自然文契約の互換性確認であり、一般日本語の精度や製品出荷の根拠ではない。
P4-111G `dev_eval`、frozen、internal、blindは変更していない。
