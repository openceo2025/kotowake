# JIR Coverage Taxonomy

Phase 3 では、自然文/JIR データをただ増やすのではなく、日本語の論理表現を
カテゴリ別に増やす。各 example は `metadata.capability` と `metadata.operator`
で coverage を追跡する。

## L0: Atomic Proposition

```text
事実:
  である / した / する
  -> 事実 ... = 真

否定:
  ない / わけではない / とはいえない
  -> 真理値 = 偽

不明・推定:
  とは限らない / 断言できない / かもしれない / に違いない
  -> 不明 / 推定真 / 推定偽
```

## L1: Rule And Missing Premise

```text
条件:
  ならば / 場合 / とき / なら
  -> 規則 R: もし ... ならば ...

不足前提:
  判定に必要な条件が未確定
  -> 質問結果 = 不明 + missing premise
```

## L2: Exception And Priority

```text
例外:
  ただし / 例外として / 場合は
  -> 例外 R

優先:
  より強い / 優先する
  -> 優先: R2 > R1
```

## L3: Variables

```text
変数規則:
  X なら Y / 任意の X / すべての X
  -> ?X を含む規則
```

## L4: Quantifier And Focus

```text
量化:
  全員 / 誰か / 誰も / 一部
  -> 量化 Q: 存在 / 全称

焦点・限定:
  だけ / のみ / しか
  -> 限定 ... only ...
```

## L5: Closed World And Scoped NAF

```text
閉世界:
  登録されていない / 証明できない / 以外
  -> 閉世界 C / 未証明(...)
```

## L6: Constraints

```text
数値:
  以上 / 以下 / 未満 / 超過
  -> 以上(...) / 以下(...) / 未満(...) / 超過(...)

日付・期間:
  以前 / 以後 / 日以内 / 期間
  -> 以前(...) / 以後(...) / 日数以内(...) / 期間以内(...)

集合・個数:
  含む / 少なくとも / 高々 / ちょうど
  -> 含む(...) / 部分集合(...) / 少なくとも(...) / 高々(...) / ちょうど(...)
```

Coverage can be checked with:

```bash
python3 -m kotowake.v2.coverage \
  --data examples/v2_golden_expanded.jsonl \
  --data examples/v2_golden_l4_l5.jsonl \
  --data examples/v2_golden_l6.jsonl
```
