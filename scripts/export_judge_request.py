"""別モデルに judge を依頼するためのプロンプトを、データ同梱で書き出す。

    python3 scripts/export_judge_request.py --output docs/judge-request-thickened.md

## なぜ別モデルが要るのか

`gates.decide_tier` は generator == judge のとき人手レビューの記録を要求する。
`thicken_corpus.py` の 58 件は claude-opus-5 が生成したので、
claude-opus-5 は judge を務められない。自分の生成物を自分で通せば、
検査は形式だけのものになる。

## 依頼先が repo を持たない前提で書く

JIR の文法も、機械チェックが既に何を落としたかも、プロンプトの中に
書き込む。外部リンクを踏ませない。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

PROMPT = """\
# 依頼: 合成データ {count} 件の是非を判定してください

## 背景

KOTOWAKE という日本語論理推論システムの学習データを作っています。
自然文を JIR という中間表現に変換する層の訓練に使います。

この {count} 件は **Claude (claude-opus-5) が生成しました**。
生成したモデル自身が判定すると検査が形式だけのものになるため、
別のモデルであるあなたに判定をお願いしています。

**原文も gold も同じモデルが書いています。** したがって、
言い換えの是非だけでなく **gold がその文の正しい読みになっているか**も
見てください。そこが今回の依頼の要点です。

## JIR の文法（判定に必要な範囲）

行指向の形式です。

```text
事実 F1: 渡す(主体=太郎, 相手=花子, 対象=本) = 真
規則 R1: もし 仕様変更() = 偽 ならば 納期短縮(可能) = 真
例外 R2: もし 遅延(対象=部品納入) ならば 納期短縮(可能) = 偽
質問 Q1: 納期短縮(可能) = ?
```

- 括弧内は `役割=値`。役割は 主体/対象/相手/場所/手段/起点/共同/方向/限度
- 裸のトークン（可能/義務/禁止）は様相演算子で、アトムの同一性に含まれる
  （「納期短縮が可能」と「納期短縮の義務」は別のアトム）
- 真理値は 真/偽/推定真/推定偽/不明/保留/矛盾 の 7 値
- 真理値の省略時は 真。否定は `= 偽`

### 真理値の写像で特に重要な区別

```text
Aだ / Aした                 → 真
Aではない / Aしなかった      → 偽
Aとは限らない               → 不明   ← 「偽」ではない
Aかもしれない               → 推定真（弱）
Aだろう / Aと思われる        → 推定真（中）
Aに違いない / Aのはず        → 推定真（強）
Aすべき / Aしなければならない → 様相「義務」
Aしてはいけない              → 様相「禁止」
Aできる / Aが可能            → 様相「可能」
```

「とは限らない」を 偽 にすること、推定を確定に格上げすることは
このプロジェクトで最も重い誤りとして扱われます。

## 機械チェックが既に落としているもの

以下は自動検査済みなので、**判定で見る必要はありません**。

- 否定の反転（原文にある否定が言い換えで消えている等）
- 様相の変化（義務 ↔ 可能 ↔ 禁止）
- 数量・日付・固有名詞の欠落
- gold が要求する役割の値が本文から復元できない
- gold が問い（または主張）を要求するのに本文にそれが無い
- 言い換えが原文と同一

**あなたに見てほしいのは、それらを通り抜けた意味のずれです。**

## 判定の基準

各件について次の 2 点を見てください。

### (1) gold は原文の正しい読みか

このデータの狙いは「表層の動詞と gold の述語がわざと食い違う」例です。

```text
原文: 在庫が尽きたときは代替品を案内する。
gold: 規則 R1: もし 在庫切れ() = 真 ならば 案内する(対象=代替品) = 真
                  ~~~~~~ 「尽きる」ではなく名詞化された述語
```

この食い違い自体は**意図されたもの**で、欠陥ではありません。
見るべきは、その名詞化が**原文の意味を保っているか**です。

落とすべき例:
- gold の述語が原文と別の事柄を指している
- 条件と結論が入れ替わっている
- 真理値が原文と合っていない
- 役割（主体/対象/相手…）の割り当てが原文と合っていない
- 規則であるべきものが事実になっている（またはその逆）

### (2) 言い換えは原文と同じ命題か

敬語化・口語化・語順の入れ替え・分割などの言い換えです。
表層が変わるだけで、述語・項・真理値・様相が変わっていなければ通ります。

言い換えが日本語として不自然、あるいは非文になっている場合は落として
ください。**壊れた日本語から JIR への写像を学習させたくありません。**

## 出力形式

**JSON だけを返してください。** 説明文は付けないでください。

```json
{
  "cand-xxxxxxxx": {"verdict": "ACCEPT", "confidence": 0.9, "reason": ""},
  "cand-yyyyyyyy": {"verdict": "REJECT", "confidence": 0.95, "reason": "gold の条件と結論が逆"}
}
```

- `verdict`: `"ACCEPT"` または `"REJECT"`
- `confidence`: 0.0〜1.0
- `reason`: REJECT のときは必須。何がどう違うかを具体的に。
  ACCEPT のときは空文字列で構いません
- **{count} 件すべてに判定を付けてください**（取りこぼしがあると適用できません）

迷った場合は REJECT にしてください。このプロジェクトでは
データ量より正しさを優先します。落とした結果ゼロ件になっても
それは正しい結果です。

## 判定対象

"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Export a judging request")
    ap.add_argument("--records", default="data/corpus/thickened.jsonl")
    ap.add_argument("--output", default="docs/judge-request-thickened.md")
    args = ap.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.records).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # str.format は使えない。プロンプトが JSON の例を含んでおり、
    # その波括弧を書式指定子と誤って読む。
    parts = [PROMPT.replace("{count}", str(len(rows))), f"全 {len(rows)} 件。\n"]
    for index, record in enumerate(rows, start=1):
        parts.append(f"### {index}. `{record['candidate_id']}`\n")
        parts.append(f"- 原文　: {record['original']}")
        parts.append(f"- 言換え: {record['paraphrase']}")
        parts.append("- gold　:")
        parts.append("```text")
        parts.append(record["gold_jir"])
        parts.append("```\n")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"{out} に {len(rows)} 件を書き出しました（{out.stat().st_size} bytes）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
