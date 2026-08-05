"""役割の曖昧さを測る — ゲートを「失敗の検出」から「選択の検出」へ変える案の検証。

## 前提を疑う

保守ゲートは「規則層が**失敗を認めた**とき」に開く。だから役割の取り違えでは
永久に開かない。役割の取り違えは失敗に見えないからである。

しかし規則層は、役割を **導出したのではなく既定値を選んだ** 場面がある。

```text
入構証が有効だ    「が」は主格。だが主格が深層格のどれに当たるかは述語の型で決まる。
                  規則層は 主体 を既定として選んでいる。導出ではない。
薬品庫へ入室する  「へ」は着点。着点が 方向 か 場所 かは述語で決まる。
                  規則層は 方向 を既定として選んでいる。
```

**選んだ場所には、選び直す余地がある。** ゲートを「失敗の検出」ではなく
「選択の検出」で開けば、役割の取り違えに届く。しかも開く範囲は
入力の助詞が許す読みの範囲に閉じており、真理値も条件構造も動かない。

## 測るもの

```text
曖昧スロット      入力の助詞が 2 通り以上の役割を許す (述語, 役割, 値)
既定の正解率      規則層の既定選択が gold と一致する割合
文書上限          曖昧スロットを全部正しく解いたとき content が何件になるか
語彙で解ける割合  train の gold から作った項構造辞書が、そのスロットを解けるか
```

最後の一つが要点である。**辞書で解けるなら学習の問題、解けないなら汎化の問題**で、
次に作るものが変わる。

    python3 scripts/role_ambiguity.py --dataset examples/v2_dev_v4.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.typed_candidates import (
    PARTICLE_ROLES,
    is_stative,
    particle_after,
)

_ATOM = re.compile(r"(?P<pred>[^\s(){}=,]+)\((?P<args>[^()]*)\)")


def slots(jir: str) -> dict[tuple[str, str], str]:
    """(述語, 値) -> 役割。同じ述語の同じ値は文書内で一つの役割を持つ。"""
    out: dict[tuple[str, str], str] = {}
    for match in _ATOM.finditer(jir):
        for part in match.group("args").split(","):
            part = part.strip()
            if "=" not in part:
                continue
            role, value = part.split("=", 1)
            role, value = role.strip(), value.strip()
            if value and not value.startswith("?"):
                out.setdefault((match.group("pred"), value), role)
    return out


def licensed_roles(sentence: str, predicate: str, value: str, role: str) -> list[str]:
    """入力の助詞が許す役割。1 つ以下なら曖昧ではない。"""
    particle = particle_after(sentence, value)
    options = list(PARTICLE_ROLES.get(particle, ()))
    if particle == "が" and is_stative(sentence, predicate) and "対象" not in options:
        options.append("対象")
    if role not in options:
        options.append(role)
    return options


def argument_frames(path: Path) -> dict[str, Counter]:
    """train の gold から (述語 -> 役割の分布) を作る。

    **train だけから作る。** 測る集合の gold を使えば、辞書は答えを写しただけになる。
    """
    frames: dict[str, Counter] = defaultdict(Counter)
    if not path.is_file():
        return frames
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        gold = str(json.loads(line).get("target_jir") or "")
        for match in _ATOM.finditer(gold):
            for part in match.group("args").split(","):
                part = part.strip()
                if "=" not in part:
                    continue
                role, value = part.split("=", 1)
                if value.strip().startswith("?"):
                    continue
                frames[match.group("pred")][role.strip()] += 1
    return frames


def main() -> int:
    ap = argparse.ArgumentParser(description="役割の曖昧さと、その解ける度合い")
    ap.add_argument("--dataset", default="examples/v2_dev_v4.jsonl")
    ap.add_argument("--train", default="examples/v2_corpus_train_v4.jsonl")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    frames = argument_frames(Path(args.train))
    rows = [
        json.loads(x)
        for x in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    counts = Counter()
    by_pair: Counter = Counter()
    docs_with_ambiguity = 0
    docs_fixable = 0
    lexicon_correct = 0
    lexicon_wrong = 0
    lexicon_absent = 0

    for record in rows:
        sentence = str(record["input"])
        gold = str(record["target_jir"])
        try:
            rule = natural_to_jir(sentence)
        except Exception:
            rule = ""
        rule_slots = slots(rule)
        gold_slots = slots(gold)

        ambiguous_here = 0
        wrong_here = 0
        for (predicate, value), role in rule_slots.items():
            options = licensed_roles(sentence, predicate, value, role)
            if len(options) < 2:
                continue
            ambiguous_here += 1
            counts["ambiguous"] += 1
            gold_role = gold_slots.get((predicate, value))
            if gold_role is None:
                counts["no_gold_slot"] += 1
                continue
            counts["comparable"] += 1
            if gold_role == role:
                counts["default_right"] += 1
            else:
                counts["default_wrong"] += 1
                wrong_here += 1
                by_pair[f"{role} -> {gold_role}"] += 1

                # train の項構造辞書はこのスロットを解けるか
                distribution = frames.get(predicate)
                if not distribution:
                    lexicon_absent += 1
                elif distribution.most_common(1)[0][0] == gold_role:
                    lexicon_correct += 1
                else:
                    lexicon_wrong += 1

        if ambiguous_here:
            docs_with_ambiguity += 1
        try:
            already = bool(evaluate_jir_prediction(gold, rule).content_match)
        except Exception:
            already = False
        if wrong_here and not already:
            docs_fixable += 1

    comparable = max(counts["comparable"], 1)
    lines = [
        "# 役割の曖昧さ — ゲートを「選択の検出」で開く案の検証",
        "",
        f"データ: `{args.dataset}`  {len(rows)} 件",
        f"項構造辞書の出所: `{args.train}`（述語 {len(frames)} 種）",
        "",
        "## 曖昧スロット",
        "",
        "```text",
        f"曖昧スロット総数          {counts['ambiguous']}",
        f"  gold に対応が無い        {counts['no_gold_slot']}",
        f"  比較できる               {counts['comparable']}",
        f"既定が正しい               {counts['default_right']}"
        f"  = {counts['default_right'] / comparable:.1%}",
        f"既定が誤り                 {counts['default_wrong']}"
        f"  = {counts['default_wrong'] / comparable:.1%}",
        "",
        f"曖昧スロットを持つ文書      {docs_with_ambiguity}/{len(rows)}",
        f"既定の誤りを含み、かつ不正解 {docs_fixable}",
        "```",
        "",
        "## 誤りの向き",
        "",
        "```text",
    ]
    for pair, count in by_pair.most_common(10):
        lines.append(f"{count:5d}  {pair}")
    if not by_pair:
        lines.append("なし")
    lines += ["```", ""]

    total_wrong = max(counts["default_wrong"], 1)
    lines += [
        "## train の項構造辞書で解けるか",
        "",
        "既定が誤ったスロットについて、train の gold から作った",
        "「述語 -> 最頻の役割」が正解を出せるか。",
        "",
        "```text",
        f"辞書が正解を出す   {lexicon_correct}  = {lexicon_correct / total_wrong:.1%}",
        f"辞書が誤る         {lexicon_wrong}  = {lexicon_wrong / total_wrong:.1%}",
        f"述語が train に無い {lexicon_absent}  = {lexicon_absent / total_wrong:.1%}",
        "```",
        "",
    ]

    if lexicon_absent > lexicon_correct:
        lines += [
            "**述語が train に無い方が多い。** 辞書を引くだけでは解けない。",
            "解くには、未知の述語について項構造を**推定する**必要がある。",
            "これは CLAUDE.md §2.1 が NN へ割り当てた残差そのものである。",
            "",
        ]
    else:
        lines += [
            "**辞書で解ける方が多い。** まず語彙を作るのが先で、NN はその後である。",
            "",
        ]

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
