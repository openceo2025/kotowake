"""全ターン自然言語ループの実測（roadmap-v3 G6）。

2つを**分けて**測る。混ぜると入力層の弱さが機構の評価を汚す。

```text
A. ループ機構（入力層を迂回）
   gold JIR を直接与えて状態を作り、問い → 返答 → 結論 が回るかを測る。
   G6 が新しく作った部分だけの評価。

B. 全ターン自然言語（入力層込み）
   第1ターンから規則ブリッジを通す。G3（現在 18.7%）に律速される。
   低い数字が出るはずで、それは G6 ではなく G3 の問題である。
```

    python3 scripts/dialogue_loop_eval.py --output docs/reports/v2-g6-dialogue-loop.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.dialogue.conversation import (
    TURN_ANSWER,
    TURN_QUESTION,
    Conversation,
)
from kotowake.jir.parser import parse_document


def load(path: str) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def has_open_query(jir_text: str) -> bool:
    """質問があり、かつ規則を持つ（= 前提次第で答えが変わる）例か。"""
    try:
        document = parse_document(jir_text)
    except Exception:
        return False
    return bool(document.queries) and bool(document.rules)


def strip_facts(jir_text: str) -> str:
    """gold JIR から事実行だけを取り除く。

    dev_eval の例はすべて事実が揃っており、問いが必要になる状況が1つもない。
    「その前提が述べられていなかったら」という実データ由来の変形を作ることで、
    対話ループが本来対象とする未確定状況を再現する。
    作り話の例文ではなく、gold からの機械的な導出である。
    """
    return "\n".join(
        line
        for line in jir_text.splitlines()
        if not line.strip().startswith("事実")
    )


_MAX_TURNS = 8


def run_seeded(jir_text: str) -> dict:
    """A: gold JIR を種にしてループを回す。

    条件が複数ある規則では1回の返答で決まらないのが正しい挙動なので、
    決着するまで（上限まで）答え続けて収束を見る。
    """
    conv = Conversation()
    turn = conv.seed_jir(jir_text)
    record = {
        "asked": turn.kind == TURN_QUESTION,
        "reached_conclusion": turn.kind == TURN_ANSWER,
        "grounded": turn.grounded,
        "questions": 1 if turn.kind == TURN_QUESTION else 0,
        "error": turn.error,
    }

    replies = 0
    while turn.kind == TURN_QUESTION and replies < _MAX_TURNS:
        turn = conv.send("はい")
        replies += 1
        if turn.kind == TURN_QUESTION:
            record["questions"] += 1
    record["reached_conclusion"] = turn.kind == TURN_ANSWER
    record["grounded"] = turn.grounded
    record["replies"] = replies
    record["grounding_errors"] = list(turn.grounding_errors)
    return record


def run_natural(input_text: str) -> dict:
    """B: 第1ターンから自然文で回す。"""
    conv = Conversation()
    first = conv.send(input_text)
    record = {
        "first_turn_ok": first.kind not in ("エラー",),
        "asked": first.kind == TURN_QUESTION,
        "answered": first.kind == TURN_ANSWER,
        "reached_conclusion": first.kind == TURN_ANSWER,
        "error": first.error,
    }
    if first.kind == TURN_QUESTION:
        reply = conv.send("はい")
        record["reached_conclusion"] = reply.kind == TURN_ANSWER
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure the natural-language dialogue loop")
    ap.add_argument("--eval", default="examples/v2_dev_eval.jsonl")
    ap.add_argument("--output", default="docs/reports/v2-g6-dialogue-loop.md")
    args = ap.parse_args()

    rows = load(args.eval)
    candidates = [r for r in rows if has_open_query(str(r["target_jir"]))]
    print(f"{args.eval}: {len(rows)} examples, {len(candidates)} with rules + a query")

    seeded = [run_seeded(str(r["target_jir"])) for r in candidates]
    stripped = [run_seeded(strip_facts(str(r["target_jir"]))) for r in candidates]
    natural = [run_natural(str(r["input"])) for r in candidates]

    def rate(items, key):
        return sum(1 for i in items if i.get(key)) / max(len(items), 1)

    a_asked = rate(seeded, "asked")
    a_concl = rate(seeded, "reached_conclusion")
    a_ground = rate(seeded, "grounded")
    s_asked = rate(stripped, "asked")
    s_concl = rate(stripped, "reached_conclusion")
    s_ground = rate(stripped, "grounded")
    b_first = rate(natural, "first_turn_ok")
    b_concl = rate(natural, "reached_conclusion")

    from collections import Counter

    question_counts = Counter(item.get("questions", 0) for item in stripped)
    multi_question = sum(v for k, v in question_counts.items() if k >= 2)

    lines = [
        "# G6: 全ターン自然言語ループの実測",
        "",
        f"- eval set: `{args.eval}`（{len(rows)} 例）",
        f"- 対象: 規則と質問を両方持つ {len(candidates)} 例",
        "",
        "測定を2つに分ける。混ぜると入力層の弱さが機構の評価を汚すため。",
        "",
        "## A-1. gold JIR をそのまま与える（確定済みの場合）",
        "",
        "| 指標 | 値 |",
        "|---|---|",
        f"| 問いを立てた | {a_asked:.1%} |",
        f"| 結論へ到達 | **{a_concl:.1%}** |",
        f"| Trace 接地 | {a_ground:.1%} |",
        "",
        "**dev_eval の例はすべて事実が揃っており、問いが必要になる状況が1つもない**",
        f"（問いを立てた割合 {a_asked:.1%}）。つまり既存コーパスでは対話ループの",
        "中心部分（問い → 返答 → 結論）を評価できない。G5 で判明したのと同じ構造である。",
        "",
        "## A-2. 事実行を外して未確定にする（gold からの機械的導出）",
        "",
        "「その前提が述べられていなかったら」という変形。作り話ではなく gold の派生。",
        "",
        "| 指標 | 値 |",
        "|---|---|",
        f"| 問いを立てた | **{s_asked:.1%}** |",
        f"| 決着まで答え続けて結論へ到達 | **{s_concl:.1%}** |",
        f"| Trace 接地 | {s_ground:.1%} |",
        "",
        f"問いの回数の分布: `{dict(sorted(question_counts.items()))}`",
        "",
        f"**{multi_question} 例は問いを2回以上必要とした**"
        "（問い → 返答 → 再度の問い → 返答 → 結論）。",
        "条件が複数ある規則では1回の返答で決まらないのが正しい挙動である。",
        "",
        "## B. 全ターン自然言語（第1ターンから規則ブリッジを通す）",
        "",
        "| 指標 | 値 |",
        "|---|---|",
        f"| 第1ターンが変換できた | {b_first:.1%} |",
        f"| 結論へ到達 | **{b_concl:.1%}** |",
        "",
        "## 読み方",
        "",
        "A と B の差は **入力層（G3）の精度差** であって、対話ループの欠陥ではない。",
        "現在の規則ブリッジは凍結 test で content_match 18.7% であり、",
        "自然文の第1ターンはその精度に律速される。",
        "",
        "したがって G6 の完了は「機構が動くこと」であり、",
        "「任意の日本語で動くこと」ではない。後者は G3 のゲートである。",
        "",
    ]

    report = {
        "eval": args.eval,
        "examples": len(rows),
        "candidates": len(candidates),
        "seeded": {
            "asked": a_asked,
            "reached_conclusion": a_concl,
            "grounded": a_ground,
        },
        "seeded_facts_stripped": {
            "asked": s_asked,
            "reached_conclusion": s_concl,
            "grounded": s_ground,
            "question_counts": dict(sorted(question_counts.items())),
            "multi_question_examples": multi_question,
        },
        "natural": {"first_turn_ok": b_first, "reached_conclusion": b_concl},
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    out.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )

    print()
    print(f"A-1 (gold そのまま) asked={a_asked:.1%} conclusion={a_concl:.1%} grounded={a_ground:.1%}")
    print(f"A-2 (事実を外す)    asked={s_asked:.1%} conclusion={s_concl:.1%} grounded={s_ground:.1%}")
    print(f"B   (自然文込み)    first={b_first:.1%} conclusion={b_concl:.1%}")
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
