"""保守ゲートの下で、順位づけが実際に触れる範囲を測る（G2 -> NN の橋）。

保守ゲートは「規則層の出力が parse / validate / Trace-grounding を通るなら
上書きしない」。したがって NN が結果を変えうるのは**ゲートが開く件だけ**である。

```text
到達可能な純増 = ゲートが開く ∩ oracle が rule-only を超える
```

これが 0 なら、どんなモデルを訓練しても保守ゲート込みの成績は動かない。
P4-100 は calibration 全 1187 件でゲートが閉じたことに気付かず
「A と B は同等」と報告した。**同等ではなく未測定だった。**
訓練の前にここを測るのは、その誤りを繰り返さないためである。

    python3 scripts/gate_headroom.py --dataset examples/v2_dev_v4.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.p4_100.arms import gate_reason, uncovered_tokens
from kotowake.v2.typed_candidates import particle_after, typed_candidates


_ATOM = re.compile(r"[^\s(){}=,]+\((?P<args>[^()]*)\)")


def _has_ni_slot(sentence: str, jir: str) -> bool:
    """「に」に付いた値へ役割を与えているアトムがあるか。

    「に」は 相手 / 場所 / 時点 / 目的 / 方向 のどれにもなる。
    規則層はそこで既定値を選んでおり、選んだ場所が開ける場所である。
    """
    for match in _ATOM.finditer(jir):
        for part in match.group("args").split(","):
            part = part.strip()
            if "=" not in part:
                continue
            _role, value = part.split("=", 1)
            value = value.strip()
            if value and not value.startswith("?"):
                if particle_after(sentence, value) == "に":
                    return True
    return False


def content_match(gold: str, candidate: str) -> bool:
    try:
        return bool(evaluate_jir_prediction(gold, candidate).content_match)
    except Exception:
        return False


def gate_is_open(jir: str, sentence: str = "") -> tuple[bool, str]:
    """規則層が自分で失敗を認めているか。認めていなければゲートは閉じる。

    条件は**出荷側の `ConservativeArm` と同じ関数**から取る。
    測定側に同じ条件を書き直せば、測っているものと動いているものが
    黙って食い違う。
    """
    reason = gate_reason(jir, sentence)
    return (bool(reason), reason or "規則出力が健全")


def main() -> int:
    ap = argparse.ArgumentParser(description="保守ゲート下の到達可能な純増")
    ap.add_argument("--dataset", default="examples/v2_dev_v4.jsonl")
    ap.add_argument("--max-candidates", type=int, default=64)
    ap.add_argument(
        "--gate",
        choices=("failure", "ambiguity", "ni"),
        default="failure",
        help=(
            "failure: 規則層が失敗を認めたとき開く（現行）/ "
            "ambiguity: 型付き候補が立つとき開く（広い）/ "
            "ni: 「に」の役割を選んだときだけ開く（CLAUDE.md §2.2 が NN へ割り当てた箇所）"
        ),
    )
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    rows = [
        json.loads(x)
        for x in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    counts = Counter()
    reasons: Counter = Counter()
    reachable_ids: list[str] = []
    risk_ids: list[str] = []

    for record in rows:
        gold = str(record["target_jir"])
        try:
            rule = natural_to_jir(str(record["input"]))
        except Exception:
            rule = ""
        if uncovered_tokens(str(record["input"]), rule):
            counts["uncovered"] += 1

        rule_ok = content_match(gold, rule)
        counts["rule_ok"] += int(rule_ok)
        pool = typed_candidates(
            str(record["input"]), rule, max_candidates=args.max_candidates
        )
        oracle_ok = any(content_match(gold, c.jir) for c in pool)

        if args.gate == "failure":
            opened, reason = gate_is_open(rule)
        elif args.gate == "ambiguity":
            # 規則層が既定値を選んだ場所でだけ開く。
            # 型付き候補が 1 つでも立つことが「選んだ」ことの機械的な印である。
            opened = len(pool) > 1
            reason = "既定値を選んでいる" if opened else "読みが一意に決まる"
        else:
            # 「に」に限る。CLAUDE.md §2.2 が NN 補助と名指しした唯一の多義であり、
            # 実測でも規則層が最も弱い（dev_v4 で 21 スロット中 7 一致）。
            opened = _has_ni_slot(str(record["input"]), rule)
            reason = "「に」の役割を選んでいる" if opened else "「に」の選択が無い"
        counts["n"] += 1
        counts["open" if opened else "closed"] += 1
        reasons[reason] += 1

        if opened:
            # ゲートが開いた件だけが、順位づけで動きうる。
            if oracle_ok and not rule_ok:
                counts["reachable_gain"] += 1
                reachable_ids.append(str(record.get("id", "")))
            if rule_ok:
                # 正しい規則出力を上書きしうる = 破壊の危険がある件
                counts["at_risk"] += 1
                risk_ids.append(str(record.get("id", "")))
        else:
            if oracle_ok and not rule_ok:
                counts["blocked_gain"] += 1
                # 被覆をゲートに足せば届くのかを確かめる。
                if uncovered_tokens(str(record["input"]), rule):
                    counts["blocked_gain_uncovered"] += 1

    lines = [
        "# 保守ゲート下で順位づけが触れる範囲",
        "",
        f"データ: `{args.dataset}`  {counts['n']} 件",
        "",
        "```text",
        f"ゲートが開く    {counts['open']}/{counts['n']}",
        f"ゲートが閉じる  {counts['closed']}/{counts['n']}",
        "",
        f"到達可能な純増  {counts['reachable_gain']}   （開いた ∩ oracle > rule）",
        f"ゲートで塞がれた {counts['blocked_gain']}   （閉じた ∩ oracle > rule）",
        f"破壊しうる件    {counts['at_risk']}   （開いた ∩ rule が既に正解）",
        "",
        f"入力被覆が欠ける {counts['uncovered']}   （ゲートには入れていない信号）",
        f"  うち塞がれた伸びしろと重なる {counts['blocked_gain_uncovered']}"
        f"/{counts['blocked_gain']}",
        "```",
        "",
        "## ゲートが閉じた／開いた理由",
        "",
        "```text",
    ]
    for reason, count in reasons.most_common():
        lines.append(f"{count:5d}  {reason}")
    lines += ["```", ""]

    if counts["reachable_gain"] == 0:
        lines += [
            "## 判定",
            "",
            "**到達可能な純増が 0。** 保守ゲートの下では、どんな順位づけを訓練しても",
            "成績は動かない。ここで 3 seed を回しても測れるのは「動かないこと」であり、",
            "モデルの能力ではない。",
            "",
            "動かすには次のどちらかが要る。",
            "",
            "```text",
            "1. 候補集合を、ゲートが開く件まで届かせる",
            "2. ゲートの条件を変える（規則層が健全でも上書きを許す）",
            "```",
            "",
            "2 は N5 が悪化を出した経路そのものなので、根拠なしには開けない。",
            "",
        ]
    else:
        lines += [
            "## 判定",
            "",
            f"到達可能な純増 {counts['reachable_gain']} 件、破壊しうる件 "
            f"{counts['at_risk']} 件。",
            "順位づけの訓練に意味がある。",
            "",
            f"対象 ID（先頭 10）: {reachable_ids[:10]}",
            "",
        ]

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
