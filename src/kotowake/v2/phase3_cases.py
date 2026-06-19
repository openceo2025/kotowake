"""Deterministic curated Phase 3 candidate set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .authoring import AuthoringCase, build_examples
from .dataset import dump_jsonl


PEOPLE = (
    "太郎",
    "花子",
    "次郎",
    "美咲",
    "健太",
    "直子",
    "佐藤",
    "高橋",
    "部長",
    "課長",
)
OBJECTS = (
    "書類",
    "報告書",
    "申請",
    "資料",
    "契約",
    "提案",
    "商品A",
    "商品B",
    "設備",
    "計画",
)
PREDICATES = (
    "提出する",
    "確認する",
    "承認する",
    "修正する",
    "記録する",
    "開始する",
    "完了する",
    "公開する",
)
TRUTH_VALUES = ("真", "偽", "不明", "推定真", "推定偽")


def phase3_curated_cases(limit: int = 200) -> tuple[AuthoringCase, ...]:
    cases: list[AuthoringCase] = []
    cases.extend(_l0_cases(40))
    cases.extend(_l1_cases(35))
    cases.extend(_l2_cases(30))
    cases.extend(_l3_cases(30))
    cases.extend(_l4_cases(25))
    cases.extend(_l5_cases(15))
    cases.extend(_l6_cases(25))
    return tuple(cases[:limit])


def dump_candidate_cases(cases: tuple[AuthoringCase, ...], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(
                json.dumps(
                    {
                        "id": case.example_id,
                        "input": case.input,
                        "target_jir": case.target_jir,
                        "metadata": dict(case.metadata),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )


def _l0_cases(count: int) -> list[AuthoringCase]:
    cases: list[AuthoringCase] = []
    for i in range(count):
        person = PEOPLE[i % len(PEOPLE)]
        obj = OBJECTS[i % len(OBJECTS)]
        pred = PREDICATES[i % len(PREDICATES)]
        value = TRUTH_VALUES[i % len(TRUTH_VALUES)]
        atom = f"{pred}(主体={person}, 対象={obj})"
        operator = {
            "真": "FACT",
            "偽": "NOT",
            "不明": "UNKNOWN",
            "推定真": "PRESUMED_TRUE",
            "推定偽": "PRESUMED_FALSE",
        }[value]
        target_jir = f"事実 F1: {atom} = {value}"
        natural = f"{person}が{obj}を{_natural_predicate(pred, value)}。"
        if value != "不明":
            target_jir += f"\n質問 Q1: {atom} = ?"
            natural += f"{person}は{obj}を{pred}か？"
        cases.append(
            AuthoringCase(
                f"phase3-l0-{i + 1:03d}",
                natural,
                target_jir,
                {"capability": "L0", "operator": operator, "phase": "3"},
            )
        )
    return cases


def _l1_cases(count: int) -> list[AuthoringCase]:
    cases: list[AuthoringCase] = []
    for i in range(count):
        item = OBJECTS[i % len(OBJECTS)]
        cond = f"承認済(対象={item})"
        conc = f"処理可能(対象={item})"
        if i < count - 10:
            jir = "\n".join(
                [
                    f"規則 R1: もし {cond}=真 ならば {conc}=真",
                    f"事実 F1: {cond}=真",
                    f"質問 Q1: {conc} = ?",
                ]
            )
            operator = "IF_THEN"
            text = f"{item}が承認済なら処理可能である。{item}は承認済である。処理可能か？"
        else:
            jir = "\n".join(
                [
                    f"規則 R1: もし {cond}=真 ならば {conc}=真",
                    f"質問 Q1: {conc} = ?",
                ]
            )
            operator = "MISSING_PREMISE"
            text = f"{item}が承認済なら処理可能である。{item}は処理可能か？"
        cases.append(
            AuthoringCase(
                f"phase3-l1-{i + 1:03d}",
                text,
                jir,
                {"capability": "L1", "operator": operator, "phase": "3"},
            )
        )
    return cases


def _l2_cases(count: int) -> list[AuthoringCase]:
    cases: list[AuthoringCase] = []
    for i in range(count):
        item = OBJECTS[i % len(OBJECTS)]
        if i < count // 2:
            jir = "\n".join(
                [
                    f"規則 R1: もし 承認済(対象={item})=真 ならば 公開(対象={item})=真",
                    f"例外 R2: もし 機密(対象={item})=真 ならば 公開(対象={item})=偽",
                    f"事実 F1: 承認済(対象={item})=真",
                    f"事実 F2: 機密(対象={item})=真",
                    f"質問 Q1: 公開(対象={item}) = ?",
                ]
            )
            operator = "EXCEPT"
            text = f"{item}は承認済なら公開できる。ただし機密なら公開できない。今回は両方成り立つ。公開できるか？"
        else:
            jir = "\n".join(
                [
                    f"規則 R1: もし 承認済(対象={item})=真 ならば 公開(対象={item})=真",
                    f"規則 R2: もし 差止(対象={item})=真 ならば 公開(対象={item})=偽",
                    "優先: R2 > R1",
                    f"事実 F1: 承認済(対象={item})=真",
                    f"事実 F2: 差止(対象={item})=真",
                    f"質問 Q1: 公開(対象={item}) = ?",
                ]
            )
            operator = "PRIORITY"
            text = f"{item}は承認済なら公開できる。差止なら公開できない。差止規則を優先する。公開できるか？"
        cases.append(
            AuthoringCase(
                f"phase3-l2-{i + 1:03d}",
                text,
                jir,
                {"capability": "L2", "operator": operator, "phase": "3"},
            )
        )
    return cases


def _l3_cases(count: int) -> list[AuthoringCase]:
    cases: list[AuthoringCase] = []
    for i in range(count):
        person = PEOPLE[i % len(PEOPLE)]
        group = ("会員", "社員", "担当者")[i % 3]
        result = ("入室可能", "閲覧可能", "要連絡")[i % 3]
        jir = "\n".join(
            [
                f"規則 R1: もし {group}(主体=?X)=真 ならば {result}(主体=?X)=真",
                f"事実 F1: {group}(主体={person})=真",
                f"質問 Q1: {result}(主体={person}) = ?",
            ]
        )
        cases.append(
            AuthoringCase(
                f"phase3-l3-{i + 1:03d}",
                f"{group}なら{result}である。{person}は{group}である。{person}は{result}か？",
                jir,
                {"capability": "L3", "operator": "VARIABLE_RULE", "phase": "3"},
            )
        )
    return cases


def _l4_cases(count: int) -> list[AuthoringCase]:
    cases: list[AuthoringCase] = []
    for i in range(count):
        a = PEOPLE[i % len(PEOPLE)]
        b = PEOPLE[(i + 1) % len(PEOPLE)]
        pred = ("提出する", "入室する", "参加する")[i % 3]
        obj_arg = ", 対象=書類" if pred == "提出する" else ""
        atom_a = f"{pred}(主体={a}{obj_arg})"
        atom_b = f"{pred}(主体={b}{obj_arg})"
        atom_x = f"{pred}(主体=?X{obj_arg})"
        if i < 10:
            jir = "\n".join(
                [
                    f"事実 D1: 人(主体={a})",
                    f"事実 D2: 人(主体={b})",
                    f"事実 F1: {atom_a}",
                    f"量化 Q1: 存在 ?X in 人: {atom_x} = 真",
                ]
            )
            operator = "EXISTS"
            text = f"{a}と{b}は人である。{a}は{pred}。誰かが{pred}か？"
        elif i < 20:
            jir = "\n".join(
                [
                    f"事実 D1: 人(主体={a})",
                    f"事実 D2: 人(主体={b})",
                    f"事実 F1: {atom_a}",
                    f"事実 F2: {atom_b}",
                    f"量化 Q1: 全称 ?X in 人: {atom_x} = 真",
                ]
            )
            operator = "FOR_ALL"
            text = f"{a}と{b}は人である。二人とも{pred}。全員が{pred}か？"
        else:
            jir = "\n".join(
                [
                    f"事実 D1: 人(主体={a})",
                    f"事実 D2: 人(主体={b})",
                    f"限定 F1: {atom_a} = 真 only 主体 in 人",
                    f"質問 Q1: {atom_b} = ?",
                ]
            )
            operator = "ONLY"
            text = f"{a}と{b}は人である。{pred}のは{a}だけである。{b}は{pred}か？"
        cases.append(
            AuthoringCase(
                f"phase3-l4-{i + 1:03d}",
                text,
                jir,
                {"capability": "L4", "operator": operator, "phase": "3"},
            )
        )
    return cases


def _l5_cases(count: int) -> list[AuthoringCase]:
    cases: list[AuthoringCase] = []
    for i in range(count):
        a = PEOPLE[i % len(PEOPLE)]
        b = PEOPLE[(i + 1) % len(PEOPLE)]
        if i < 8:
            jir = "\n".join(
                [
                    f"事実 D1: 人(主体={a})",
                    f"事実 D2: 人(主体={b})",
                    f"事実 F1: 提出する(主体={a}, 対象=書類)",
                    "閉世界 C1: 提出する(主体=?X, 対象=書類) in 人",
                    f"質問 Q1: 提出する(主体={b}, 対象=書類) = ?",
                ]
            )
            operator = "CLOSED_WORLD"
            text = f"{a}と{b}は人である。提出者は閉じた範囲で考える。{b}は書類を提出したか？"
        else:
            jir = "\n".join(
                [
                    f"事実 D1: 人(主体={a})",
                    f"事実 D2: 人(主体={b})",
                    f"事実 F1: 承認済(主体={a})",
                    "規則 R1: もし 人(主体=?X)=真 かつ 未証明 承認済(主体=?X)=真 ならば 要確認(主体=?X)=真",
                    f"質問 Q1: 要確認(主体={b}) = ?",
                ]
            )
            operator = "NAF"
            text = f"{a}と{b}は人である。承認済と証明できない人は要確認である。{b}は要確認か？"
        cases.append(
            AuthoringCase(
                f"phase3-l5-{i + 1:03d}",
                text,
                jir,
                {"capability": "L5", "operator": operator, "phase": "3"},
            )
        )
    return cases


def _l6_cases(count: int) -> list[AuthoringCase]:
    cases: list[AuthoringCase] = []
    for i in range(count):
        if i < 10:
            price = 70 + i
            budget = 80 + i
            item = f"商品{i + 1}"
            jir = "\n".join(
                [
                    f"事実 F1: 価格(対象={item}, 値={price})",
                    f"事実 F2: 予算(対象={item}, 値={budget})",
                    "規則 R1: もし 価格(対象=?X, 値=?P)=真 かつ 予算(対象=?X, 値=?B)=真 かつ 以下(左=?P, 右=?B)=真 ならば 購入可能(対象=?X)=真",
                    f"質問 Q1: 購入可能(対象={item}) = ?",
                ]
            )
            operator = "NUMERIC_CONSTRAINT"
            text = f"{item}の価格は{price}で予算は{budget}である。価格が予算以下なら購入可能である。購入可能か？"
        elif i < 15:
            day = 10 + i
            jir = f"質問 Q1: 以前(左=2026-06-{day}, 右=2026-06-{day + 1}) = ?"
            operator = "DATE_CONSTRAINT"
            text = f"2026年6月{day}日は翌日以前か？"
        elif i < 20:
            day = 1 + (i - 15)
            jir = f"質問 Q1: 日数以内(開始=2026-06-{day:02d}, 終了=2026-06-{day + 2:02d}, 日数=3) = ?"
            operator = "DURATION_CONSTRAINT"
            text = f"2026年6月{day}日から2日後までは3日以内か？"
        else:
            members = "太郎|花子|次郎"
            if i % 2 == 0:
                jir = f"質問 Q1: 含む(集合={members}, 要素=太郎) = ?"
                operator = "SET_CONSTRAINT"
                text = "対象者に太郎は含まれるか？"
            else:
                jir = f"質問 Q1: 少なくとも(集合={members}, 個数=3) = ?"
                operator = "CARDINALITY_CONSTRAINT"
                text = "対象者は少なくとも3人いるか？"
        cases.append(
            AuthoringCase(
                f"phase3-l6-{i + 1:03d}",
                text,
                jir,
                {"capability": "L6", "operator": operator, "phase": "3"},
            )
        )
    return cases


def _natural_predicate(predicate: str, value: str) -> str:
    if value == "偽":
        return predicate + "わけではない"
    if value == "不明":
        return predicate + "とは限らない"
    if value == "推定真":
        return predicate + "に違いない"
    if value == "推定偽":
        return predicate + "とは考えにくい"
    return predicate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build curated Phase 3 examples")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--candidates-output")
    parser.add_argument("--golden-output")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--fail-on-reject", action="store_true")
    args = parser.parse_args(argv)

    cases = phase3_curated_cases(args.limit)
    result = build_examples(cases)
    if args.candidates_output:
        dump_candidate_cases(cases, args.candidates_output)
    if args.golden_output:
        dump_jsonl(result.examples, args.golden_output)

    payload = result.to_jsonable()
    payload["cases"] = len(cases)
    if args.format == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"cases: {payload['cases']}")
        print(f"accepted: {payload['accepted']}")
        print(f"rejected: {payload['rejected']}")

    return 1 if args.fail_on_reject and not result.ok else 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
