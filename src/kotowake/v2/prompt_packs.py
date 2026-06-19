"""LLM prompt packs for v2 candidate generation."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PromptPack:
    pack_id: str
    capability: str
    operator: str
    goal: str
    markers: tuple[str, ...]
    required_jir: tuple[str, ...]
    few_shot: tuple[dict[str, str], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.pack_id,
            "capability": self.capability,
            "operator": self.operator,
            "goal": self.goal,
            "markers": list(self.markers),
            "required_jir": list(self.required_jir),
            "few_shot": [dict(row) for row in self.few_shot],
        }

    def render_markdown(self) -> str:
        lines = [
            f"# {self.pack_id}",
            "",
            "You generate KOTOWAKE v2 candidate JSONL rows.",
            "Return only JSONL. Do not explain.",
            "",
            "Each row must have:",
            "",
            "```json",
            '{"id":"...","input":"...","target_jir":"...","metadata":{"capability":"'
            + self.capability
            + '","operator":"'
            + self.operator
            + '"}}',
            "```",
            "",
            f"Capability: {self.capability}",
            f"Operator: {self.operator}",
            f"Goal: {self.goal}",
            "",
            "Japanese markers:",
        ]
        lines.extend(f"- {marker}" for marker in self.markers)
        lines.extend(["", "Required JIR constructs:"])
        lines.extend(f"- {construct}" for construct in self.required_jir)
        lines.extend(
            [
                "",
                "Constraints:",
                "- Keep the LLM as a candidate generator, not the judge.",
                "- Do not output final answers.",
                "- Use Japanese-readable JIR, not raw JSON AST.",
                "- Include explicit truth values for non-true facts.",
                "- Make examples small enough for the authoring gate to inspect.",
                "",
                "Few-shot examples:",
            ]
        )
        for row in self.few_shot:
            lines.extend(
                [
                    "",
                    "```json",
                    json.dumps(row, ensure_ascii=False),
                    "```",
                ]
            )
        return "\n".join(lines) + "\n"


PROMPT_PACKS: tuple[PromptPack, ...] = (
    PromptPack(
        "l0-negation",
        "L0",
        "NOT",
        "Generate simple negative facts and matching questions.",
        ("ない", "わけではない", "とはいえない"),
        ("事実", "真理値=偽", "質問"),
        (
            {
                "id": "draft-l0-not-001",
                "input": "太郎が書類を提出したわけではない。太郎は提出したか？",
                "target_jir": "事実 F1: 提出する(主体=太郎, 対象=書類) = 偽\n質問 Q1: 提出する(主体=太郎, 対象=書類) = ?",
                "metadata": {"capability": "L0", "operator": "NOT"},
            },
        ),
    ),
    PromptPack(
        "l1-if-then",
        "L1",
        "IF_THEN",
        "Generate one-rule condition cases with one supporting fact.",
        ("ならば", "場合", "とき"),
        ("規則", "もし", "ならば", "質問"),
        (
            {
                "id": "draft-l1-rule-001",
                "input": "承認済なら公開可能である。資料は承認済である。公開可能か？",
                "target_jir": "規則 R1: もし 承認済(対象=資料)=真 ならば 公開可能(対象=資料)=真\n事実 F1: 承認済(対象=資料)=真\n質問 Q1: 公開可能(対象=資料) = ?",
                "metadata": {"capability": "L1", "operator": "IF_THEN"},
            },
        ),
    ),
    PromptPack(
        "l2-exception",
        "L2",
        "EXCEPT",
        "Generate exception or priority cases with competing conclusions.",
        ("ただし", "例外として", "優先"),
        ("規則", "例外", "優先", "質問"),
        (
            {
                "id": "draft-l2-except-001",
                "input": "承認済なら公開できる。ただし機密なら公開できない。資料は承認済かつ機密である。公開できるか？",
                "target_jir": "規則 R1: もし 承認済(対象=資料)=真 ならば 公開(対象=資料)=真\n例外 R2: もし 機密(対象=資料)=真 ならば 公開(対象=資料)=偽\n事実 F1: 承認済(対象=資料)=真\n事実 F2: 機密(対象=資料)=真\n質問 Q1: 公開(対象=資料) = ?",
                "metadata": {"capability": "L2", "operator": "EXCEPT"},
            },
        ),
    ),
    PromptPack(
        "l3-variable-rule",
        "L3",
        "VARIABLE_RULE",
        "Generate Datalog-style variable rules with one grounding fact.",
        ("なら", "任意の", "すべて"),
        ("?X", "規則", "事実", "質問"),
        (
            {
                "id": "draft-l3-var-001",
                "input": "会員なら入室可能である。花子は会員である。花子は入室可能か？",
                "target_jir": "規則 R1: もし 会員(主体=?X)=真 ならば 入室可能(主体=?X)=真\n事実 F1: 会員(主体=花子)=真\n質問 Q1: 入室可能(主体=花子) = ?",
                "metadata": {"capability": "L3", "operator": "VARIABLE_RULE"},
            },
        ),
    ),
    PromptPack(
        "l4-quantifier-focus",
        "L4",
        "QUANTIFIER",
        "Generate finite-domain quantifier or focus cases.",
        ("全員", "誰か", "だけ", "のみ"),
        ("量化", "存在", "全称", "限定", "only"),
        (
            {
                "id": "draft-l4-exists-001",
                "input": "太郎と花子は人である。太郎は提出した。誰かが提出したか？",
                "target_jir": "事実 D1: 人(主体=太郎)\n事実 D2: 人(主体=花子)\n事実 F1: 提出する(主体=太郎)=真\n量化 Q1: 存在 ?X in 人: 提出する(主体=?X) = 真",
                "metadata": {"capability": "L4", "operator": "EXISTS"},
            },
        ),
    ),
    PromptPack(
        "l5-closed-world-naf",
        "L5",
        "CLOSED_WORLD",
        "Generate closed-world or safe negation-as-failure cases.",
        ("証明できない", "閉じて考える", "登録されていない"),
        ("閉世界", "未証明", "規則"),
        (
            {
                "id": "draft-l5-cw-001",
                "input": "太郎と花子は人である。太郎は提出した。提出はこの範囲で閉じる。花子は提出したか？",
                "target_jir": "事実 D1: 人(主体=太郎)\n事実 D2: 人(主体=花子)\n事実 F1: 提出する(主体=太郎)=真\n閉世界 C1: 提出する(主体=?X) in 人\n質問 Q1: 提出する(主体=花子) = ?",
                "metadata": {"capability": "L5", "operator": "CLOSED_WORLD"},
            },
        ),
    ),
    PromptPack(
        "l6-constraint",
        "L6",
        "NUMERIC_CONSTRAINT",
        "Generate numeric, date, duration, set, or cardinality constraint cases.",
        ("以下", "以前", "以内", "含む", "少なくとも"),
        ("以下", "以前", "日数以内", "含む", "少なくとも"),
        (
            {
                "id": "draft-l6-num-001",
                "input": "商品Aの価格は80で予算は100である。価格が予算以下なら購入可能である。購入可能か？",
                "target_jir": "事実 F1: 価格(対象=商品A, 値=80)\n事実 F2: 予算(対象=商品A, 値=100)\n規則 R1: もし 価格(対象=?X, 値=?P)=真 かつ 予算(対象=?X, 値=?B)=真 かつ 以下(左=?P, 右=?B)=真 ならば 購入可能(対象=?X)=真\n質問 Q1: 購入可能(対象=商品A) = ?",
                "metadata": {"capability": "L6", "operator": "NUMERIC_CONSTRAINT"},
            },
        ),
    ),
)


def get_prompt_pack(pack_id: str) -> PromptPack:
    for pack in PROMPT_PACKS:
        if pack.pack_id == pack_id:
            return pack
    raise KeyError(pack_id)


def prompt_packs_for(capability: str | None = None) -> tuple[PromptPack, ...]:
    if capability is None:
        return PROMPT_PACKS
    return tuple(pack for pack in PROMPT_PACKS if pack.capability == capability)


def write_prompt_packs(output_dir: str | Path, packs: tuple[PromptPack, ...]) -> None:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    for pack in packs:
        (path / f"{pack.pack_id}.md").write_text(
            pack.render_markdown(),
            encoding="utf-8",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render v2 LLM prompt packs")
    parser.add_argument("--capability", help="Filter by capability, e.g. L6")
    parser.add_argument("--output-dir", help="Write one Markdown file per pack")
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args(argv)

    packs = prompt_packs_for(args.capability)
    if args.output_dir:
        write_prompt_packs(args.output_dir, packs)

    if args.format == "json":
        print(json.dumps([pack.to_dict() for pack in packs], ensure_ascii=False, indent=2))
    else:
        for pack in packs:
            print(pack.render_markdown())
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
