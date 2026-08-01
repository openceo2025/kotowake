"""Paraphrase generation with per-candidate judging (P4-090A).

旧実装との違い:

```text
旧: 1応答 = 1レコード。応答内の複数行がそのまま束ねられ、judge は束を判定した。
新: 生成器は構造化 JSON の候補リストを返す。候補ごとにレコードを作り、
    候補ごとに独立して judge する。k は候補の個数を指す。
```

API 呼び出しは `caller` として注入する。既定の caller は存在しない
（呼び出し側が必ず渡す）。これにより通常のテストはネットワーク不要になる
（AGENTS.md §19.1）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Sequence

from .gates import decide_tier, run_mechanical_checks
from .provenance import (
    SCHEMA_VERSION,
    CandidateRecord,
    CorpusTier,
    ReviewStatus,
)
from .responses import parse_structured_response

GENERATOR_PROMPT_VERSION = "gen.p4-090.v1"
JUDGE_PROMPT_VERSION = "judge.p4-090.v1"

# messages -> 応答テキスト
Caller = Callable[[Sequence[dict[str, str]]], str]

GENERATOR_SYSTEM = """\
あなたは日本語パラフレーズ生成器です。与えられた文と同じ**論理的内容**を保ったまま、
異なる言い回し・文体・語彙で言い換えてください。

変えてはいけないもの:
- 事実の真偽（真/偽を反転させない）
- 否定の有無（「ない」を足さない・消さない）
- 様相の強度（「かもしれない」→「だ」、「とは限らない」→「ではない」は禁止）
- 義務・許可・禁止（「すべき」→「できる」は禁止）
- 固有名詞・数値・日付

出力は次の JSON のみ。説明・前置き・コードフェンス外の文字を出さないこと。
各要素は**1文字も改行を含まない1個のパラフレーズ**である。

{"paraphrases": ["言い換え1", "言い換え2", ...]}"""

JUDGE_SYSTEM = """\
あなたは日本語の意味保存判定器です。原文と**1個の**パラフレーズが同じ論理的内容を
持つかを厳密に判定してください。1つでも違反があれば REJECT。

1. 真理値の一致（原文が肯定ならパラフレーズも肯定）
2. 様相強度の保存（1段階の変化も許容しない）
   「かもしれない」→「だ」、「とは限らない」→「ではない」、「すべき」→「できる」は REJECT
3. 役割（主体・対象・相手など）の保存。省略は日本語として自然なら可
4. 固有名詞・数値・日付の保存

出力は次の JSON 1行のみ:
{"verdict": "ACCEPT" または "REJECT", "reason": "簡潔な理由", "confidence": 0.0-1.0}"""

PERSONA_INSTRUCTIONS: dict[str, str] = {
    "keigo": "敬語（です・ます調）で言い換えてください。",
    "business_casual": "ビジネス口語で言い換えてください。",
    "colloquial": "くだけた話し言葉（社内チャット風）で言い換えてください。",
    "zero_pronoun": "主語や目的語を省略した自然な日本語で言い換えてください。",
    # 「語順を入れ替えて」だけでは足りない。条件節と帰結節を反転させると
    # 分裂文になり、条件が**必要条件**として主張される。原文の規則は
    # **十分条件**なので、別の命題になる。独立 judge がこの形を 23/23 で
    # 落とした（docs/reports/v2-scramble-cleft.md）。
    #
    # 入れ替えてよいのは、助詞が役割を保持している項の並びだけである
    # （CLAUDE.md §2.2 の「語順の自由 → JIR 不変」はこの範囲の話）。
    "scramble": (
        "項の語順を入れ替えた自然な日本語で言い換えてください。"
        "助詞は必ず残し、どの項がどの役割かが変わらないようにしてください。"
        "例:「太郎が花子に本を渡した」→「花子に太郎が本を渡した」。"
        "条件文の場合、**条件節と帰結節の順序は入れ替えないでください**。"
        "「Xするのは〜の場合である」のような分裂文にすると、"
        "条件が必要条件に変わり、元の規則と別の意味になります。"
    ),
    "predicate_variant": "述語を別の動詞・表現で言い換えてください。",
}


def build_generator_messages(text: str, persona: str, k: int) -> list[dict[str, str]]:
    instruction = PERSONA_INSTRUCTIONS.get(persona, "異なる言い回しで言い換えてください。")
    return [
        {"role": "system", "content": GENERATOR_SYSTEM},
        {
            "role": "user",
            "content": (
                f"ペルソナ: {instruction}\n"
                f"候補数: {k}（{k}個の独立したパラフレーズを返すこと）\n\n"
                f"次の文を言い換えてください:\n{text}"
            ),
        },
    ]


def build_judge_messages(original: str, paraphrase: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {
            "role": "user",
            "content": (
                f"原文:\n{original}\n\nパラフレーズ:\n{paraphrase}\n\n"
                f"同じ論理的内容を保っているか判定してください。"
            ),
        },
    ]


@dataclass(frozen=True)
class JudgeVerdict:
    verdict: str = "REJECT"
    reason: str = ""
    confidence: float = 0.0
    malformed: bool = False


def parse_judge_verdict(raw: str) -> JudgeVerdict:
    """judge 応答をパースする。壊れていれば fail closed で REJECT。"""
    from .responses import _extract_json  # 同じフェンス処理を再利用する

    try:
        payload = _extract_json(raw)
    except ValueError as e:
        return JudgeVerdict(reason=f"judge_output_malformed: {e}", malformed=True)
    if not isinstance(payload, dict) or "verdict" not in payload:
        return JudgeVerdict(reason="judge_output_missing_verdict", malformed=True)
    verdict = str(payload.get("verdict", "REJECT")).strip().upper()
    try:
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    return JudgeVerdict(
        verdict=verdict,
        reason=str(payload.get("reason", "")),
        confidence=confidence,
    )


@dataclass(frozen=True)
class GenerationOutcome:
    records: tuple[CandidateRecord, ...] = ()
    generator_malformed: bool = False
    generator_error: str = ""
    dropped: tuple[tuple[str, str], ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "records": [r.to_jsonable() for r in self.records],
            "generator_malformed": self.generator_malformed,
            "generator_error": self.generator_error,
            "dropped": [list(d) for d in self.dropped],
        }


def generate_candidates(
    *,
    source_example_id: str,
    original: str,
    gold_jir: str,
    source_dataset: str,
    source_split: str,
    persona: str,
    k: int,
    generator: Caller,
    judge: Caller,
    generator_model: str,
    judge_model: str,
    root_example_id: str = "",
    generated_at: str = "",
) -> GenerationOutcome:
    """1つの元例から k 個の候補を作り、候補ごとに judge する。

    生成器の構造化出力が壊れていれば候補は0件になり、その事実が記録される。
    暗黙に受理される経路は存在しない。
    """
    timestamp = generated_at or datetime.now(timezone.utc).isoformat()

    raw = generator(build_generator_messages(original, persona, k))
    parsed = parse_structured_response(raw, original=original)
    if parsed.malformed:
        return GenerationOutcome(
            generator_malformed=True,
            generator_error=parsed.error,
            dropped=parsed.dropped,
        )

    records: list[CandidateRecord] = []
    for candidate in parsed.candidates[:k]:
        checks = run_mechanical_checks(original, candidate.text)

        # 機械的検査に落ちた候補へは judge を呼ばない（無駄な課金を避ける）。
        if checks.ok:
            verdict = parse_judge_verdict(judge(build_judge_messages(original, candidate.text)))
        else:
            verdict = JudgeVerdict(reason="skipped: mechanical checks failed")

        independent_approval = bool(
            checks.ok
            and verdict.verdict == "ACCEPT"
            and generator_model
            and judge_model
            and generator_model != judge_model
        )
        record = CandidateRecord(
            schema_version=SCHEMA_VERSION,
            source_example_id=source_example_id,
            root_example_id=root_example_id or source_example_id,
            original=original,
            paraphrase=candidate.text,
            gold_jir=gold_jir,
            source_dataset=source_dataset,
            source_split=source_split,
            persona=persona,
            generator_model=generator_model,
            judge_model=judge_model,
            generator_prompt_version=GENERATOR_PROMPT_VERSION,
            judge_prompt_version=JUDGE_PROMPT_VERSION,
            candidate_index=candidate.index,
            judge_verdict=verdict.verdict,
            judge_confidence=verdict.confidence,
            judge_reason=verdict.reason,
            mechanical_checks=checks,
            review_status=(
                ReviewStatus.APPROVED
                if independent_approval
                else ReviewStatus.NONE
            ),
            review_method=(
                f"independent_model:{judge_model}"
                if independent_approval
                else ""
            ),
            corpus_tier=CorpusTier.QUARANTINE,
            generated_at=timestamp,
        ).with_computed_ids()

        record = replace(record, corpus_tier=decide_tier(record).tier)
        records.append(record)

    return GenerationOutcome(records=tuple(records), dropped=parsed.dropped)
