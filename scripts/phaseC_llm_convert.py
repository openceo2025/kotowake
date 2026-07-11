"""Phase C: LLM-augmented natural→JIR candidate generation + evaluation.

Takes examples from the frozen Phase A eval set, generates JIR candidates using
an LLM (Claude or any OpenAI-compatible API), validates through the deterministic
pipeline, and measures content_match improvement over the rule-only baseline.

The LLM is a candidate generator, not a teacher — all outputs pass through the
JIR parser/validator/logic-engine gate before acceptance.

Usage (WSL):
  cd /mnt/c/dev/kotowake && source .venv/bin/activate

  # Generate candidates using an API
  python3 scripts/phaseC_llm_convert.py \
    --data examples/v2_eval_phaseA.jsonl \
    --sample 20 \
    --output-dir data/phaseC

  # Or evaluate pre-generated candidates
  python3 scripts/phaseC_llm_convert.py \
    --data examples/v2_eval_phaseA.jsonl \
    --candidates data/phaseC/candidates.jsonl \
    --eval-only

Output:
  data/phaseC/candidates.jsonl    — raw LLM outputs (id, input, predicted_jir)
  data/phaseC/accepted.jsonl      — pipeline-validated examples
  data/phaseC/report.json         — evaluation report with content_match breakdown
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kotowake.evaluation.v2 import (
    AstSlotScores,
    evaluate_jir_prediction,
)
from kotowake.jir.parser import parse_document, JirParseError
from kotowake.jir.validator import ERROR, validate
from kotowake.nlp.converter import natural_to_jir_result
from kotowake.v2.dataset import V2Example, load_jsonl

# ══════════════════════════════════════════════════════════════════════════════
# Few-shot prompt for natural→JIR conversion
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """\
You are a precise Japanese-to-JIR converter for the KOTOWAKE reasoning system.

Your ONLY job: convert natural Japanese sentences into JIR (Japanese Intermediate
Representation) text. You are NOT a chatbot. You do NOT explain. You do NOT answer
questions. You output ONLY the JIR representation.

JIR is a line-oriented logical representation. Key syntax:

  # Facts (simple declarative sentences)
  事実 F1: 述語(役割=値, ...) = 真理値

  # Questions
  質問 Q1: 述語(役割=値, ...) = ?

  # Rules (conditional sentences: 〜ば/〜たら/〜なら/〜場合/〜とき)
  規則 R1: もし 条件リテラル = 真 ならば 結論リテラル = 真

  # Exceptions (ただし/ただ/一方で)
  例外 R2: もし 条件リテラル = 真 ならば 結論リテラル = 真

  # Priority
  優先: R2 > R1

  # Variable rules (全称 if-then)
  規則 R1: もし 人(主体=?X) = 真 ならば 死ぬ(主体=?X) = 真

  # Quantified queries (誰か/全員/だけ/しか)
  量化 Q1: 存在 ?X in 範囲: 述語(主体=?X) = 真
  量化 Q2: 全称 ?X in 範囲: 述語(主体=?X) = 真

  # Only/限定
  限定 F1: 述語(主体=X) = 真 only 主体 in 範囲

  # Closed world — IMPORTANT: 範囲 after "in" is a DOMAIN PREDICATE NAME, not a set!
  # NEVER write {A, B} — that is NOT valid JIR. Use pipe | for set values only in constraint atoms.
  # To close a domain, first declare domain facts (述語(主体=X)), then declare 閉世界.
  # Example: 利用可能な部屋はAとBのみ →
  #   事実 D1: 利用可能部屋(主体=A) = 真
  #   事実 D2: 利用可能部屋(主体=B) = 真
  #   閉世界 C1: 利用可能(主体=?X) in 利用可能部屋
  閉世界 C1: 述語(主体=?X) in ドメイン述語名

  # Constraints (numeric/date/set)
  質問 Q1: 以下(左=80, 右=100) = ?
  質問 Q1: 以前(左=2026-06-19, 右=2026-06-20) = ?

Truth values: 真, 偽, 推定真, 推定偽, 不明
Roles: 主体, 対象, 相手, 場所, 時点, 目的, 値, 左, 右, 可能, 義務, 禁止
Modality markers go inside the argument list: 提出する(主体=太郎, 可能)

CRITICAL RULES:
1. Output ONLY the JIR text. No markdown, no explanation, no ``` fences.
2. Each sentence in the input gets its own JIR statement(s).
3. Questions ending with か？ become 質問 lines.
4. Conditional 〜ば/〜たら/〜なら become 規則 lines.
5. ただし becomes 例外 lines.
6. Negation (〜ない/〜わけではない) → truth value = 偽.
7. 〜とは限らない → truth value = 不明.
8. 〜に違いない/〜だろう → truth value = 推定真.
9. 〜とは考えにくい → truth value = 推定偽.
10. 〜できる/〜可能 → include 可能 in arguments.
11. Use Japanese-readable predicate names derived from the main verb/noun.
12. Variable (?X) rules only when the sentence expresses a universal ("皆"/"すべて"/"任意の").
13. FORBIDDEN: {A, B} set literals — use ドメイン述語名 after "in" for 閉世界, or A|B inside constraint atoms.
14. FORBIDDEN: hash comments (# ...) in output.
15. Closed world (〜のみ/だけ/限り) → create domain facts (D1, D2...) + 閉世界 line.
16. Domain facts use IDs D1, D2... (not F1, F2) to distinguish them from regular facts.
17. FORBIDDEN: comma (,) to join conditions in 規則/例外 — use かつ on a separate line.
    Correct: 規則 R1: もし 条件1 = 真 かつ 条件2 = 真 ならば 結論 = 真
    Wrong:   規則 R1: もし 条件1 = 真, 条件2 = 真 ならば 結論 = 真
18. Every 事実/規則/例外/質問 line MUST be a complete, terminated line. Do not truncate output."""

FEW_SHOT_EXAMPLES: list[dict[str, str]] = [
    # L0: Simple fact + question
    {
        "input": "佐藤が報告書を提出した。佐藤は報告書を提出したか？",
        "output": "事実 F1: 提出する(主体=佐藤, 対象=報告書) = 真\n質問 Q1: 提出する(主体=佐藤, 対象=報告書) = ?",
    },
    # L0: Negation
    {
        "input": "花子は報告書を確認していない。花子は報告書を確認したか？",
        "output": "事実 F1: 確認する(主体=花子, 対象=報告書) = 偽\n質問 Q1: 確認する(主体=花子, 対象=報告書) = ?",
    },
    # L0: Unknown
    {
        "input": "次郎が申請を承認するとは限らない。",
        "output": "事実 F1: 承認する(主体=次郎, 対象=申請) = 不明",
    },
    # L0: Presumed true
    {
        "input": "部長は既に帰宅したに違いない。部長は帰宅したか？",
        "output": "事実 F1: 帰宅する(主体=部長) = 推定真\n質問 Q1: 帰宅する(主体=部長) = ?",
    },
    # L0: Modality
    {
        "input": "社員は日報を提出すべきだ。社員は日報を提出すべきか？",
        "output": "事実 F1: 提出する(主体=社員, 対象=日報, 義務) = 真\n質問 Q1: 提出する(主体=社員, 対象=日報, 義務) = ?",
    },
    # L1: Rule + fact + question
    {
        "input": "仕様変更がなければ納期短縮できる。今回は仕様変更はない。納期短縮は可能か？",
        "output": "規則 R1: もし 仕様変更() = 偽 ならば 納期短縮(可能) = 真\n事実 F1: 仕様変更() = 偽\n質問 Q1: 納期短縮(可能) = ?",
    },
    # L1: Missing premise
    {
        "input": "部品の在庫があれば出荷できる。今回は出荷は可能か？",
        "output": "規則 R1: もし 在庫あり(対象=部品) = 真 ならば 出荷(可能) = 真\n質問 Q1: 出荷(可能) = ?",
    },
    # L2: Exception
    {
        "input": "仕様変更がなければ納期短縮は可能。ただし部品納入が遅れた場合は不可。今回は仕様変更はなく、部品納入は遅れている。納期短縮は可能か？",
        "output": "規則 R1: もし 仕様変更() = 偽 ならば 納期短縮(可能) = 真\n例外 R2: もし 遅延(対象=部品納入) = 真 ならば 納期短縮(可能) = 偽\n事実 F1: 仕様変更() = 偽\n事実 F2: 遅延(対象=部品納入) = 真\n質問 Q1: 納期短縮(可能) = ?",
    },
    # L3: Variable rule
    {
        "input": "人は皆いつか死ぬ。ソクラテスは人である。ソクラテスは死ぬか？",
        "output": "規則 R1: もし 人(主体=?X) = 真 ならば 死ぬ(主体=?X) = 真\n事実 F1: 人(主体=ソクラテス) = 真\n質問 Q1: 死ぬ(主体=ソクラテス) = ?",
    },
    # L4: Exists quantifier
    {
        "input": "太郎と花子と次郎は候補者である。太郎は書類を提出した。候補者のうち誰かが書類を提出したか？",
        "output": "事実 D1: 候補者(主体=太郎) = 真\n事実 D2: 候補者(主体=花子) = 真\n事実 D3: 候補者(主体=次郎) = 真\n事実 F1: 提出する(主体=太郎, 対象=書類) = 真\n量化 Q1: 存在 ?X in 候補者: 提出する(主体=?X, 対象=書類) = 真",
    },
    # L4: Only/限定
    {
        "input": "入室したのは山本だけである。山本と中村と小林は参加者である。中村は入室したか？",
        "output": "事実 D1: 参加者(主体=山本) = 真\n事実 D2: 参加者(主体=中村) = 真\n事実 D3: 参加者(主体=小林) = 真\n限定 F1: 入室(主体=山本) = 真 only 主体 in 参加者\n質問 Q1: 入室(主体=中村) = ?",
    },
    # L5: Closed world (domain predicate pattern — DO NOT use {A,B} syntax)
    {
        "input": "太郎と花子は関係者であり、関係者はこの2名のみとする。太郎は報告書を提出した。花子は報告書を提出したか？",
        "output": "事実 D1: 関係者(主体=太郎) = 真\n事実 D2: 関係者(主体=花子) = 真\n事実 F1: 提出(主体=太郎, 対象=報告書) = 真\n閉世界 C1: 提出(主体=?X, 対象=報告書) in 関係者\n質問 Q1: 提出(主体=花子, 対象=報告書) = ?",
    },
    # L5: Closed world with separate domain predicate (only/のみ pattern)
    {
        "input": "利用可能な部屋は会議室Aと第一応接室のみ。共用ラウンジは利用可能か？",
        "output": "事実 D1: 部屋(主体=会議室A) = 真\n事実 D2: 部屋(主体=第一応接室) = 真\n閉世界 C1: 利用可能(主体=?X) in 部屋\n質問 Q1: 利用可能(主体=共用ラウンジ) = ?",
    },
    # L6: Numeric constraint
    {
        "input": "価格は80、予算は100である。価格は予算以下か？",
        "output": "事実 F1: 価格(値=80) = 真\n事実 F2: 予算(値=100) = 真\n質問 Q1: 以下(左=80, 右=100) = ?",
    },
    # L6: Date constraint
    {
        "input": "提出日は2026年6月19日、締切は2026年6月20日である。提出は締切以前か？",
        "output": "事実 F1: 提出日(値=2026-06-19) = 真\n事実 F2: 締切(値=2026-06-20) = 真\n質問 Q1: 以前(左=2026-06-19, 右=2026-06-20) = ?",
    },
]


def build_conversion_prompt(input_text: str) -> list[dict[str, str]]:
    """Build a few-shot prompt for converting one natural sentence to JIR."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]
    # Add few-shot examples
    for ex in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": ex["input"]})
        messages.append({"role": "assistant", "content": ex["output"]})
    # Add the target
    messages.append({"role": "user", "content": input_text})
    return messages


def build_batch_prompt(inputs: list[str]) -> list[dict[str, str]]:
    """Build a prompt for converting multiple sentences in one call.

    Returns a JSON array of {"input": ..., "jir": ...} objects.
    """
    system = {
        "role": "system",
        "content": (
            SYSTEM_PROMPT
            + "\n\nBATCH MODE: You will receive multiple inputs separated by '==='."
            "\nFor each input, output the JIR. Separate outputs with '==='."
            "\nDo NOT number them. Do NOT add any other text.\n\n"
            + "FEW-SHOT EXAMPLES:\n\n"
            + "\n===\n".join(
                f"INPUT: {ex['input']}\nOUTPUT: {ex['output']}"
                for ex in FEW_SHOT_EXAMPLES
            )
        ),
    }

    batch_input = "\n---\n".join(
        f"INPUT {i+1}: {inp}" for i, inp in enumerate(inputs)
    )

    return [
        system,
        {"role": "user", "content": batch_input + "\n\nOutput each JIR separated by '---'."},
    ]


# ══════════════════════════════════════════════════════════════════════════════
# LLM Calling (OpenAI-compatible, stdlib only)
# ══════════════════════════════════════════════════════════════════════════════


def call_openai_compatible(
    messages: list[dict[str, str]],
    *,
    base_url: str = "https://api.deepseek.com",
    model: str = "deepseek-v4-pro",
    api_key: str = "",
    temperature: float = 0.1,
    max_tokens: int = 4000,
    timeout: float = 120.0,
) -> str:
    """Call an OpenAI-compatible chat completions endpoint."""
    if not api_key:
        raise RuntimeError("API key is empty")

    endpoint = base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Request failed: {e}") from e

    try:
        return str(payload["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError("No message content in response") from e


# ══════════════════════════════════════════════════════════════════════════════
# Candidate generation & evaluation
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class CandidateResult:
    example_id: str
    input: str
    gold_jir: str
    predicted_jir: str
    parse_ok: bool
    valid_ok: bool
    content_match: bool
    predicate_accuracy: float = 0.0
    role_f1: float = 0.0
    truth_value_accuracy: float = 0.0
    error: str = ""
    capability: str = ""
    hardness: str = ""
    residual_type: str = ""
    # gold 非依存の受理ゲート: parse + validate + logic 実行が通るか。
    # gold の無い実運用データではこれが唯一の採否基準になる（C2→C1 の蒸留元）。
    logic_ok: bool = False
    accepted: bool = False
    # 同一入力に対する規則ブリッジの content_match（rule 対 LLM の公正比較用）。
    rule_content_match: bool = False


def _logic_ok(predicted_jir: str) -> bool:
    """gold なしで JIR が論理層まで通るかを判定する（受理ゲートの一部）。

    parse + to_logic + infer（量化/制約クエリ含む）が例外なく完了すれば True。
    V2Example.from_jir が正準経路（parse→AST→infer→trace）を実行するのでこれを再利用する。
    """
    if not predicted_jir or predicted_jir.startswith("#"):
        return False
    try:
        V2Example.from_jir(example_id="_gate", input="_", target_jir=predicted_jir)
        return True
    except Exception:
        return False


def _rule_content_match(example: V2Example) -> bool:
    """同一入力を規則ブリッジに通したときの content_match。"""
    try:
        rule_jir = natural_to_jir_result(example.input).jir
    except Exception:
        return False
    if not rule_jir:
        return False
    try:
        return bool(evaluate_jir_prediction(example.target_jir, rule_jir).content_match)
    except Exception:
        return False


def _try_generate_with_repair(
    example: V2Example,
    *,
    base_url: str,
    model: str,
    api_key: str,
    max_retries: int = 2,
) -> CandidateResult:
    """Generate a JIR candidate, with up to 2 self-repair retries on parse failure."""
    messages = build_conversion_prompt(example.input)

    # First attempt
    try:
        response = call_openai_compatible(
            messages,
            base_url=base_url,
            model=model,
            api_key=api_key,
        )
    except Exception as e:
        return CandidateResult(
            example_id=example.example_id,
            input=example.input,
            gold_jir=example.target_jir,
            predicted_jir=f"# api_error: {e}",
            parse_ok=False, valid_ok=False, content_match=False,
            error=str(e),
            capability=example.metadata.get("capability", ""),
            hardness=example.metadata.get("hardness", ""),
            residual_type=example.metadata.get("residual_type", ""),
        )

    result = _score_candidate(example, response)

    # Self-repair loop: on parse/validate failure, send error back for retry
    repair_messages = messages
    last_response = response
    for attempt in range(max_retries):
        if result.parse_ok:
            break
        repair_messages = repair_messages + [
            {"role": "assistant", "content": last_response},
            {"role": "user", "content": (
                f"Your JIR output has a syntax error:\n"
                f"  {result.error}\n\n"
                f"Fix the error and output the corrected JIR ONLY. "
                f"Reminders:\n"
                f"- Use かつ (not comma) to join multiple conditions.\n"
                f"- Do NOT use {{A, B}} — use a domain predicate name after 'in' for 閉世界.\n"
                f"- Every line must be complete (not truncated)."
            )},
        ]
        try:
            last_response = call_openai_compatible(
                repair_messages,
                base_url=base_url,
                model=model,
                api_key=api_key,
            )
            result = _score_candidate(example, last_response)
        except Exception:
            break  # keep previous result on repair failure

    return result


def generate_candidates_via_api(
    examples: list[V2Example],
    *,
    base_url: str = "https://api.deepseek.com",
    model: str = "deepseek-v4-pro",
    api_key: str = "",
    batch_size: int = 5,
) -> list[CandidateResult]:
    """Generate JIR candidates for each example via LLM API, with self-repair."""
    results: list[CandidateResult] = []

    for i in range(0, len(examples), batch_size):
        batch = examples[i : i + batch_size]
        print(f"  Processing batch {i // batch_size + 1}/{(len(examples) + batch_size - 1) // batch_size} "
              f"({i + 1}-{min(i + batch_size, len(examples))}/{len(examples)})")

        for example in batch:
            result = _try_generate_with_repair(
                example,
                base_url=base_url,
                model=model,
                api_key=api_key,
            )
            results.append(result)

    return results


def _score_candidate(example: V2Example, predicted_jir: str) -> CandidateResult:
    """Validate predicted JIR, compute content_match, acceptance gate, rule baseline."""
    scores = evaluate_jir_prediction(example.target_jir, predicted_jir)
    logic_ok = _logic_ok(predicted_jir)
    accepted = bool(scores.parse_ok and scores.valid_ok and logic_ok)

    return CandidateResult(
        example_id=example.example_id,
        input=example.input,
        gold_jir=example.target_jir,
        predicted_jir=predicted_jir,
        parse_ok=scores.parse_ok,
        valid_ok=scores.valid_ok,
        content_match=scores.content_match,
        predicate_accuracy=scores.predicate_accuracy,
        role_f1=scores.role_f1,
        truth_value_accuracy=scores.truth_value_accuracy,
        error=scores.error,
        capability=example.metadata.get("capability", ""),
        hardness=example.metadata.get("hardness", ""),
        residual_type=example.metadata.get("residual_type", ""),
        logic_ok=logic_ok,
        accepted=accepted,
        rule_content_match=_rule_content_match(example),
    )


def evaluate_candidates(
    results: list[CandidateResult],
) -> dict[str, Any]:
    """Build evaluation report from candidate results."""
    total = len(results)
    parse_ok = sum(1 for r in results if r.parse_ok)
    valid_ok = sum(1 for r in results if r.valid_ok)
    logic_ok = sum(1 for r in results if r.logic_ok)
    accepted = sum(1 for r in results if r.accepted)
    content_match = sum(1 for r in results if r.content_match)
    rule_content_match = sum(1 for r in results if r.rule_content_match)

    by_level: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "match": 0, "rule_match": 0}
    )
    by_residual: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "match": 0, "rule_match": 0}
    )

    for r in results:
        cap = r.capability or "?"
        rt = r.residual_type or "?"
        by_level[cap]["total"] += 1
        by_residual[rt]["total"] += 1
        if r.content_match:
            by_level[cap]["match"] += 1
            by_residual[rt]["match"] += 1
        if r.rule_content_match:
            by_level[cap]["rule_match"] += 1
            by_residual[rt]["rule_match"] += 1

    return {
        "total": total,
        "parse_ok": parse_ok,
        "valid_ok": valid_ok,
        "logic_ok": logic_ok,
        "accepted": accepted,
        "accepted_rate": accepted / max(total, 1),
        "content_match": content_match,
        "content_match_rate": content_match / max(total, 1),
        "rule_content_match": rule_content_match,
        "rule_content_match_rate": rule_content_match / max(total, 1),
        "by_level": {
            cap: {
                "total": d["total"],
                "match": d["match"],
                "rate": d["match"] / max(d["total"], 1),
                "rule_match": d["rule_match"],
                "rule_rate": d["rule_match"] / max(d["total"], 1),
            }
            for cap, d in sorted(by_level.items())
        },
        "by_residual_type": {
            rt: {
                "total": d["total"],
                "match": d["match"],
                "rate": d["match"] / max(d["total"], 1),
                "rule_match": d["rule_match"],
                "rule_rate": d["rule_match"] / max(d["total"], 1),
            }
            for rt, d in sorted(by_residual.items())
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# I/O
# ══════════════════════════════════════════════════════════════════════════════


def save_candidates_jsonl(results: list[CandidateResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({
                "id": r.example_id,
                "input": r.input,
                "gold_jir": r.gold_jir,
                "predicted_jir": r.predicted_jir,
                "parse_ok": r.parse_ok,
                "valid_ok": r.valid_ok,
                "logic_ok": r.logic_ok,
                "accepted": r.accepted,
                "content_match": r.content_match,
                "rule_content_match": r.rule_content_match,
            }, ensure_ascii=False) + "\n")


def save_accepted_jsonl(results: list[CandidateResult], path: Path) -> int:
    """受理ゲート（parse+valid+logic）を通った (自然文, JIR) ペアだけを書き出す。

    これが C2→C1 の蒸留元になる訓練データ。content_match（gold一致）ではなく
    accepted（gold非依存の妥当性）で選別する点が重要 — 実運用データには gold が無いため。
    """
    accepted = [r for r in results if r.accepted]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in accepted:
            f.write(json.dumps({
                "natural": r.input,
                "jir": r.predicted_jir,
                "content_match": r.content_match,
                "capability": r.capability,
                "residual_type": r.residual_type,
            }, ensure_ascii=False) + "\n")
    return len(accepted)


def load_candidates_jsonl(path: Path) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                candidates.append(json.loads(line))
    return candidates


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase C: LLM-augmented natural→JIR conversion + evaluation"
    )
    parser.add_argument("--data", default="examples/v2_eval_phaseA.jsonl",
                        help="Phase A eval set path")
    parser.add_argument("--sample", type=int, default=0,
                        help="Number of examples to sample (0=all)")
    parser.add_argument("--sample-seed", type=int, default=42,
                        help="Random seed for sampling")
    parser.add_argument("--capability", help="Filter by capability (L0-L6)")
    parser.add_argument("--hardness", help="Filter by hardness (easy/residual)")
    parser.add_argument("--output-dir", default="data/phaseC",
                        help="Output directory for candidates and reports")
    parser.add_argument("--candidates",
                        help="Pre-generated candidates JSONL (skip API call)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only evaluate pre-generated candidates")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args()

    # Load data
    all_examples = load_jsonl(args.data)
    print(f"Loaded {len(all_examples)} examples from {args.data}")

    # Filter
    examples = list(all_examples)
    if args.capability:
        examples = [e for e in examples if e.metadata.get("capability") == args.capability]
        print(f"Filtered to capability={args.capability}: {len(examples)}")
    if args.hardness:
        examples = [e for e in examples if e.metadata.get("hardness") == args.hardness]
        print(f"Filtered to hardness={args.hardness}: {len(examples)}")

    # Sample
    if args.sample and args.sample < len(examples):
        import random
        rng = random.Random(args.sample_seed)
        examples = rng.sample(examples, args.sample)
        print(f"Sampled {len(examples)} examples (seed={args.sample_seed})")

    output_dir = Path(args.output_dir)

    if args.eval_only or args.candidates:
        # Evaluate pre-generated candidates
        cand_path = Path(args.candidates) if args.candidates else output_dir / "candidates.jsonl"
        if not cand_path.exists():
            print(f"Error: candidates file not found: {cand_path}")
            return 1
        print(f"Loading candidates from {cand_path}")
        raw = load_candidates_jsonl(cand_path)

        # Match with examples
        results: list[CandidateResult] = []
        ex_by_id = {e.example_id: e for e in all_examples}
        for row in raw:
            ex = ex_by_id.get(row["id"])
            if ex is None:
                print(f"  Warning: example {row['id']} not found in dataset")
                continue
            result = _score_candidate(ex, row["predicted_jir"])
            results.append(result)
    else:
        # Generate via API
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            print(f"Error: {args.api_key_env} environment variable not set")
            print("Set it or use --candidates/--eval-only with pre-generated data")
            return 1

        print(f"Generating candidates via {args.model} ({args.base_url})")
        print(f"Examples: {len(examples)}, batch size: {args.batch_size}")
        results = generate_candidates_via_api(
            examples,
            base_url=args.base_url,
            model=args.model,
            api_key=api_key,
            batch_size=args.batch_size,
        )

        # Save candidates
        cand_path = output_dir / "candidates.jsonl"
        save_candidates_jsonl(results, cand_path)
        print(f"Saved {len(results)} candidates to {cand_path}")

    # Evaluate
    report = evaluate_candidates(results)

    # 由来（provenance）: 数字を後から誤解しないための必須メタデータ。
    is_full = not (args.sample and args.sample < len(all_examples)) and not args.capability and not args.hardness
    report["provenance"] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model if not (args.eval_only or args.candidates) else "pre_generated_candidates",
        "base_url": args.base_url if not (args.eval_only or args.candidates) else "",
        "eval_set": args.data,
        "eval_set_total": len(all_examples),
        "scored": report["total"],
        "sample": args.sample or None,
        "sample_seed": args.sample_seed,
        "capability_filter": args.capability or None,
        "hardness_filter": args.hardness or None,
        "is_full_set_run": bool(is_full),
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    # 受理ペア（蒸留用訓練データ）を書き出す
    accepted_path = output_dir / "accepted.jsonl"
    n_accepted = save_accepted_jsonl(results, accepted_path)

    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        t = max(report["total"], 1)
        print(f"\n{'='*64}")
        print("Phase C: LLM Natural→JIR Evaluation")
        print(f"{'='*64}")
        if not report["provenance"]["is_full_set_run"]:
            print("!! 部分実行（サンプル/フィルタ）。全体指標として引用しないこと。")
        print(f"model: {report['provenance']['model']}  "
              f"scored: {report['total']}/{report['provenance']['eval_set_total']}")
        print(f"parse_ok:  {report['parse_ok']}/{report['total']} ({report['parse_ok']/t:.1%})")
        print(f"valid_ok:  {report['valid_ok']}/{report['total']} ({report['valid_ok']/t:.1%})")
        print(f"logic_ok:  {report['logic_ok']}/{report['total']} ({report['logic_ok']/t:.1%})")
        print(f"accepted:  {report['accepted']}/{report['total']} ({report['accepted_rate']:.1%})  "
              f"(gold非依存の受理ゲート → accepted.jsonl {n_accepted}件)")
        print(f"content_match (LLM):  {report['content_match']}/{report['total']} ({report['content_match_rate']:.1%})")
        print(f"content_match (規則): {report['rule_content_match']}/{report['total']} ({report['rule_content_match_rate']:.1%})   ← 同一入力での公正比較")

        print("\nBy Level (LLM vs 規則, content_match):")
        for cap, d in sorted(report["by_level"].items()):
            print(f"  {cap}: LLM {d['match']}/{d['total']} ({d['rate']:.1%})   "
                  f"規則 {d['rule_match']}/{d['total']} ({d['rule_rate']:.1%})")

        print(f"\naccepted pairs → {accepted_path}  ({n_accepted}件)")
        print(f"full report    → {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
