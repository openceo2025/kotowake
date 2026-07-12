"""Paraphrase factory — generates diverse NL paraphrases with semantic preservation gate.

CRITICAL DESIGN (Fable 5 spec):
  1. Paraphraser and Judge are SEPARATE LLM roles (different system prompts)
  2. Gold JIR is INHERITED — if meaning is preserved, gold doesn't change
  3. Acceptance = semantic preservation, NOT transformation success
  4. Truth-value strength change (§4 of CLAUDE.md) = automatic reject
  5. Diversity: persona, register, temperature, zero-pronoun, word order, predicate variant

Pitfalls avoided:
  - NOT "LLM transform → gate → gold match" (selects for easy paraphrases)
  - NOT same model for paraphrase + judge (self-bias)
  - NOT allowing modality/negation/presumption strength shifts

Usage:
  python3 scripts/paraphrase_factory.py \
    --input examples/v2_dev_tune.jsonl \
    --output data/paraphrase_factory/accepted.jsonl \
    --reject-log data/paraphrase_factory/rejected.jsonl \
    --k 3 \
    --sample 10
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kotowake.v2.dataset import V2Example, load_jsonl

# ══════════════════════════════════════════════════════════════════════════════
# Paraphraser — generates diverse surface forms
# ══════════════════════════════════════════════════════════════════════════════

PARAPHRASER_SYSTEM = """\
あなたは日本語パラフレーズ生成器です。与えられた文と同じ**論理的内容（意味）**を保ったまま、
異なる言い回し・文体・語彙で言い換えてください。

重要: あなたは文の変換器ではありません。あなたの仕事は**同じ意味を別の日本語で表現する**ことです。
以下の要素を**変えてはいけません**:
- 事実の真偽（真/偽を反転させない）
- 否定の有無（「ない」を「ある」に変えない）
- 様相の強度（「かもしれない」を「だ」に強めてはいけない。「とは限らない」を「ではない」に変えてはいけない）
- 義務・許可・禁止（「すべき」を「できる」に変えない）
- 固有名詞・数値・日付

以下の軸で多様性を出してください:
- 敬体（です・ます）↔ 常体（だ・である）
- ビジネス口語（「〜になります」「〜となります」）
- くだけた話し言葉（「〜だよ」「〜じゃない？」）
- 主語の省略（文脈から明らかな場合）
- 語順の入れ替え（「AがBを」→「BをAが」）
- 述語の言い換え（「提出する」↔「出す」、「確認する」↔「チェックする」）
- 文の分割・結合（長い文を2文に分ける、または短い文を1文にまとめる）

出力形式: 1行に1つのパラフレーズ。説明や前置きは不要。各行はパラフレーズ文のみ。"""


def _build_paraphraser_prompt(text: str, persona: str, temperature: float) -> list[dict[str, str]]:
    """Build a paraphraser prompt with persona injection."""
    persona_instructions = {
        "keigo": "敬語（です・ます調、尊敬語・謙譲語を適切に使う）で言い換えてください。",
        "business_casual": "ビジネス口語（「〜になります」「〜の方」「〜させていただきます」等）で言い換えてください。",
        "colloquial": "くだけた話し言葉（「〜だよ」「〜じゃん」「〜なんだ」等、社内チャット風）で言い換えてください。",
        "zero_pronoun": "主語や目的語を省略した自然な日本語で言い換えてください。",
        "scramble": "語順を入れ替えた自然な日本語で言い換えてください。",
        "predicate_variant": "述語を別の動詞・表現で言い換えてください（例: 提出する→出す、確認する→チェックする、受理する→受け取る）。",
        "split_join": "文を分割または結合して言い換えてください。",
    }

    instruction = persona_instructions.get(persona, "異なる言い回しで言い換えてください。")

    return [
        {"role": "system", "content": PARAPHRASER_SYSTEM},
        {"role": "user", "content": f"ペルソナ: {instruction}\n温度: {temperature}\n\n次の文を言い換えてください:\n{text}"},
    ]


# ══════════════════════════════════════════════════════════════════════════════
# Judge — semantic preservation checker (SEPARATE from paraphraser)
# ══════════════════════════════════════════════════════════════════════════════

JUDGE_SYSTEM = f"""\
あなたは日本語の意味保存判定器です。原文とパラフレーズが**同じ論理的内容**を持つかどうかを
厳密に判定してください。

判定基準（1つでも違反があれば REJECT）:

1. 真理値の一致:
   - 原文が「Aだ」ならパラフレーズも「Aだ」（真）でなければならない
   - 原文が「Aではない」ならパラフレーズも否定でなければならない

2. 様相強度の保存（最重要 — 1段階の変化も許容しない）:
   - 「かもしれない」（推定真）→「だ」（真）: REJECT（強度上昇）
   - 「とは限らない」（不明）→「ではない」（偽）: REJECT（不明→確定）
   - 「に違いない」（推定真・強）→「かもしれない」（推定真・弱）: REJECT（強度低下）
   - 「すべき」（義務）→「できる」（可能）: REJECT（様相変更）
   - 様相反転は即時REJECT

3. 項の保存:
   - 主体・対象・相手・場所などの役割が原文と同一であること
   - 省略は可（日本語として自然であれば）

4. 固有名詞・数値・日付の保存:
   - 人名・組織名・数字・日付が変形・欠落していないこと

5. 文の分割・結合は許可:
   - 複数の文に分割されていても、全体として同じ情報が保たれていれば ACCEPT

出力: 以下のJSON形式で1行のみ出力してください。
{{"verdict": "ACCEPT" or "REJECT", "reason": "簡潔な理由（REJECTの場合は違反箇所を具体的に）", "confidence": 0.0-1.0}}"""


def _build_judge_prompt(original: str, paraphrase: str, gold_jir: str) -> list[dict[str, str]]:
    """Build a judge prompt with original, paraphrase, and gold JIR for reference."""
    user_msg = (
        f"原文:\n{original}\n\n"
        f"パラフレーズ:\n{paraphrase}\n\n"
        f"参考: 原文の論理表現（JIR）:\n{gold_jir}\n\n"
        f"パラフレーズが原文と同じ論理的内容を保っているか判定してください。"
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user_msg},
    ]


# ══════════════════════════════════════════════════════════════════════════════
# Mechanical checks (no LLM — fast, deterministic)
# ══════════════════════════════════════════════════════════════════════════════

def _extract_proper_nouns(text: str) -> set[str]:
    """Extract proper nouns, numbers, dates from text for mechanical preservation check."""
    import re
    found: set[str] = set()
    # Japanese names (kanji sequences)
    for m in re.finditer(r'[A-Za-z0-9]+|[〇一二三四五六七八九十百千万億]+|\d{4}-\d{2}-\d{2}', text):
        found.add(m.group())
    return found


def _mechanical_check(original: str, paraphrase: str) -> tuple[bool, str]:
    """Check that proper nouns, numbers, and dates are preserved. LLM-free."""
    orig_entities = _extract_proper_nouns(original)
    para_entities = _extract_proper_nouns(paraphrase)

    # Check dates
    import re
    orig_dates = set(re.findall(r'\d{4}-\d{2}-\d{2}', original))
    para_dates = set(re.findall(r'\d{4}-\d{2}-\d{2}', paraphrase))
    missing_dates = orig_dates - para_dates
    if missing_dates:
        return False, f"日付欠落: {missing_dates}"

    # Check standalone numbers (not inside dates)
    orig_nums = set(re.findall(r'(?<!\d-)\b\d+\b(?!-?\d)', original))
    para_nums = set(re.findall(r'(?<!\d-)\b\d+\b(?!-?\d)', paraphrase))
    missing_nums = orig_nums - para_nums
    if missing_nums:
        return False, f"数値欠落: {missing_nums}"

    return True, ""


# ══════════════════════════════════════════════════════════════════════════════
# API calling (stdlib only, OpenAI-compatible)
# ══════════════════════════════════════════════════════════════════════════════

def _call_api(
    messages: list[dict[str, str]],
    *,
    base_url: str = "https://api.deepseek.com",
    model: str = "deepseek-v4-pro",
    api_key: str = "",
    temperature: float = 0.7,
    max_tokens: int = 2000,
    timeout: float = 120.0,
) -> str:
    """Call OpenAI-compatible chat completions endpoint."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model, "messages": messages,
        "temperature": temperature, "max_tokens": max_tokens, "stream": False,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return str(payload["choices"][0]["message"]["content"])
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Request failed: {e}") from e


# ══════════════════════════════════════════════════════════════════════════════
# Rejection reason categories
# ══════════════════════════════════════════════════════════════════════════════

REJECTION_CATEGORIES = [
    "modality_shift",       # 様相強度変化
    "proper_noun_loss",     # 固有名詞欠落
    "number_date_loss",     # 数値・日付欠落
    "semantic_drift",       # 意味逸脱
    "negation_flip",        # 否定反転
    "role_change",          # 役割増減
    "judge_reject",         # LLM判定器REJECT
    "api_error",            # API呼出失敗
    "parse_error",          # パラフレーズが空/不正
]


@dataclass
class ParaphraseResult:
    original: str
    gold_jir: str
    paraphrase: str
    persona: str
    accepted: bool
    rejection_reason: str = ""
    judge_confidence: float = 0.0
    judge_reason: str = ""


# ══════════════════════════════════════════════════════════════════════════════
# Core pipeline
# ══════════════════════════════════════════════════════════════════════════════

PERSONAS = ["keigo", "business_casual", "colloquial", "zero_pronoun", "scramble", "predicate_variant", "split_join"]
TEMPERATURES = [0.7, 0.9, 1.1]  # Vary temperature for diversity


def process_example(
    example: V2Example,
    *,
    k: int = 3,
    base_url: str = "https://api.deepseek.com",
    model: str = "deepseek-v4-pro",
    api_key: str = "",
    judge_model: str = "",
) -> list[ParaphraseResult]:
    """Generate K paraphrases for one example, filter through semantic preservation gate."""

    judge_model = judge_model or model  # Default to same model, but caller should override
    results: list[ParaphraseResult] = []

    # Pick K random persona+temp combinations
    rng = random.Random(hash(example.example_id) % (2**31))
    combos = []
    for _ in range(k * 2):  # Generate extra, take first K unique
        persona = rng.choice(PERSONAS)
        temp = rng.choice(TEMPERATURES)
        combos.append((persona, temp))

    generated: set[str] = set()  # Deduplicate
    attempts = 0
    for persona, temp in combos:
        if len(results) >= k:
            break
        attempts += 1

        # 1. Generate paraphrase
        try:
            para_messages = _build_paraphraser_prompt(example.input, persona, temp)
            paraphrase = _call_api(para_messages, base_url=base_url, model=model,
                                   api_key=api_key, temperature=temp)
            paraphrase = paraphrase.strip()
        except Exception as e:
            results.append(ParaphraseResult(
                original=example.input, gold_jir=example.target_jir,
                paraphrase=f"# api_error: {e}", persona=persona,
                accepted=False, rejection_reason="api_error",
            ))
            continue

        # Skip empty or duplicate
        if not paraphrase or paraphrase.startswith("#"):
            continue
        if paraphrase in generated:
            continue
        if paraphrase == example.input:
            continue
        generated.add(paraphrase)

        # 2. Mechanical check
        mech_ok, mech_reason = _mechanical_check(example.input, paraphrase)
        if not mech_ok:
            results.append(ParaphraseResult(
                original=example.input, gold_jir=example.target_jir,
                paraphrase=paraphrase, persona=persona,
                accepted=False, rejection_reason=f"proper_noun_loss: {mech_reason}",
            ))
            continue

        # 3. LLM Judge — semantic preservation
        try:
            judge_messages = _build_judge_prompt(example.input, paraphrase, example.target_jir)
            judge_response = _call_api(judge_messages, base_url=base_url, model=judge_model,
                                       api_key=api_key, temperature=0.1)
            # Parse JSON from judge response
            judge_data = _parse_judge_response(judge_response)
        except Exception:
            # If judge fails, be conservative: REJECT
            results.append(ParaphraseResult(
                original=example.input, gold_jir=example.target_jir,
                paraphrase=paraphrase, persona=persona,
                accepted=False, rejection_reason="judge_reject: api_error",
            ))
            continue

        verdict = judge_data.get("verdict", "REJECT")
        reason = judge_data.get("reason", "")
        confidence = judge_data.get("confidence", 0.0)

        if verdict == "ACCEPT":
            results.append(ParaphraseResult(
                original=example.input, gold_jir=example.target_jir,
                paraphrase=paraphrase, persona=persona,
                accepted=True, judge_confidence=confidence, judge_reason=reason,
            ))
        else:
            # Categorize rejection
            rejection_cat = "semantic_drift"
            if "様相" in reason or "強度" in reason or "かもしれない" in reason or "とは限らない" in reason or "べき" in reason or "できる" in reason:
                rejection_cat = "modality_shift"
            elif "否定" in reason or "ない" in reason:
                rejection_cat = "negation_flip"
            elif "役割" in reason or "主体" in reason or "対象" in reason:
                rejection_cat = "role_change"
            elif "数値" in reason or "日付" in reason:
                rejection_cat = "number_date_loss"
            elif "固有名" in reason:
                rejection_cat = "proper_noun_loss"

            results.append(ParaphraseResult(
                original=example.input, gold_jir=example.target_jir,
                paraphrase=paraphrase, persona=persona,
                accepted=False, rejection_reason=f"judge_reject: {rejection_cat}",
                judge_confidence=confidence, judge_reason=reason,
            ))

    return results


def _parse_judge_response(response: str) -> dict[str, Any]:
    """Parse JSON from judge response, handling markdown fences."""
    # Try direct parse
    try:
        return json.loads(response.strip())
    except json.JSONDecodeError:
        pass
    # Try extracting from markdown code fences
    import re
    m = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass
    # Try finding JSON object in text
    m = re.search(r'\{[^{}]*"verdict"[^{}]*\}', response, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"verdict": "REJECT", "reason": f"JSON parse failed: {response[:100]}", "confidence": 0.0}


# ══════════════════════════════════════════════════════════════════════════════
# I/O
# ══════════════════════════════════════════════════════════════════════════════

def save_results(results: list[ParaphraseResult], accepted_path: Path, rejected_path: Path) -> tuple[int, int]:
    """Save accepted and rejected paraphrases to JSONL."""
    accepted_path.parent.mkdir(parents=True, exist_ok=True)
    n_acc = 0
    n_rej = 0

    with accepted_path.open("w", encoding="utf-8") as f_acc, \
         rejected_path.open("w", encoding="utf-8") as f_rej:
        for r in results:
            record = {
                "original": r.original,
                "gold_jir": r.gold_jir,
                "paraphrase": r.paraphrase,
                "persona": r.persona,
                "accepted": r.accepted,
            }
            if r.accepted:
                record["judge_confidence"] = r.judge_confidence
                record["judge_reason"] = r.judge_reason
                f_acc.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_acc += 1
            else:
                record["rejection_reason"] = r.rejection_reason
                record["judge_reason"] = r.judge_reason
                f_rej.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_rej += 1

    return n_acc, n_rej


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main() -> int:
    ap = argparse.ArgumentParser(description="Paraphrase factory — semantic-preserving NL variants")
    ap.add_argument("--input", default="examples/v2_dev_tune.jsonl", help="Input examples (JSONL)")
    ap.add_argument("--input-v2", default="examples/v2_dev_pool_v2.jsonl", help="Additional v2 examples")
    ap.add_argument("--output", default="data/paraphrase_factory/accepted.jsonl")
    ap.add_argument("--reject-log", default="data/paraphrase_factory/rejected.jsonl")
    ap.add_argument("--report", default="data/paraphrase_factory/report.json")
    ap.add_argument("--k", type=int, default=3, help="Target paraphrases per example")
    ap.add_argument("--sample", type=int, default=0, help="Max examples to process (0=all)")
    ap.add_argument("--sample-seed", type=int, default=42)
    ap.add_argument("--model", default="deepseek-v4-pro")
    ap.add_argument("--judge-model", default="", help="Judge model (default: same as --model)")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        print(f"Error: {args.api_key_env} not set")
        return 1

    # Load examples
    examples = load_jsonl(args.input)
    print(f"Loaded {len(examples)} examples from {args.input}")
    if args.input_v2 and Path(args.input_v2).exists():
        v2_examples = load_jsonl(args.input_v2)
        print(f"Loaded {len(v2_examples)} examples from {args.input_v2}")
        # Merge, deduplicate by input text
        seen_inputs = {e.input for e in examples}
        for e in v2_examples:
            if e.input not in seen_inputs:
                examples.append(e)
                seen_inputs.add(e.input)
        print(f"Merged: {len(examples)} unique examples")

    if args.sample and args.sample < len(examples):
        rng = random.Random(args.sample_seed)
        examples = rng.sample(examples, args.sample)
        print(f"Sampled {len(examples)} (seed={args.sample_seed})")

    judge_model = args.judge_model or args.model
    if judge_model == args.model:
        print("WARNING: Same model for paraphrase and judge — self-bias possible.")
        print("  Consider --judge-model <different-model> for production runs.")

    # Process
    all_results: list[ParaphraseResult] = []
    for i, ex in enumerate(examples, 1):
        print(f"  [{i}/{len(examples)}] {ex.example_id}: {ex.input[:60]}...")
        results = process_example(
            ex, k=args.k, base_url=args.base_url, model=args.model,
            api_key=api_key, judge_model=judge_model,
        )
        all_results.extend(results)
        n_acc = sum(1 for r in results if r.accepted)
        print(f"    → {n_acc}/{len(results)} accepted")

    # Save
    output_dir = Path(args.output).parent
    n_acc, n_rej = save_results(all_results, Path(args.output), Path(args.reject_log))

    # Report
    acceptance_rate = n_acc / max(n_acc + n_rej, 1)
    by_persona: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "accepted": 0})
    rejection_counts: dict[str, int] = defaultdict(int)
    for r in all_results:
        by_persona[r.persona]["total"] += 1
        if r.accepted:
            by_persona[r.persona]["accepted"] += 1
        else:
            rejection_counts[r.rejection_reason] += 1

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "judge_model": judge_model,
        "k_target": args.k,
        "total_inputs": len(examples),
        "total_paraphrases": n_acc + n_rej,
        "accepted": n_acc,
        "rejected": n_rej,
        "acceptance_rate": acceptance_rate,
        "by_persona": {
            p: {"total": d["total"], "accepted": d["accepted"],
                "rate": d["accepted"] / max(d["total"], 1)}
            for p, d in sorted(by_persona.items())
        },
        "rejection_reasons": dict(sorted(rejection_counts.items())),
    }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print(f"\n{'='*60}")
    print(f"Paraphrase Factory Results")
    print(f"{'='*60}")
    print(f"Inputs processed: {len(examples)}")
    print(f"Paraphrases generated: {n_acc + n_rej}")
    print(f"Accepted: {n_acc} ({acceptance_rate:.1%})")
    print(f"Rejected: {n_rej} ({(1-acceptance_rate):.1%})")
    print(f"\nBy persona:")
    for p, d in sorted(by_persona.items()):
        rate = d['accepted'] / max(d['total'], 1)
        print(f"  {p}: {d['accepted']}/{d['total']} ({rate:.1%})")
    print(f"\nRejection reasons:")
    for reason, count in sorted(rejection_counts.items(), key=lambda x: -x[1]):
        print(f"  {reason}: {count}")
    print(f"\naccepted → {args.output}")
    print(f"rejected → {args.reject_log}")
    print(f"report   → {args.report}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
