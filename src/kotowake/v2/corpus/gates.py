"""Conservative acceptance gate and tier promotion rules (P4-090D).

LLM judge は残すが、その答えを証明として扱わない。採用経路は独立に検査可能な
検査の組み合わせでなければならない（AGENTS.md §19.4D）。

```text
- 構造化出力の検証
- 必須由来フィールドの検証
- 数値・日付・実体の保存検査
- 決定的に検出できる範囲での否定・様相・演算子の変化検査
- 候補ごとの独立 judge、または記録された人手レビュー
- 重複・分割リークの検査
```

gold JIR の parse + validate + logic は、継承した目標が well-formed である
ことしか示さない。**新しい自然文がその目標を保存している証拠にはならない。**
したがってここでは意味保存の根拠として使わない。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .provenance import (
    CandidateRecord,
    CorpusTier,
    MechanicalChecks,
    ReviewStatus,
    normalize_text,
)

VERDICT_ACCEPT = "ACCEPT"

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ASCII_TOKEN = re.compile(r"[A-Za-z]{2,}")
_ARABIC_NUMBER = re.compile(r"\d+")
_KANJI_NUMBER = re.compile(r"[〇一二三四五六七八九十百千万億]+")

# 否定の標識。表層で決定的に見える形だけを対象にする。
_NEGATION_MARKERS = ("ない", "ません", "なかった", "ず に", "ずに")

# 論理的に効く様相標識（CLAUDE.md §4）。真理値・様相を変える語だけを載せる。
# 「だろうか」「でしょうか」は疑問形であって推定ではないため別途除外する。
_MODALITY_MARKERS = (
    "とは限らない",
    "かもしれない",
    "に違いない",
    "はずだ",
    "はずが",
    "べき",
    "てはいけない",
    "なければならない",
    "ねばならない",
    "のではないか",
    "と思われる",
    "だろう",
)

_QUESTION_DAROU = re.compile(r"だろうか|でしょうか")


def _has_negation(text: str) -> bool:
    return any(marker in text for marker in _NEGATION_MARKERS)


def _modality_markers(text: str) -> frozenset[str]:
    """テキストに現れる論理的様相標識の集合。"""
    # 「だろうか」は疑問形。推定の「だろう」と数えない。
    scrubbed = _QUESTION_DAROU.sub("", text)
    return frozenset(m for m in _MODALITY_MARKERS if m in scrubbed)


_KANJI_DIGITS = {
    "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_KANJI_UNITS = {"十": 10, "百": 100, "千": 1000}
_KANJI_BIG_UNITS = {"万": 10**4, "億": 10**8}


def _kanji_to_int(text: str) -> int | None:
    """漢数字を整数へ。「三」「十五」「二百三十」「一万二千」を扱う。

    数値の保存検査で「3件」↔「三件」を同一と見なすために使う。
    解釈できない並びは None を返し、呼び出し側は表層一致に退避する。
    """
    total = 0
    section = 0
    current = 0
    seen = False
    for char in text:
        if char in _KANJI_DIGITS:
            current = _KANJI_DIGITS[char]
            seen = True
        elif char in _KANJI_UNITS:
            section += (current or 1) * _KANJI_UNITS[char]
            current = 0
            seen = True
        elif char in _KANJI_BIG_UNITS:
            total += (section + current or 1) * _KANJI_BIG_UNITS[char]
            section = 0
            current = 0
            seen = True
        else:
            return None
    return total + section + current if seen else None


def _numeric_values(text: str) -> set[int]:
    """テキストに現れる数値を、表記に依らない整数集合として返す。"""
    without_dates = _ISO_DATE.sub(" ", text)
    values = {int(token) for token in _ARABIC_NUMBER.findall(without_dates)}
    for token in _KANJI_NUMBER.findall(without_dates):
        value = _kanji_to_int(token)
        if value is not None:
            values.add(value)
    return values


def _tokens(text: str) -> dict[str, set[str]]:
    return {
        "dates": set(_ISO_DATE.findall(text)),
        "ascii": {t.lower() for t in _ASCII_TOKEN.findall(text)},
    }


_GOLD_ROLE_VALUE = re.compile(r"[^\s(,]+=([^,)\s]+)")


def _traceable(value: str, text: str) -> bool:
    """役割値が、略記を許して本文に辿れるか。

    「VPNサービス」→「VPN契約」、「品質記録」→「記録」のような短縮は
    正当な言い換えなので、連続部分文字列（長さ2以上）が現れれば保存とみなす。
    どの部分も現れないなら、その値は本文から復元できない。
    """
    if value in text:
        return True
    for size in range(len(value) - 1, 1, -1):
        for start in range(len(value) - size + 1):
            if value[start : start + size] in text:
                return True
    return False


def _gold_argument_values(gold_jir: str) -> set[str]:
    """gold の役割値のうち、本文に現れるべきものを集める。

    変数（?X）・数値・集合の区切りは対象外。1 文字の値も、偶然の一致が
    多すぎるので見ない。
    """
    values: set[str] = set()
    for raw in _GOLD_ROLE_VALUE.findall(gold_jir):
        for part in raw.strip().split("|"):
            part = part.strip()
            if len(part) >= 2 and not part.startswith("?") and not part.isdigit():
                values.add(part)
    return values


_QUESTION_END = re.compile(r"(か|かな|かい|の|でしょうか|ますか|ですか)\s*[?？]?\s*$")
# 逆接・並列で節を繋ぐ語。ここで切らないと、主張と問いが一文に同居した
# 「〜取れたけど、〜確認したの？」を「問いだけ」と誤読する。
_CLAUSE_JOIN = re.compile(
    r"(?:けれども|けれど|けど|ものの|のに|ですが|が、|は、|て、|で、)"
)


def _asks(text: str) -> bool:
    """本文が問うているか。"""
    if "?" in text or "？" in text:
        return True
    for sentence in re.split(r"[。！!]", text):
        if sentence.strip() and _QUESTION_END.search(sentence.strip()):
            return True
    return False


def _asserts(text: str) -> bool:
    """本文が何かを述べているか（問い以外の節があるか）。"""
    for sentence in re.split(r"[。！!？?]", text):
        for clause in _CLAUSE_JOIN.split(sentence):
            stripped = clause.strip()
            if len(stripped) >= 4 and not _QUESTION_END.search(stripped):
                return True
    return False


def run_mechanical_checks(
    original: str, paraphrase: str, gold_jir: str = ""
) -> MechanicalChecks:
    """LLM を使わない決定的な検査。judge とは独立の証拠になる。

    保存を要求するのは「原文にあったもの」だけである。パラフレーズ側の
    追加は、意味を変えない言い換え（「2件」→「二件」等）を潰さないために
    ここでは咎めない。

    `gold_jir` を渡すと、gold の役割値が本文から辿れるかも検査する。
    gold が 対象=稟議書 と言うのに本文のどこにも稟議書が無ければ、
    その gold はその文の gold ではない。渡さなければこの検査は行わない。
    """
    failures: list[str] = []

    single_line = "\n" not in paraphrase and "\r" not in paraphrase
    if not single_line:
        failures.append("contains_newline")

    non_empty = bool(paraphrase.strip())
    if not non_empty:
        failures.append("empty")

    differs = normalize_text(paraphrase) != normalize_text(original)
    if not differs:
        failures.append("equals_original")

    original_tokens = _tokens(original)
    paraphrase_tokens = _tokens(paraphrase)

    missing_dates = original_tokens["dates"] - paraphrase_tokens["dates"]
    dates_ok = not missing_dates
    if not dates_ok:
        failures.append(f"dates_lost:{sorted(missing_dates)}")

    # 数値は表記に依らず値で比較する（「3件」↔「三件」は言い換えであって欠落ではない）。
    missing_numbers = _numeric_values(original) - _numeric_values(paraphrase)
    numbers_ok = not missing_numbers
    if not numbers_ok:
        failures.append(f"numbers_lost:{sorted(missing_numbers)}")

    missing_ascii = original_tokens["ascii"] - paraphrase_tokens["ascii"]
    entities_ok = not missing_ascii
    if not entities_ok:
        failures.append(f"entities_lost:{sorted(missing_ascii)}")

    negation_ok = _has_negation(original) == _has_negation(paraphrase)
    if not negation_ok:
        direction = "introduced" if _has_negation(paraphrase) else "removed"
        failures.append(f"negation_{direction}")

    original_modality = _modality_markers(original)
    paraphrase_modality = _modality_markers(paraphrase)
    modality_ok = original_modality == paraphrase_modality
    if not modality_ok:
        added = sorted(paraphrase_modality - original_modality)
        removed = sorted(original_modality - paraphrase_modality)
        failures.append(f"modality_changed:added={added},removed={removed}")

    gold_traceable = True
    speech_acts = True
    if gold_jir.strip():
        lost = sorted(
            v for v in _gold_argument_values(gold_jir) if not _traceable(v, paraphrase)
        )
        if lost:
            gold_traceable = False
            failures.append(f"gold_arguments_lost:{','.join(lost)}")

        # gold が問いを含むなら本文も問うていなければならず、
        # 主張を含むなら本文も述べていなければならない。
        # 「〜かと問う」のような間接話法は問いではない。
        lines = [x.strip() for x in gold_jir.splitlines() if x.strip()]
        wants_question = any(x.startswith(("質問", "量化")) for x in lines)
        wants_assertion = any(
            x.startswith(("事実", "規則", "例外", "限定", "閉世界")) for x in lines
        )
        if wants_question and not _asks(paraphrase):
            speech_acts = False
            failures.append("question_lost")
        if wants_assertion and not _asserts(paraphrase):
            speech_acts = False
            failures.append("assertion_lost")

    return MechanicalChecks(
        single_line=single_line,
        non_empty=non_empty,
        differs_from_original=differs,
        gold_arguments_traceable=gold_traceable,
        speech_acts_preserved=speech_acts,
        numbers_preserved=numbers_ok,
        dates_preserved=dates_ok,
        entities_preserved=entities_ok,
        negation_preserved=negation_ok,
        modality_preserved=modality_ok,
        failures=tuple(failures),
    )


@dataclass(frozen=True)
class PromotionDecision:
    tier: CorpusTier
    reasons: tuple[str, ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        return {"tier": str(self.tier), "reasons": list(self.reasons)}


@dataclass(frozen=True)
class GateResult:
    record: CandidateRecord
    decision: PromotionDecision

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "record": self.record.to_jsonable(),
            "decision": self.decision.to_jsonable(),
        }


# 学習に使ってはならない split。ここに属するものは train へ上がらない。
_HELD_OUT_SPLITS = {
    "dev_eval": CorpusTier.DEV_EVAL,
    "eval_frozen": CorpusTier.FROZEN_EVAL,
    "frozen_eval": CorpusTier.FROZEN_EVAL,
}


def decide_tier(
    record: CandidateRecord,
    *,
    duplicate: bool = False,
    leaked: bool = False,
) -> PromotionDecision:
    """候補を corpus tier に割り当てる。

    fail closed: 判定できない・証拠が足りないものは train へ上げない。
    順序は「学習に使えない理由」から先に見る。
    """
    reasons: list[str] = []

    # gold JIR はあるのに族が定まらない = JIR がパースできない。
    # 「フィールドを書き忘れた」とは別の失敗なので、先に固有の理由で落とす。
    if record.gold_jir.strip() and not record.ast_family_id:
        return PromotionDecision(CorpusTier.QUARANTINE, ("ast_family_unresolved",))

    schema_problems = record.validate()
    if schema_problems:
        return PromotionDecision(CorpusTier.QUARANTINE, tuple(schema_problems))

    if duplicate:
        reasons.append("duplicate")
    if leaked:
        reasons.append("split_leak")
    if record.review_status is ReviewStatus.REJECTED:
        reasons.append("human_review_rejected")
    if record.review_status is ReviewStatus.PENDING:
        reasons.append("human_review_pending")
    if reasons:
        return PromotionDecision(CorpusTier.QUARANTINE, tuple(reasons))

    checks = record.mechanical_checks
    if not checks.ok:
        return PromotionDecision(
            CorpusTier.QUARANTINE, ("mechanical_checks_failed",) + checks.failures
        )
    # 既定値の MechanicalChecks（未実施）を「合格」と誤読しないための防壁。
    if not (checks.single_line and checks.non_empty and checks.differs_from_original):
        return PromotionDecision(
            CorpusTier.QUARANTINE, ("mechanical_checks_not_run",)
        )

    # held-out は「ゲートを免除する指定」ではない。schema / review / duplicate /
    # leak / mechanical checks をすべて通った候補だけを評価 tier に置く。
    # この順序を逆にすると、意味が壊れた候補が dev_eval に混入してしまう。
    held_out = _HELD_OUT_SPLITS.get(record.source_split)
    if held_out is not None:
        if record.judge_verdict != VERDICT_ACCEPT:
            return PromotionDecision(
                CorpusTier.QUARANTINE,
                (f"held_out_judge_verdict:{record.judge_verdict or 'missing'}",),
            )
        if record.review_status is not ReviewStatus.APPROVED:
            return PromotionDecision(
                CorpusTier.QUARANTINE,
                (f"held_out_review_status:{record.review_status}",),
            )
        if not record.review_method.strip():
            return PromotionDecision(
                CorpusTier.QUARANTINE,
                ("held_out_review_method_not_recorded",),
            )
        return PromotionDecision(held_out, (f"held_out_split:{record.source_split}",))

    # ここから先は構造的に妥当な非 held-out 候補。学習に使えるかだけが残る。
    if record.judge_verdict != VERDICT_ACCEPT:
        return PromotionDecision(
            CorpusTier.PROBE, (f"judge_verdict:{record.judge_verdict or 'missing'}",)
        )

    if record.same_model_generator_and_judge:
        if record.review_status is not ReviewStatus.APPROVED:
            return PromotionDecision(
                CorpusTier.PROBE,
                ("generator_equals_judge_without_human_review",),
            )
        if not record.review_method.strip():
            return PromotionDecision(
                CorpusTier.PROBE, ("human_review_method_not_recorded",)
            )
        return PromotionDecision(
            CorpusTier.TRAIN, ("independent_human_review_recorded",)
        )

    return PromotionDecision(CorpusTier.TRAIN, ("all_gates_passed",))
