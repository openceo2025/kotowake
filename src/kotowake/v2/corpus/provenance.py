"""Versioned provenance contract for paraphrase candidates (P4-090B).

1行 = 1候補。すべての候補は、その status を再現できるだけの由来情報を持つ。

決定的IDの要件（AGENTS.md §19.4B）:

```text
candidate_id  : 安定で非秘匿な内容から決定的に定まる
ast_family_id : 正準 AST の内容から、文ID・原文スパン・付随メタデータを
                取り除いた上での決定的ハッシュ。プロセス再実行と
                JSON キー順序に対して安定であること。
```

Python の組込み `hash()` は文字列に対してプロセスごとにランダム化されるため
**使ってはならない**。ここでは sha256 と sort_keys=True の正準 JSON を使う。
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ...jir.ast import AstDocument

SCHEMA_VERSION = "p4-090.v1"

# ハッシュから取る先頭桁数。衝突確率は 16^16 分の1 で十分に小さく、
# 目視できる長さに収める。
_ID_DIGITS = 16

# ast_family_id を計算する際に取り除くキー。
# 文ID・原文スパン・付随メタデータは「同じ意味かどうか」に関与しない。
_VOLATILE_AST_KEYS = frozenset({"stmt_id", "source_text", "metadata", "confidence"})


class CorpusTier(str, Enum):
    """AGENTS.md §19.4B の corpus tier。"""

    QUARANTINE = "quarantine"  # legacy バンドル / 由来不備 / リーク / ゲート不通過
    PROBE = "probe"  # 構造的には妥当。診断用。学習には使わない
    TRAIN = "train"  # 個別に judge され、由来が揃い、全ゲートを通過
    DEV_EVAL = "dev_eval"  # held-out 意味族。生成・プロンプト調整・学習に使わない
    FROZEN_EVAL = "frozen_eval"  # examples/v2_eval_phaseA.jsonl のみ。最終測定専用

    def __str__(self) -> str:
        return self.value


class ReviewStatus(str, Enum):
    """人手レビューの状態。train 昇格の可否に直接効く。"""

    NONE = "none"  # 未レビュー
    PENDING = "pending"  # レビュー待ち（quarantine に留まる）
    APPROVED = "approved"  # 人手で承認済み
    REJECTED = "rejected"  # 人手で却下

    def __str__(self) -> str:
        return self.value


def normalize_text(text: str) -> str:
    """重複判定・リーク判定に使う正規化。

    Unicode NFKC + 空白の畳み込み。全角/半角や余分な空白の差だけで
    「別の候補」と数えられることを防ぐ。
    """
    normalized = unicodedata.normalize("NFKC", text)
    return " ".join(normalized.split())


def _canonical_json(obj: Any) -> str:
    """キー順序に依存しない正準 JSON。ID計算の入力に使う。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(payload: str, prefix: str) -> str:
    h = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{prefix}-{h[:_ID_DIGITS]}"


def _strip_volatile(node: Any) -> Any:
    """AST の JSON から、意味に関与しないキーを再帰的に除く。"""
    if isinstance(node, dict):
        return {
            key: _strip_volatile(value)
            for key, value in node.items()
            if key not in _VOLATILE_AST_KEYS
        }
    if isinstance(node, list):
        return [_strip_volatile(item) for item in node]
    return node


def _normalize_priority_references(ast_obj: dict[str, Any]) -> dict[str, Any]:
    """優先宣言が参照する規則IDを、規則リスト上の位置へ置き換える。

    `優先: R2 > R1` の R1/R2 は文IDであり、文IDを落とすなら参照側も
    落とさなければ「同じ構造だが規則名が違う」文書が別族になってしまう。
    位置に置き換えることで命名に依存しなくなる。
    """
    rules = ast_obj.get("rules", [])
    index_by_id = {
        str(rule.get("stmt_id", "")): position for position, rule in enumerate(rules)
    }
    priorities = []
    for priority in ast_obj.get("priorities", []):
        higher = str(priority.get("higher", ""))
        lower = str(priority.get("lower", ""))
        priorities.append(
            {
                "higher": index_by_id.get(higher, f"?{higher}"),
                "lower": index_by_id.get(lower, f"?{lower}"),
            }
        )
    result = dict(ast_obj)
    result["priorities"] = priorities
    return result


def ast_family_id(gold_jir: str) -> str:
    """正準 AST の内容から決定的な意味族IDを作る。

    JIR がパースできない場合は空文字を返す。呼び出し側は空を
    「族不明」として quarantine に落とすこと（fail closed）。
    """
    try:
        document = AstDocument.from_jir_text(gold_jir)
    except Exception:
        return ""
    if not any(
        (
            document.facts,
            document.rules,
            document.priorities,
            document.queries,
            document.quantified_queries,
            document.focuses,
            document.closed_worlds,
        )
    ):
        # 文が1つも無い文書は「族なし」。空文字列が族IDを持つと、
        # gold を書き忘れたレコードが同一族に集まってしまう。
        return ""
    ast_obj = document.to_jsonable()
    # 参照の正規化は stmt_id を落とす前に行う必要がある。
    ast_obj = _normalize_priority_references(ast_obj)
    content = _strip_volatile(ast_obj)
    return _digest(_canonical_json(content), "fam")


def candidate_id(
    *,
    source_example_id: str,
    original: str,
    paraphrase: str,
    persona: str,
    generator_model: str,
    generator_prompt_version: str,
    candidate_index: int,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    """安定・非秘匿な内容から候補IDを決定的に作る。

    API キーやプロンプト全文などの秘匿情報は入力にしない（AGENTS.md §19.1）。
    """
    payload = _canonical_json(
        {
            "schema_version": schema_version,
            "source_example_id": source_example_id,
            "original": normalize_text(original),
            "paraphrase": normalize_text(paraphrase),
            "persona": persona,
            "generator_model": generator_model,
            "generator_prompt_version": generator_prompt_version,
            "candidate_index": candidate_index,
        }
    )
    return _digest(payload, "cand")


@dataclass(frozen=True)
class MechanicalChecks:
    """LLM を使わない決定的な検査の結果。judge とは独立の証拠。"""

    single_line: bool = False
    non_empty: bool = False
    differs_from_original: bool = False
    numbers_preserved: bool = True
    dates_preserved: bool = True
    entities_preserved: bool = True
    negation_preserved: bool = True
    modality_preserved: bool = True
    # gold の役割値が本文から辿れるか。gold が 対象=稟議書 と言うのに
    # 本文のどこにも稟議書が無ければ、その gold はその文の gold ではない。
    # gold_jir を渡さずに検査したときは判定不能なので既定は True。
    gold_arguments_traceable: bool = True
    # gold が要求する発話行為（問い／主張）が本文に残っているか。
    # gold に 質問 行があるのに本文が何も問うていなければ、その gold は
    # その文の gold ではない。gold_jir 無しでは判定しないので既定は True。
    speech_acts_preserved: bool = True
    failures: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.failures

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "single_line": self.single_line,
            "non_empty": self.non_empty,
            "differs_from_original": self.differs_from_original,
            "numbers_preserved": self.numbers_preserved,
            "dates_preserved": self.dates_preserved,
            "entities_preserved": self.entities_preserved,
            "negation_preserved": self.negation_preserved,
            "modality_preserved": self.modality_preserved,
            "gold_arguments_traceable": self.gold_arguments_traceable,
            "speech_acts_preserved": self.speech_acts_preserved,
            "failures": list(self.failures),
            "ok": self.ok,
        }

    @classmethod
    def from_jsonable(cls, obj: dict[str, Any]) -> "MechanicalChecks":
        return cls(
            single_line=bool(obj.get("single_line", False)),
            non_empty=bool(obj.get("non_empty", False)),
            differs_from_original=bool(obj.get("differs_from_original", False)),
            numbers_preserved=bool(obj.get("numbers_preserved", True)),
            dates_preserved=bool(obj.get("dates_preserved", True)),
            entities_preserved=bool(obj.get("entities_preserved", True)),
            negation_preserved=bool(obj.get("negation_preserved", True)),
            modality_preserved=bool(obj.get("modality_preserved", True)),
            gold_arguments_traceable=bool(obj.get("gold_arguments_traceable", True)),
            speech_acts_preserved=bool(obj.get("speech_acts_preserved", True)),
            failures=tuple(str(x) for x in obj.get("failures", [])),
        )


@dataclass(frozen=True)
class CandidateRecord:
    """1行 = 1候補。P4-090B の由来契約。

    `paraphrase` に CR / LF を含むレコードは、このスキーマでは不正である
    （AGENTS.md §19.4A）。`validate()` がこれを検出する。
    """

    source_example_id: str
    original: str
    paraphrase: str
    gold_jir: str

    schema_version: str = SCHEMA_VERSION
    candidate_id: str = ""
    root_example_id: str = ""
    ast_family_id: str = ""
    source_dataset: str = ""
    source_split: str = ""
    persona: str = ""
    generator_model: str = ""
    judge_model: str = ""
    generator_prompt_version: str = ""
    judge_prompt_version: str = ""
    candidate_index: int = 0
    judge_verdict: str = ""
    judge_confidence: float = 0.0
    judge_reason: str = ""
    mechanical_checks: MechanicalChecks = field(default_factory=MechanicalChecks)
    review_status: ReviewStatus = ReviewStatus.NONE
    review_method: str = ""
    review_notes: str = ""
    corpus_tier: CorpusTier = CorpusTier.QUARANTINE
    generated_at: str = ""

    # 由来として必須のフィールド。欠けていれば train へ昇格できない。
    REQUIRED_FIELDS = (
        "schema_version",
        "candidate_id",
        "source_example_id",
        "root_example_id",
        "ast_family_id",
        "source_dataset",
        "source_split",
        "original",
        "paraphrase",
        "gold_jir",
        "generator_model",
        "judge_model",
        "generator_prompt_version",
        "judge_prompt_version",
        "generated_at",
    )

    @property
    def normalized_paraphrase(self) -> str:
        return normalize_text(self.paraphrase)

    @property
    def same_model_generator_and_judge(self) -> bool:
        """生成器と判定器が同一モデルか。自己判定はそれ単体では証拠にならない。"""
        return bool(self.generator_model) and self.generator_model == self.judge_model

    def with_computed_ids(self) -> "CandidateRecord":
        """candidate_id / ast_family_id / root_example_id を決定的に埋める。

        既に値があるものは尊重する（外部で確定した由来を上書きしない）。
        """
        from dataclasses import replace

        updates: dict[str, Any] = {}
        if not self.candidate_id:
            updates["candidate_id"] = candidate_id(
                source_example_id=self.source_example_id,
                original=self.original,
                paraphrase=self.paraphrase,
                persona=self.persona,
                generator_model=self.generator_model,
                generator_prompt_version=self.generator_prompt_version,
                candidate_index=self.candidate_index,
                schema_version=self.schema_version,
            )
        if not self.ast_family_id:
            updates["ast_family_id"] = ast_family_id(self.gold_jir)
        if not self.root_example_id:
            updates["root_example_id"] = self.source_example_id
        return replace(self, **updates) if updates else self

    def missing_provenance(self) -> tuple[str, ...]:
        """必須由来フィールドのうち空のものを返す。"""
        missing = []
        for name in self.REQUIRED_FIELDS:
            value = getattr(self, name)
            if isinstance(value, str) and not value.strip():
                missing.append(name)
        return tuple(missing)

    def validate(self) -> tuple[str, ...]:
        """スキーマ違反を返す。空なら構造的に妥当。"""
        problems: list[str] = []
        if "\n" in self.paraphrase or "\r" in self.paraphrase:
            problems.append("paraphrase_contains_newline")
        if not self.paraphrase.strip():
            problems.append("paraphrase_empty")
        if normalize_text(self.paraphrase) == normalize_text(self.original):
            problems.append("paraphrase_equals_original")
        if self.schema_version != SCHEMA_VERSION:
            problems.append(f"schema_version_mismatch:{self.schema_version}")
        for name in self.missing_provenance():
            problems.append(f"missing_provenance:{name}")
        return tuple(problems)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "source_example_id": self.source_example_id,
            "root_example_id": self.root_example_id,
            "ast_family_id": self.ast_family_id,
            "source_dataset": self.source_dataset,
            "source_split": self.source_split,
            "original": self.original,
            "paraphrase": self.paraphrase,
            "gold_jir": self.gold_jir,
            "persona": self.persona,
            "generator_model": self.generator_model,
            "judge_model": self.judge_model,
            "generator_prompt_version": self.generator_prompt_version,
            "judge_prompt_version": self.judge_prompt_version,
            "candidate_index": self.candidate_index,
            "judge_verdict": self.judge_verdict,
            "judge_confidence": self.judge_confidence,
            "judge_reason": self.judge_reason,
            "mechanical_checks": self.mechanical_checks.to_jsonable(),
            "review_status": str(self.review_status),
            "review_method": self.review_method,
            "review_notes": self.review_notes,
            "corpus_tier": str(self.corpus_tier),
            "generated_at": self.generated_at,
        }

    @classmethod
    def from_jsonable(cls, obj: dict[str, Any]) -> "CandidateRecord":
        return cls(
            schema_version=str(obj.get("schema_version", "")),
            candidate_id=str(obj.get("candidate_id", "")),
            source_example_id=str(obj.get("source_example_id", "")),
            root_example_id=str(obj.get("root_example_id", "")),
            ast_family_id=str(obj.get("ast_family_id", "")),
            source_dataset=str(obj.get("source_dataset", "")),
            source_split=str(obj.get("source_split", "")),
            original=str(obj.get("original", "")),
            paraphrase=str(obj.get("paraphrase", "")),
            gold_jir=str(obj.get("gold_jir", "")),
            persona=str(obj.get("persona", "")),
            generator_model=str(obj.get("generator_model", "")),
            judge_model=str(obj.get("judge_model", "")),
            generator_prompt_version=str(obj.get("generator_prompt_version", "")),
            judge_prompt_version=str(obj.get("judge_prompt_version", "")),
            candidate_index=int(obj.get("candidate_index", 0)),
            judge_verdict=str(obj.get("judge_verdict", "")),
            judge_confidence=float(obj.get("judge_confidence", 0.0)),
            judge_reason=str(obj.get("judge_reason", "")),
            mechanical_checks=MechanicalChecks.from_jsonable(
                dict(obj.get("mechanical_checks", {}))
            ),
            review_status=ReviewStatus(str(obj.get("review_status", "none"))),
            review_method=str(obj.get("review_method", "")),
            review_notes=str(obj.get("review_notes", "")),
            corpus_tier=CorpusTier(str(obj.get("corpus_tier", "quarantine"))),
            generated_at=str(obj.get("generated_at", "")),
        )
