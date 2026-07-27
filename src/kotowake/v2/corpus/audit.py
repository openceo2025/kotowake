"""Corpus audit report (P4-090D).

「何が quarantine に残っていて、なぜか」を説明できることが P4-090 の完了条件10。
受理率は意味的正しさの指標ではない。だからこの報告は受理率を主役にしない。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .gates import decide_tier
from .provenance import CandidateRecord, CorpusTier, ReviewStatus, normalize_text
from .splits import OVERLAP_KEYS

# 監査で手動レビュー候補として提示する件数
_REVIEW_SAMPLE_SIZE = 10


@dataclass(frozen=True)
class AuditReport:
    total: int = 0
    by_tier: dict[str, int] = field(default_factory=dict)
    by_tier_and_split: dict[str, dict[str, int]] = field(default_factory=dict)
    multiline_violations: int = 0
    missing_provenance: dict[str, int] = field(default_factory=dict)
    same_model_generator_judge: int = 0
    duplicates: int = 0
    family_overlap: dict[str, dict[str, int]] = field(default_factory=dict)
    quarantine_reasons: dict[str, int] = field(default_factory=dict)
    review_sample_ids: tuple[str, ...] = ()
    unresolved_ast_family: int = 0

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "by_tier": dict(sorted(self.by_tier.items())),
            "by_tier_and_split": {
                k: dict(sorted(v.items())) for k, v in sorted(self.by_tier_and_split.items())
            },
            "multiline_violations": self.multiline_violations,
            "missing_provenance": dict(sorted(self.missing_provenance.items())),
            "same_model_generator_judge": self.same_model_generator_judge,
            "duplicates": self.duplicates,
            "family_overlap": {
                k: dict(sorted(v.items())) for k, v in sorted(self.family_overlap.items())
            },
            "quarantine_reasons": dict(sorted(self.quarantine_reasons.items())),
            "review_sample_ids": list(self.review_sample_ids),
            "unresolved_ast_family": self.unresolved_ast_family,
        }

    def render(self) -> str:
        """人が読む Markdown。数字だけでなく「なぜ残っているか」を出す。"""
        lines: list[str] = []
        lines.append("# Corpus Audit (P4-090)")
        lines.append("")
        lines.append(f"- total records: **{self.total}**")
        lines.append("")
        lines.append("## Records by corpus tier")
        lines.append("")
        lines.append("| tier | count |")
        lines.append("|---|---|")
        for tier, count in sorted(self.by_tier.items()):
            lines.append(f"| {tier} | {count} |")
        lines.append("")

        if self.by_tier_and_split:
            lines.append("## Records by tier and source split")
            lines.append("")
            lines.append("| tier | split | count |")
            lines.append("|---|---|---|")
            for tier, splits in sorted(self.by_tier_and_split.items()):
                for split, count in sorted(splits.items()):
                    lines.append(f"| {tier} | {split or '(none)'} | {count} |")
            lines.append("")

        lines.append("## Integrity violations")
        lines.append("")
        lines.append("| check | count |")
        lines.append("|---|---|")
        lines.append(f"| multiline / bundle violations | {self.multiline_violations} |")
        lines.append(f"| duplicates (normalized) | {self.duplicates} |")
        lines.append(f"| generator == judge model | {self.same_model_generator_judge} |")
        lines.append(f"| unresolved ast_family_id | {self.unresolved_ast_family} |")
        lines.append("")

        if self.missing_provenance:
            lines.append("## Missing provenance fields")
            lines.append("")
            lines.append("| field | missing count |")
            lines.append("|---|---|")
            for name, count in sorted(self.missing_provenance.items(), key=lambda x: -x[1]):
                lines.append(f"| {name} | {count} |")
            lines.append("")

        lines.append("## Why records remain quarantined")
        lines.append("")
        if self.quarantine_reasons:
            lines.append("| reason | count |")
            lines.append("|---|---|")
            for reason, count in sorted(self.quarantine_reasons.items(), key=lambda x: -x[1]):
                lines.append(f"| `{reason}` | {count} |")
        else:
            lines.append("なし。")
        lines.append("")

        lines.append("## Split family overlap")
        lines.append("")
        if any(self.family_overlap.values()):
            lines.append("| split pair | key | shared |")
            lines.append("|---|---|---|")
            for pair, keys in sorted(self.family_overlap.items()):
                for key, count in sorted(keys.items()):
                    lines.append(f"| {pair} | {key} | {count} |")
        else:
            lines.append("train / dev_eval / frozen_eval の重なりは検出されなかった。")
        lines.append("")

        if self.review_sample_ids:
            lines.append("## Manual review sample")
            lines.append("")
            lines.append("以下は人手レビューの対象候補（quarantine から決定的に抽出）。")
            lines.append("")
            for candidate_id in self.review_sample_ids:
                lines.append(f"- `{candidate_id}`")
            lines.append("")

        lines.append("---")
        lines.append("")
        lines.append(
            "受理率は意味的正しさを測らない。この報告は tier とその理由を示すものであり、"
        )
        lines.append("`train` に上がった件数を成果として読んではならない。")
        return "\n".join(lines)


def build_audit_report(
    records: Sequence[CandidateRecord],
    *,
    family_overlap: dict[str, dict[str, list[str]]] | None = None,
) -> AuditReport:
    """候補集合から監査レポートを組み立てる。

    tier は記録済みの `corpus_tier` をそのまま信じるのではなく、
    `decide_tier` で再計算して突き合わせる。保存済みの tier が改竄・
    劣化していても監査で見えるようにするため。
    """
    by_tier: Counter[str] = Counter()
    by_tier_split: dict[str, Counter[str]] = defaultdict(Counter)
    missing_fields: Counter[str] = Counter()
    quarantine_reasons: Counter[str] = Counter()
    multiline = 0
    same_model = 0
    unresolved_family = 0

    seen_normalized: set[tuple[str, str]] = set()
    duplicates = 0
    review_candidates: list[str] = []

    for record in records:
        if "\n" in record.paraphrase or "\r" in record.paraphrase:
            multiline += 1
        if record.same_model_generator_and_judge:
            same_model += 1
        if not record.ast_family_id:
            unresolved_family += 1
        for name in record.missing_provenance():
            missing_fields[name] += 1

        dedup_key = (record.source_example_id, normalize_text(record.paraphrase))
        is_duplicate = dedup_key in seen_normalized
        if is_duplicate:
            duplicates += 1
        else:
            seen_normalized.add(dedup_key)

        decision = decide_tier(record, duplicate=is_duplicate)
        tier = str(decision.tier)
        by_tier[tier] += 1
        by_tier_split[tier][record.source_split] += 1

        if decision.tier is CorpusTier.QUARANTINE:
            for reason in decision.reasons:
                # 具体値を含む理由は先頭ラベルだけで集計する
                quarantine_reasons[reason.split(":", 1)[0]] += 1
            if record.review_status in (ReviewStatus.NONE, ReviewStatus.PENDING):
                review_candidates.append(record.candidate_id)

    overlap_counts: dict[str, dict[str, int]] = {}
    for pair, keys in (family_overlap or {}).items():
        overlap_counts[pair] = {name: len(keys.get(name, [])) for name in OVERLAP_KEYS if keys.get(name)}

    return AuditReport(
        total=len(records),
        by_tier=dict(by_tier),
        by_tier_and_split={k: dict(v) for k, v in by_tier_split.items()},
        multiline_violations=multiline,
        missing_provenance=dict(missing_fields),
        same_model_generator_judge=same_model,
        duplicates=duplicates,
        family_overlap=overlap_counts,
        quarantine_reasons=dict(quarantine_reasons),
        # 決定的に選ぶ（辞書順の先頭）。実行のたびに変わらないこと。
        review_sample_ids=tuple(sorted(review_candidates)[:_REVIEW_SAMPLE_SIZE]),
        unresolved_ast_family=unresolved_family,
    )
