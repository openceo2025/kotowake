"""Legacy bundle migration into quarantine (P4-090A).

旧 accepted.jsonl は 1レコードに複数の候補行が束ねられており、judge は
**バンドル全体** を見て ACCEPT を出していた。行ごとの証拠が存在しない。

したがってこの移行は「行に割って accepted にする」ものではない。
`quarantine` レコードを作るだけであり、再判定または人手レビューを要求する。
自動昇格の経路はこのモジュールに存在しない。
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Sequence

from .provenance import (
    SCHEMA_VERSION,
    CandidateRecord,
    CorpusTier,
    ReviewStatus,
)
from .responses import parse_legacy_bundle

LEGACY_PROMPT_VERSION = "legacy-unversioned"
LEGACY_REVIEW_NOTE = (
    "legacy bundle: 旧 judge はバンドル全体を判定しており、"
    "この行に対する独立した判定は存在しない。再判定または人手レビューが必要。"
)


def migrate_legacy_record(
    obj: dict[str, Any],
    *,
    source_dataset: str,
    source_split: str = "",
    generator_model: str = "",
    judge_model: str = "",
    generated_at: str = "",
    source_example_id: str = "",
) -> list[CandidateRecord]:
    """legacy 1レコードを、行ごとの quarantine レコード列にする。

    6行のバンドルは6件の quarantine レコードになる。6件の accepted には
    ならない（AGENTS.md §19.4E の完了条件2）。
    """
    original = str(obj.get("original", ""))
    gold_jir = str(obj.get("gold_jir", ""))
    persona = str(obj.get("persona", ""))
    bundle = str(obj.get("paraphrase", ""))

    parsed = parse_legacy_bundle(bundle, original=original)

    records: list[CandidateRecord] = []
    for candidate in parsed.candidates:
        record = CandidateRecord(
            schema_version=SCHEMA_VERSION,
            source_example_id=source_example_id or _fallback_example_id(original),
            original=original,
            paraphrase=candidate.text,
            gold_jir=gold_jir,
            source_dataset=source_dataset,
            source_split=source_split,
            persona=persona,
            generator_model=generator_model,
            judge_model=judge_model,
            generator_prompt_version=LEGACY_PROMPT_VERSION,
            judge_prompt_version=LEGACY_PROMPT_VERSION,
            candidate_index=candidate.index,
            # 旧 judge の verdict は行に対する判定ではないので引き継がない。
            judge_verdict="",
            judge_confidence=0.0,
            judge_reason="",
            review_status=ReviewStatus.PENDING,
            review_method="",
            review_notes=LEGACY_REVIEW_NOTE,
            corpus_tier=CorpusTier.QUARANTINE,
            generated_at=generated_at,
        ).with_computed_ids()
        # 移行時の tier は無条件に quarantine。ゲートを通しても上げない。
        records.append(replace(record, corpus_tier=CorpusTier.QUARANTINE))
    return records


def _fallback_example_id(original: str) -> str:
    """legacy には元例IDが無いので、原文から決定的なIDを作る。"""
    import hashlib

    digest = hashlib.sha256(original.encode("utf-8")).hexdigest()[:16]
    return f"legacy-{digest}"


def migrate_legacy_file(
    path: str | Path,
    *,
    source_split: str = "",
    generator_model: str = "",
    judge_model: str = "",
    generated_at: str = "",
    id_lookup: dict[str, str] | None = None,
) -> list[CandidateRecord]:
    """legacy JSONL 全体を quarantine レコード列へ移行する。

    `id_lookup` は 原文 → 元例ID の対応表。与えられれば root を正しく辿れる。
    """
    source = Path(path)
    lookup = id_lookup or {}
    records: list[CandidateRecord] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        records.extend(
            migrate_legacy_record(
                obj,
                source_dataset=str(source),
                source_split=source_split,
                generator_model=generator_model,
                judge_model=judge_model,
                generated_at=generated_at,
                source_example_id=lookup.get(str(obj.get("original", "")), ""),
            )
        )
    return records


def write_records(records: Iterable[CandidateRecord], path: str | Path) -> int:
    """1行1候補で書き出す。改行を含む paraphrase はここで拒否される。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as f:
        for record in records:
            if "\n" in record.paraphrase or "\r" in record.paraphrase:
                raise ValueError(
                    f"paraphrase contains a newline; schema forbids it: {record.candidate_id}"
                )
            f.write(json.dumps(record.to_jsonable(), ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def read_records(path: str | Path) -> list[CandidateRecord]:
    source = Path(path)
    records: list[CandidateRecord] = []
    for line_no, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(CandidateRecord.from_jsonable(json.loads(line)))
        except Exception as e:
            raise ValueError(f"{source}:{line_no}: invalid candidate record: {e}") from e
    return records
