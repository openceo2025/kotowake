"""Corpus integrity layer for KOTOWAKE v2 (P4-090 / roadmap-v3 G1).

LLM 生成データは候補であって教師ではない（AGENTS.md §12）。このパッケージは
候補が学習データになるまでに通さねばならない検査を、小さく検証可能な単位に
分けて実装する。

```text
provenance : 1候補=1レコードのスキーマ、決定的ID、corpus tier
responses  : 構造化応答のパース / legacy バンドルの行分割
gates      : 機械的検査と昇格規則（train へ上げてよいかの唯一の判断点）
splits     : 意味族単位の分割（ID 単位ではなく root/AST family 単位）
audit      : 監査レポート
```

思想上の要点:

```text
- gold JIR の検証は「継承した目標が well-formed である」ことしか証明しない。
  新しい自然文がその目標を保存している証拠にはならない（AGENTS.md §19.4D）。
- LLM judge は証拠のひとつであって証明ではない。独立に検査可能な検査と
  組み合わせて初めて train へ昇格できる。
- 判定できないものは fail closed して quarantine に置く。暗黙に通さない。
```
"""

from .provenance import (
    SCHEMA_VERSION,
    CandidateRecord,
    CorpusTier,
    MechanicalChecks,
    ReviewStatus,
    ast_family_id,
    candidate_id,
    normalize_text,
)
from .responses import (
    CandidateText,
    ParsedResponse,
    parse_legacy_bundle,
    parse_structured_response,
)
from .gates import (
    GateResult,
    PromotionDecision,
    decide_tier,
    run_mechanical_checks,
)
from .splits import (
    GroupItem,
    SplitAssignment,
    assign_splits,
    build_groups,
    check_overlap,
)
from .migrate import (
    migrate_legacy_file,
    migrate_legacy_record,
    read_records,
    write_records,
)
from .audit import AuditReport, build_audit_report

__all__ = [
    "SCHEMA_VERSION",
    "CandidateRecord",
    "CorpusTier",
    "MechanicalChecks",
    "ReviewStatus",
    "ast_family_id",
    "candidate_id",
    "normalize_text",
    "CandidateText",
    "ParsedResponse",
    "parse_legacy_bundle",
    "parse_structured_response",
    "GateResult",
    "PromotionDecision",
    "decide_tier",
    "run_mechanical_checks",
    "GroupItem",
    "SplitAssignment",
    "assign_splits",
    "build_groups",
    "check_overlap",
    "migrate_legacy_file",
    "migrate_legacy_record",
    "read_records",
    "write_records",
    "AuditReport",
    "build_audit_report",
]
