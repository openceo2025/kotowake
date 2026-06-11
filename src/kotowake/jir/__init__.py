"""JIR: Japanese-readable typed predicate logic IR.

人間可読（日本語述語表記）かつ機械可換（論理エンジンの型へ決定的に変換可能）。
このパッケージがシステムの契約（contract）であり、パーサLLM・論理エンジン・
レンダラは JIR だけで会話する（CLAUDE.md §2.5）。
"""

from .schema import (
    FactStatement,
    JirDocument,
    PriorityStatement,
    QueryStatement,
    RuleStatement,
)
from .parser import JirParseError, parse_document
from .validator import JirValidationError, ValidationIssue, assert_valid, validate

__all__ = [
    "FactStatement",
    "RuleStatement",
    "PriorityStatement",
    "QueryStatement",
    "JirDocument",
    "parse_document",
    "JirParseError",
    "validate",
    "assert_valid",
    "ValidationIssue",
    "JirValidationError",
]
