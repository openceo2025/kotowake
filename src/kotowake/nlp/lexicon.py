"""KOTOWAKE logical lexicon.

This is not a general Japanese dictionary.  It maps Japanese surface patterns
to logical operators, role candidates, and predicate aliases used by the input
layer.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LogicalOperatorEntry:
    surface: str
    operator: str
    value: str = ""
    priority: int = 0


@dataclass(frozen=True)
class RoleParticleEntry:
    particle: str
    roles: tuple[str, ...]
    note: str = ""


@dataclass(frozen=True)
class PredicateAliasEntry:
    surface: str
    predicate: str
    roles: tuple[tuple[str, str], ...] = ()
    modality: str | None = None


LOGICAL_OPERATORS: tuple[LogicalOperatorEntry, ...] = (
    LogicalOperatorEntry("ただし", "exception"),
    LogicalOperatorEntry("例外として", "exception"),
    LogicalOperatorEntry("ならば", "condition"),
    LogicalOperatorEntry("場合", "condition"),
    LogicalOperatorEntry("かつ", "and"),
    LogicalOperatorEntry("または", "or"),
    LogicalOperatorEntry("ではない", "truth", "偽"),
    LogicalOperatorEntry("とは限らない", "truth", "不明"),
    LogicalOperatorEntry("かもしれない", "truth", "推定真"),
    LogicalOperatorEntry("に違いない", "truth", "推定真"),
    LogicalOperatorEntry("べき", "modality", "義務"),
    LogicalOperatorEntry("してはいけない", "modality", "禁止"),
    LogicalOperatorEntry("できる", "modality", "可能"),
)


ROLE_PARTICLES: tuple[RoleParticleEntry, ...] = (
    RoleParticleEntry("が", ("主体",)),
    RoleParticleEntry("を", ("対象",)),
    RoleParticleEntry("に", ("相手", "場所", "時点", "目的"), "context dependent"),
    RoleParticleEntry("で", ("場所", "手段"), "context dependent"),
    RoleParticleEntry("から", ("起点", "原因")),
    RoleParticleEntry("へ", ("方向",)),
    RoleParticleEntry("と", ("相手",)),
    RoleParticleEntry("まで", ("方向",)),
)


PREDICATE_ALIASES: tuple[PredicateAliasEntry, ...] = (
    PredicateAliasEntry("納期短縮", "短縮する", (("対象", "納期"),), "可能"),
    PredicateAliasEntry("部品納入が遅れる", "遅延する", (("主体", "部品納入"),)),
    PredicateAliasEntry("仕様変更がある", "仕様変更あり"),
    PredicateAliasEntry("仕様変更はない", "仕様変更あり", (), None),
)


def operator_entries_for(text: str) -> tuple[LogicalOperatorEntry, ...]:
    return tuple(entry for entry in LOGICAL_OPERATORS if entry.surface in text)


def roles_for_particle(particle: str) -> tuple[str, ...]:
    for entry in ROLE_PARTICLES:
        if entry.particle == particle:
            return entry.roles
    return ()


def alias_for_surface(surface: str) -> PredicateAliasEntry | None:
    for entry in PREDICATE_ALIASES:
        if entry.surface == surface:
            return entry
    return None
