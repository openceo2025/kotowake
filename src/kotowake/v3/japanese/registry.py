"""The pinned M3-C Japanese registry and closed-class lexicon.

This module is a permission list, not a usage closure: it declares every sort,
predicate signature, role, constant, particle mapping, and predicate surface
form the M3-C corpus is allowed to use. It maps morphology to typed symbols and
never maps an utterance to a graph.

Identifier characters carry no meaning downstream. The enumerator may consult
this table to turn a surface form into a typed symbol; it may never inspect the
characters of a symbol to prefer one reading over another.
"""

from __future__ import annotations

import hashlib
import json

from kotowake.v3.core.types import (
    ConstantRef,
    Polarity,
    PredicateId,
    PredicateSignature,
    RoleId,
    RoleSpec,
    SortId,
    SymbolId,
)

SORT = SortId("実体")

SUBJECT = "主体"
RECIPIENT = "相手"
THEME = "対象"
PLACE = "場所"
OWNER = "所有者"
OWNED = "所有物"
NAME = "名前"

POSSESSION_PREDICATE = "所有"

#: predicate identifier -> ((role, required), ...)
PREDICATE_ROLES: dict[str, tuple[tuple[str, bool], ...]] = {
    "渡す": ((SUBJECT, True), (RECIPIENT, True), (THEME, True)),
    "送る": ((SUBJECT, True), (RECIPIENT, False), (THEME, True), (PLACE, False)),
    "置く": ((SUBJECT, True), (PLACE, True), (THEME, True)),
    "行く": ((SUBJECT, True), (PLACE, True)),
    "会う": ((SUBJECT, True), (RECIPIENT, True)),
    "読む": ((SUBJECT, True), (THEME, True)),
    "買う": ((SUBJECT, True), (THEME, True)),
    "点検する": ((SUBJECT, True), (THEME, True)),
    "必要": ((SUBJECT, True), (THEME, True)),
    POSSESSION_PREDICATE: ((OWNER, True), (OWNED, True)),
    "名前": ((THEME, True), (NAME, True)),
}

CONSTANT_NAMES: tuple[str, ...] = (
    "太郎",
    "花子",
    "次郎",
    "本",
    "資料",
    "部品",
    "東京",
    "会社",
    "学校",
    "鍵",
    "車",
    "名前",
)

#: particle -> the roles it proposes, before the signature filters them
PARTICLE_ROLES: dict[str, tuple[str, ...]] = {
    "が": (SUBJECT,),
    "を": (THEME,),
    "に": (RECIPIENT, PLACE),
    "へ": (PLACE,),
    "で": (PLACE,),
    "は": (SUBJECT, THEME),
}

#: fixed prior weight of one particle-role reading; never learned or tuned
PARTICLE_ROLE_WEIGHT: dict[tuple[str, str], int] = {
    ("が", SUBJECT): 4,
    ("を", THEME): 4,
    ("へ", PLACE): 4,
    ("で", PLACE): 4,
    ("に", RECIPIENT): 3,
    ("に", PLACE): 2,
    ("は", SUBJECT): 3,
    ("は", THEME): 2,
}

LINK = "の"
ANAPHOR = "それ"
QUESTION_MARKER = "か"
INTERROGATIVES: tuple[str, ...] = ("誰", "何")

#: surface form -> (predicate identifier, polarity)
PREDICATE_FORMS: dict[str, tuple[str, Polarity]] = {}


def _register_forms(predicate: str, past: str, past_negative: str, plain: str, plain_negative: str) -> None:
    PREDICATE_FORMS[past] = (predicate, Polarity.POSITIVE)
    PREDICATE_FORMS[past_negative] = (predicate, Polarity.NEGATIVE)
    PREDICATE_FORMS[plain] = (predicate, Polarity.POSITIVE)
    PREDICATE_FORMS[plain_negative] = (predicate, Polarity.NEGATIVE)


_register_forms("渡す", "渡した", "渡さなかった", "渡す", "渡さない")
_register_forms("送る", "送った", "送らなかった", "送る", "送らない")
_register_forms("置く", "置いた", "置かなかった", "置く", "置かない")
_register_forms("行く", "行った", "行かなかった", "行く", "行かない")
_register_forms("会う", "会った", "会わなかった", "会う", "会わない")
_register_forms("読む", "読んだ", "読まなかった", "読む", "読まない")
_register_forms("買う", "買った", "買わなかった", "買う", "買わない")
_register_forms("点検する", "点検した", "点検しなかった", "点検する", "点検しない")
_register_forms("必要", "必要だった", "必要ではなかった", "必要だ", "必要ではない")


def role_id(name: str) -> RoleId:
    return RoleId(name)


def signature(predicate: str) -> PredicateSignature:
    """The typed signature of one permitted predicate."""
    roles = PREDICATE_ROLES[predicate]
    return PredicateSignature(
        PredicateId(predicate),
        tuple(RoleSpec(RoleId(name), SORT, required) for name, required in roles),
    )


def constant(name: str) -> ConstantRef:
    """The typed constant of one permitted surface noun."""
    if name not in CONSTANT_NAMES:
        raise KeyError(name)
    return ConstantRef(SymbolId(name), SORT)


def required_roles(predicate: str) -> tuple[str, ...]:
    return tuple(name for name, required in PREDICATE_ROLES[predicate] if required)


def permitted_roles(predicate: str) -> tuple[str, ...]:
    return tuple(name for name, _ in PREDICATE_ROLES[predicate])


def registry_document() -> dict[str, object]:
    """The exact document whose digest is pinned as semantic_registry_sha256."""
    return {
        "sorts": [SORT.value],
        "predicates": {
            predicate: [[name, required] for name, required in roles]
            for predicate, roles in PREDICATE_ROLES.items()
        },
        "constants": list(CONSTANT_NAMES),
        "particle_roles": {particle: list(roles) for particle, roles in PARTICLE_ROLES.items()},
    }


def registry_sha256() -> str:
    """Lowercase SHA-256 of the canonical registry document."""
    payload = json.dumps(
        registry_document(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
