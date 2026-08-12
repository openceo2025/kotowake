"""入力に根拠を持つ型付き AST 候補（G2）。

## なぜ述語名の差し替えだけでは足りないのか

既存の候補生成（`v2/p4_100/candidates.py`）は述語名しか書き換えない。
P4-102 の残差監査は、**誤りの 100% で述語・役割名・役割値のすべてが違う**
ことを実測した。述語名だけを直しても、その 1 件も gold に届かない。
NN は候補集合に無い正解を選べない。だから候補の側を型付きで広げる。

## 何を候補にしてよいか

```text
してよい  役割名の付け替え      「に」の多義解消は CLAUDE.md §2.2 が NN の仕事と定めた
          複合名詞と項の切り分け  「監視員報告書提出()」と「提出(主体=監視員,対象=報告書)」

してはならない  真理値 / 否定 / 条件構造 / 優先度
          AGENTS.md §19.3。ここを NN に決めさせた時点で推論を渡している
```

## 入力に根拠を持つとはどういうことか

役割の候補は、**その値が入力でどの助詞に付いていたか**から作る。
「に」に付いていた値には 相手・場所・時点・目的 を出すが、
「を」に付いていた値へ 場所 を出すことはしない。
根拠の無い候補は、正解を含む確率より、順位づけを難しくする害の方が大きい。

生成は決定的である。同じ入力に同じ候補集合が出なければ A/B が再現しない。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from ..jir.annotation_contract import ROLES, violations
from ..jir.ast import AstDocument

# 助詞 → その助詞が取りうる役割。既定を先頭に置く（順序は決定的）。
#
# 「に」だけが多義である。CLAUDE.md §2.2 が NN 補助の対象として名指ししたのは
# ここだけで、他は規則で決まる。**多義でないものへ候補を出さない。**
PARTICLE_ROLES: dict[str, tuple[str, ...]] = {
    "が": ("主体",),
    "を": ("対象",),
    # 「に」は R3 で七役割の inventory として固定する。既存の順序を
    # 先頭側に保ち、追加候補は入力の「に」根拠がある場合だけ出す。
    "に": ("相手", "場所", "時点", "目的", "方向", "対象", "主体"),
    # 「へ」が指すのは着点である。着点が場所として現れるか方向として現れるかは
    # 述語による（「倉庫へ搬出」は方向、「薬品庫へ入室」は場所）。
    # 述語ごとの表を持たないので、両方を候補にして順位づけへ渡す。
    "へ": ("方向", "場所", "相手"),
    "で": ("場所", "手段"),
    "から": ("起点",),
    "と": ("共同",),
    "まで": ("限度",),
}

# 状態述語に付く「が」は、動作主ではなく主題を指す。
#
#   緊急警報が作動した     作動 は出来事 → 主体
#   入構証が有効だ         有効 は状態   → 対象
#
# 「が」自体は一義（主格）だが、**主格が深層格のどれに当たるかは述語の型で決まる**。
# 入力の中でその語が「する」系に続くかどうかで見分ける。続かなければ状態述語である。
_VERBAL_TAILS: tuple[str, ...] = (
    "する", "し", "さ", "せ", "でき", "され",
)

_ATOM = re.compile(r"(?P<pred>[^\s(){}=,]+)\((?P<args>[^()]*)\)")


@dataclass(frozen=True)
class TypedCandidate:
    """一つの型付き候補。どの操作で作ったかを残す。"""

    jir: str
    operation: str
    detail: str = ""


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text))


def particle_after(sentence: str, value: str) -> str:
    """入力の中で、その値の直後に立っている格助詞を返す。

    見つからなければ空文字。**推測しない。** 根拠が取れない値には
    役割の候補を出さない。
    """
    text = _normalize(sentence)
    target = _normalize(value)
    if not target:
        return ""
    index = text.find(target)
    while index >= 0:
        tail = text[index + len(target) :]
        for particle in ("から", "まで", "が", "を", "に", "へ", "で", "と"):
            if tail.startswith(particle):
                return particle
        index = text.find(target, index + 1)
    return ""


def _predicate_value_share_clause(sentence: str, predicate: str, value: str) -> bool:
    """Require visible predicate/value locality before relabelling an atom.

    A document may carry a subject into a later conclusion atom even though
    that conclusion predicate never occurs beside the subject in the input.
    Treating the inherited subject as evidence for a new role creates an
    ungrounded candidate.  When the normalized predicate is not literally
    visible, keep the historical permissive path; the locality check applies
    only where both strings can be observed.
    """

    text = _normalize(sentence)
    pred = _normalize(predicate)
    target = _normalize(value)
    if not pred or not target or pred not in text or target not in text:
        return True
    clauses = re.split(r"[、。！？；;,!?]|場合|ならば|なら|とき|際", text)
    return any(pred in clause and target in clause for clause in clauses)


def is_stative(sentence: str, predicate: str) -> bool:
    """入力の中で、その述語語が動詞として使われていないか。

    使われていなければ状態述語であり、「が」に付く項は動作主ではなく主題である。
    語が入力に見つからなければ False（根拠が無いので候補を出さない）。
    """
    text = _normalize(sentence)
    target = _normalize(predicate)
    if not target or target not in text:
        return False
    index = text.find(target)
    while index >= 0:
        tail = text[index + len(target) :]
        if tail.startswith(_VERBAL_TAILS):
            return False
        index = text.find(target, index + 1)
    return True


def _parse_args(raw: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            role, value = part.split("=", 1)
            out.append((role.strip(), value.strip()))
        else:
            out.append(("", part))
    return out


def _render_args(args: list[tuple[str, str]]) -> str:
    return ", ".join(v if not r else f"{r}={v}" for r, v in args)


def _replace_atom(jir: str, index: int, new_atom: str) -> str:
    """文書中の index 番目のアトムだけを差し替える。"""
    out: list[str] = []
    last = 0
    for position, match in enumerate(_ATOM.finditer(jir)):
        if position != index:
            continue
        out.append(jir[last : match.start()])
        out.append(new_atom)
        last = match.end()
    out.append(jir[last:])
    return "".join(out)


def role_relabel(sentence: str, jir: str) -> list[TypedCandidate]:
    """役割名を、入力の助詞が許す別の役割へ付け替える。

    **述語ごとに、文書全体で一度に付け替える。** 同じ述語の同じ引数が
    条件・事実・結論・質問に何度も現れるので、1 アトムずつ直すと 5 編集要る。
    項構造は述語の性質であって出現箇所の性質ではないから、まとめて動かす方が
    意味にも合う。

    値が入力に見つからない、助詞が取れない、その助詞が一義である場合は
    候補を出さない。
    """
    grouped: dict[tuple[str, str], set[str]] = {}
    for match in _ATOM.finditer(jir):
        for role, value in _parse_args(match.group("args")):
            if role and role in ROLES:
                grouped.setdefault((match.group("pred"), role), set()).add(value)

    # 役割の列挙順も契約の一部である。受身の「に」主体のように、同じ
    # 文書で複数役割を同時に直す必要がある場合、相手の候補を先に出して
    # 深さ・幅の上限で正しい合成候補が欠落しないようにする。
    role_priority = {
        "相手": 0,
        "主体": 1,
        "対象": 2,
        "方向": 3,
        "場所": 4,
        "時点": 5,
        "目的": 6,
    }
    out: list[TypedCandidate] = []
    for (predicate, role), values in sorted(
        grouped.items(), key=lambda item: (item[0][0], role_priority.get(item[0][1], 99), item[0][1])
    ):
        # In a passive frame ``Xが Yに Pされた``, the ``に`` phrase is the
        # deep subject/agent.  Relabelling that established 主体 to an
        # arbitrary ``に`` sense is not an input-grounded alternative and
        # creates a direct path for a selector to break a correct rule.
        if role == "主体" and re.search(r"され(?:た|る|て|ない)", _normalize(sentence)):
            continue
        alternatives: list[str] = []
        for value in sorted(values):
            if not _predicate_value_share_clause(sentence, predicate, value):
                continue
            particle = particle_after(sentence, value)
            for candidate_role in PARTICLE_ROLES.get(particle, ()):
                if candidate_role != role and candidate_role not in alternatives:
                    alternatives.append(candidate_role)
            if (
                particle == "が"
                and role == "主体"
                and is_stative(sentence, predicate)
                and "対象" not in alternatives
            ):
                alternatives.append("対象")

        for candidate_role in alternatives:
            patched = _relabel_all(jir, predicate, role, candidate_role)
            if patched != jir:
                out.append(
                    TypedCandidate(
                        patched,
                        "role_relabel",
                        f"{predicate}: {role} -> {candidate_role}",
                    )
                )
    return out


_NI_VALUE = re.compile(r"(?P<value>[一-龥々ーァ-ヶA-Za-z0-9０-９]+)に")


def ni_values(sentence: str) -> tuple[str, ...]:
    """入力に明示された「に」直前の名詞値を決定的に返す。

    これは自由な名詞生成ではなく、入力表層に実際に現れた値だけを
    候補にするための根拠抽出である。曖昧な係り受けの解決は順位付け側に
    委ね、ここでは重複を除いた語彙だけを返す。
    """

    text = _normalize(sentence)
    return tuple(sorted({m.group("value") for m in _NI_VALUE.finditer(text)}))


def _inject_all(jir: str, predicate: str, role: str, value: str) -> str:
    """同じ述語の全出現へ、入力由来の値と役割を追加する。"""

    def rewrite(match: re.Match[str]) -> str:
        if match.group("pred") != predicate:
            return match.group(0)
        args = _parse_args(match.group("args"))
        if any(v == value or r == role for r, v in args):
            return match.group(0)
        return f"{predicate}({_render_args(args + [(role, value)])})"

    return _ATOM.sub(rewrite, jir)


def role_inject(sentence: str, jir: str) -> list[TypedCandidate]:
    """「に」直前の入力値が欠落している述語項へ型付き候補を追加する。

    既存の述語・値・文書構造を推測で置換せず、値は ``ni_values`` から、
    役割は ``PARTICLE_ROLES["に"]`` からのみ選ぶ。既に同じ値または役割
    がある atom は変更せず、文書全体で同じ述語を一貫して更新する。
    """

    text = _normalize(sentence)
    values = ni_values(text)
    if not values:
        return []

    predicates: dict[str, list[list[tuple[str, str]]]] = {}
    for match in _ATOM.finditer(jir):
        predicates.setdefault(match.group("pred"), []).append(
            _parse_args(match.group("args"))
        )

    out: list[TypedCandidate] = []
    for predicate, atom_args in sorted(predicates.items()):
        if predicate not in text:
            continue
        for value in values:
            if not _predicate_value_share_clause(text, predicate, value):
                continue
            for role in PARTICLE_ROLES["に"]:
                missing = any(
                    not any(
                        existing_value == value or existing_role == role
                        for existing_role, existing_value in args
                    )
                    for args in atom_args
                )
                if not missing:
                    continue
                patched = _inject_all(jir, predicate, role, value)
                if patched != jir:
                    out.append(
                        TypedCandidate(
                            patched,
                            "role_inject",
                            f"{predicate}: {role}={value} from に",
                        )
                    )
    return out


def _relabel_all(jir: str, predicate: str, role: str, new_role: str) -> str:
    """文書中の、その述語のその役割をすべて付け替える。"""

    def rewrite(match: re.Match[str]) -> str:
        if match.group("pred") != predicate:
            return match.group(0)
        args = _parse_args(match.group("args"))
        if any(r == new_role for r, _v in args):
            return match.group(0)
        patched = [(new_role if r == role else r, v) for r, v in args]
        return f"{predicate}({_render_args(patched)})"

    return _ATOM.sub(rewrite, jir)


def compound_split(sentence: str, jir: str) -> list[TypedCandidate]:
    """述語名に呑み込まれた項を、役割として外へ出す。

    「監視員報告書提出()」の 監視員 が入力で「が」に付いているなら、
    「提出(主体=監視員)」を候補にする。名前の途中を切るのではなく、
    **入力に助詞付きで現れている語だけ**を剥がす。
    """
    out: list[TypedCandidate] = []
    text = _normalize(sentence)
    for index, match in enumerate(_ATOM.finditer(jir)):
        name = match.group("pred")
        args = _parse_args(match.group("args"))
        for length in range(2, len(name) - 1):
            head = name[:length]
            particle = particle_after(text, head)
            role = PARTICLE_ROLES.get(particle, ("",))[0]
            if not role or not head or head not in text:
                continue
            rest = name[length:]
            if len(rest) < 2:
                continue
            patched = args + [(role, head)]
            atom = f"{rest}({_render_args(patched)})"
            out.append(
                TypedCandidate(
                    _replace_atom(jir, index, atom),
                    "compound_split",
                    f"{name} -> {rest} + {role}={head}",
                )
            )
    return out


def compound_merge(sentence: str, jir: str) -> list[TypedCandidate]:
    """項を述語名へ畳み込む。`compound_split` の逆向き。

    「苦情(主体=…)」ではなく「苦情()」が正しい生起表現である、
    というような場合に効く。畳み込むのは 主体 か 対象 に限る。
    """
    out: list[TypedCandidate] = []
    for index, match in enumerate(_ATOM.finditer(jir)):
        name = match.group("pred")
        args = _parse_args(match.group("args"))
        for slot, (role, value) in enumerate(args):
            if role not in ("主体", "対象") or not value or value.startswith("?"):
                continue
            patched = [a for position, a in enumerate(args) if position != slot]
            atom = f"{value}{name}({_render_args(patched)})"
            out.append(
                TypedCandidate(
                    _replace_atom(jir, index, atom),
                    "compound_merge",
                    f"{role}={value} -> 述語名へ",
                )
            )
    return out


def modality_move(sentence: str, jir: str) -> list[TypedCandidate]:
    """様相トークンを、文書内の別のアトムへ移す。

    「検査が完了すれば出荷は可能」で、可能 が条件側に付いてしまった場合に
    結論側へ移す。トークンを増やしも減らしもしない。**どの命題が可能なのかは
    位置の問題であって、真理値の問題ではない。**
    """
    from ..jir.annotation_contract import MODALS

    atoms = list(_ATOM.finditer(jir))
    out: list[TypedCandidate] = []
    for source, match in enumerate(atoms):
        args = _parse_args(match.group("args"))
        modals = [slot for slot, (r, v) in enumerate(args) if not r and v in MODALS]
        if not modals:
            continue
        slot = modals[0]
        token = args[slot][1]
        stripped = [a for position, a in enumerate(args) if position != slot]
        without = f"{match.group('pred')}({_render_args(stripped)})"
        for target, other in enumerate(atoms):
            if target == source:
                continue
            other_args = _parse_args(other.group("args"))
            if any(not r and v in MODALS for r, v in other_args):
                continue
            with_token = (
                f"{other.group('pred')}({_render_args(other_args + [('', token)])})"
            )
            patched = _replace_atom(jir, source, without)
            patched = _replace_atom(patched, target, with_token)
            out.append(
                TypedCandidate(
                    patched,
                    "modality_move",
                    f"{token}: {match.group('pred')} -> {other.group('pred')}",
                )
            )
    return out


OPERATIONS = (role_relabel, role_inject, compound_split, compound_merge, modality_move)


def _acceptable(jir: str) -> bool:
    """parse でき、契約に適合する候補だけを通す。

    壊れた候補を順位づけに混ぜても、選べる正解が増えるわけではない。
    """
    try:
        AstDocument.from_jir_text(jir)
    except Exception:
        return False
    return not violations(jir)


def typed_candidates(
    sentence: str, rule_jir: str, *, max_candidates: int = 64, depth: int = 2
) -> tuple[TypedCandidate, ...]:
    """規則層の出力から、型付き候補を決定的に作る。

    **1 編集では届かない。** P4-102 の残差監査は、誤りの 100% で述語・役割名・
    役割値のすべてが違うことを実測した。実際 L2 の 1 件は、状態述語の主格を
    主題へ直すのと、着点の役割を直すのと、二つを同時に行って初めて gold になる。
    だから深さ `depth` まで操作を合成する。

    先頭は必ず規則層の出力である（同点なら規則層が残るという約束）。
    幅は `max_candidates` で切る。切り方は決定的で、A/B が再現する。
    """
    out = [TypedCandidate(rule_jir, "rule")]
    if not rule_jir.strip():
        return tuple(out)

    seen = {rule_jir}
    frontier = [TypedCandidate(rule_jir, "rule")]
    for level in range(depth):
        next_frontier: list[TypedCandidate] = []
        for parent in frontier:
            for operation in OPERATIONS:
                for candidate in operation(sentence, parent.jir):
                    if candidate.jir in seen or not _acceptable(candidate.jir):
                        continue
                    seen.add(candidate.jir)
                    combined = TypedCandidate(
                        candidate.jir,
                        candidate.operation
                        if level == 0
                        else f"{parent.operation}+{candidate.operation}",
                        candidate.detail
                        if level == 0
                        else f"{parent.detail} / {candidate.detail}",
                    )
                    out.append(combined)
                    next_frontier.append(combined)
                    if len(out) >= max_candidates:
                        return tuple(out)
        frontier = next_frontier
        if not frontier:
            break
    return tuple(out)
