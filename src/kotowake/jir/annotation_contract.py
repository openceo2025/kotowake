"""JIR 注釈契約 v1 — 正準化と検査。

正は [docs/jir-annotation-contract.md](../../../docs/jir-annotation-contract.md)。
本modは契約のうち**機械的に判定できる部分**だけを実装する。

```text
R1  述語名は語彙的意味を担う部分だけ    する / である / です / だ を落とす
R2  様相は裸トークン                  利用可能(対象=X) -> 利用(対象=X, 可能)
R3  役割名は閉じた表から取る
R4  量宣言は事実として出す             ← 文書だけからは判定できない。ここでは扱わない
R5  並び順は意味を持たない             ← 正規化しない
```

## R4 をここで扱わない理由

値事実が無いことが「宣言が無かった」のか「宣言を落とした」のかは、
入力を読まなければ分からない。入力を読む判定は規則層の仕事であり、
それを検査へ入れると、規則層の出力で gold を採点することになる。

## 剥がしてよい `する` の条件

`〜する` を落とすのは、落とした残りが語彙項目として立つ場合に限る。
`渡す` は `する` で終わらないので対象外。`面する` のように語幹が
1 文字になるものは落とさない（`面` は語彙項目として立たない）。
判定は形態素解析に頼らず、**語幹の長さ**という保守的な条件で行う。
取り逃せば lint が違反として報告するだけだが、誤って剥がせば
別の述語と衝突した名前が黙って作られる。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CONTRACT_VERSION = "jir-annotation-contract.v1"

# R2。アトムの同一性に含める様相トークン。
MODALS: tuple[str, ...] = ("可能", "義務", "禁止")

# R2 の検査対象。`不可能` は真理値の反転を伴い機械的に書き換えられないため、
# 正規化はせず違反として報告する。
_MODAL_TAILS: tuple[str, ...] = ("不可能", "可能", "義務", "禁止")

# R3。深層格は CLAUDE.md §2.2、制約の役割は logic/constraints.py が正。
ROLES: frozenset[str] = frozenset(
    {
        "主体", "対象", "相手", "場所", "手段", "起点", "共同", "方向", "限度",
        "時点", "目的",
        "値", "左", "右", "開始", "終了", "日数", "集合", "要素", "個数",
    }
)

# R1。述語名から落とす述語化要素。長いものから照合する。
_PREDICATIVE_TAILS: tuple[str, ...] = (
    "している", "しました", "されている", "されました",
    "である", "でない", "される", "された", "します", "した", "する",
    "です", "だ",
)

# 語幹がこれより短くなる場合は落とさない（`面する` の `面`）。
_MIN_STEM = 2

_ATOM = re.compile(r"(?P<pred>[^\s(){}=,]+)\((?P<args>[^()]*)\)")


@dataclass(frozen=True)
class Violation:
    """契約違反 1 件。"""

    rule: str
    atom: str
    detail: str

    def __str__(self) -> str:
        return f"{self.rule}: {self.atom} — {self.detail}"


def canonical_predicate(name: str) -> str:
    """R1 + R2 を述語名へ適用する。様相は分離せず、名前だけを返す。

    様相の分離は `canonical_atom_parts` が行う（引数側へ足す必要があるため）。
    """
    name = name.strip()
    for tail in _PREDICATIVE_TAILS:
        if name.endswith(tail) and len(name) - len(tail) >= _MIN_STEM:
            return name[: -len(tail)]
    return name


def split_modal(name: str) -> tuple[str, str | None]:
    """R2。述語名に埋まった様相を切り出す。`利用可能` -> (`利用`, `可能`)。

    `不可能` は真理値の反転を伴うので切り出さない（違反として残す）。
    """
    if name.endswith("不可能"):
        return name, None
    for tail in MODALS:
        if name.endswith(tail) and len(name) - len(tail) >= _MIN_STEM:
            return name[: -len(tail)], tail
    return name, None


def _parse_args(raw: str) -> list[tuple[str, str]]:
    """`主体=X, 可能` -> [("主体", "X"), ("", "可能")]。"""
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


def canonical_atom(text: str) -> str:
    """アトム 1 個を契約 v1 の形へ直す。情報は足さない。"""
    match = _ATOM.fullmatch(text.strip())
    if not match:
        return text
    name = match.group("pred")
    args = _parse_args(match.group("args"))

    name = canonical_predicate(name)
    name, modal = split_modal(name)
    if modal is not None and not any(v == modal for r, v in args if not r):
        args.append(("", modal))
    return f"{name}({_render_args(args)})"


def normalize_jir(jir: str) -> str:
    """文書中のすべてのアトムを契約 v1 の形へ直す。

    命題の並び・ID・真理値・条件構造は触らない（R5）。
    """
    return _ATOM.sub(lambda m: canonical_atom(m.group(0)), jir)


def normalize_record(record: dict) -> bool:
    """データセット 1 行を契約 v1 へ直す。変更があれば True。

    gold は `target_jir` だけに書かれていない。`target_ast` は同じ命題の
    別表現であり、`logic_result` と `trace` はアトム文字列を持つ。
    **一つだけ直すと、行の中で版が食い違う。**
    `target_ast` は書き換えではなく、直した JIR から作り直す。

    自然文（`input` `answer`）は触らない。述語表記の規約は JIR の話であり、
    日本語の文が `する` を使うことは何も間違っていない。
    """
    changed = False
    gold = str(record.get("target_jir") or "")
    if gold:
        new_gold = normalize_jir(gold)
        if new_gold != gold:
            record["target_jir"] = new_gold
            changed = True
        gold = new_gold

    if record.get("target_ast"):
        rewritten = _normalize_ast(record["target_ast"])
        if rewritten != record["target_ast"]:
            record["target_ast"] = rewritten
            changed = True

    for key in ("logic_result", "trace"):
        if key not in record:
            continue
        rewritten = _normalize_nested(record[key])
        if rewritten != record[key]:
            record[key] = rewritten
            changed = True
    return changed


def _normalize_ast(value):
    """AST の `predicate` フィールドだけを契約 v1 へ直す。

    JIR から作り直さないのは、保存された AST が `holes` や `metadata` など
    JIR に無い情報を持っているためで、**作り直せばそれが黙って消える**。
    ここは述語名の正規化に徹し、それ以外の構造には触れない。
    `source_text` は JIR の断片なので、アトムの書式として正規化する。
    """
    if isinstance(value, dict):
        out = {k: _normalize_ast(v) for k, v in value.items()}
        name = out.get("predicate")
        if isinstance(name, str) and name:
            canonical = canonical_predicate(name)
            canonical, modal = split_modal(canonical)
            out["predicate"] = canonical
            if modal is not None and not out.get("modality"):
                out["modality"] = modal
        return out
    if isinstance(value, list):
        return [_normalize_ast(v) for v in value]
    if isinstance(value, str):
        return normalize_jir(value)
    return value


def _normalize_nested(value):
    if isinstance(value, dict):
        return {k: _normalize_nested(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_nested(v) for v in value]
    if isinstance(value, str):
        return normalize_jir(value)
    return value


def violations(jir: str) -> list[Violation]:
    """契約違反を列挙する。空リストなら適合。"""
    found: list[Violation] = []
    for match in _ATOM.finditer(jir):
        atom = match.group(0)
        name = match.group("pred")
        if name.startswith("?"):
            continue

        for tail in _PREDICATIVE_TAILS:
            if name.endswith(tail) and len(name) - len(tail) >= _MIN_STEM:
                found.append(
                    Violation("R1", atom, f"述語名に述語化要素 {tail} が入っている")
                )
                break

        if name in _MODAL_TAILS:
            # 「出荷は可能か」を 可能(主体=出荷) と読むと、様相が述語になり
            # 基底命題が消える。正しくは 出荷(可能)。
            found.append(Violation("R2", atom, f"様相 {name} が述語になっている"))
        for tail in _MODAL_TAILS:
            if name.endswith(tail) and len(name) - len(tail) >= _MIN_STEM:
                found.append(
                    Violation("R2", atom, f"述語名に様相 {tail} が埋め込まれている")
                )
                break

        for role, value in _parse_args(match.group("args")):
            if not role:
                if value not in MODALS:
                    found.append(
                        Violation("R2", atom, f"様相でない裸トークン {value}")
                    )
            elif role not in ROLES:
                found.append(Violation("R3", atom, f"表に無い役割名 {role}"))
    return found


def conforms(jir: str) -> bool:
    return not violations(jir)
