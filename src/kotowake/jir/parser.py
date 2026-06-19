"""JIR 正準テキスト形式のパーサ。

文法の正式定義は docs/jir-format.md。実装と文書が食い違ったらこの実装が正であり、
文書を直すこと。

行指向。全角記号（（）＝、：？＞　）は半角へ正規化して受理する。
日本語キーワード「もし」「ならば」「かつ」は予約語であり、述語名・値に使えない。
"""

from __future__ import annotations

import re

from ..logic.atoms import MODALITIES, Atom, Variable
from ..logic.truth_values import TruthValue
from .schema import (
    ClosedWorldStatement,
    FactStatement,
    FocusStatement,
    JirDocument,
    PriorityStatement,
    QuantifiedQueryStatement,
    QueryStatement,
    RuleStatement,
)
from ..logic.engine import Condition, MODE_ASSERTED, MODE_NAF


class JirParseError(Exception):
    def __init__(self, message: str, line_no: int | None = None, line: str = ""):
        self.line_no = line_no
        self.line = line
        loc = f"{line_no}行目: " if line_no is not None else ""
        src = f"  → {line}" if line else ""
        super().__init__(f"{loc}{message}{src}")


_ZEN2HAN = str.maketrans(
    {
        "（": "(",
        "）": ")",
        "＝": "=",
        "，": ",",
        "、": ",",
        "：": ":",
        "？": "?",
        "＞": ">",
        "　": " ",
    }
)

_FACT_RE = re.compile(r"^事実\s+(\S+)\s*:\s*(.+)$")
_RULE_RE = re.compile(r"^(規則|例外)\s+(\S+)\s*:\s*(.+)$")
_RULE_BODY_RE = re.compile(r"^もし\s*(.+?)\s*ならば\s*(.+)$")
_PRIORITY_RE = re.compile(r"^優先\s*:\s*(\S+)\s*>\s*(\S+)$")
_QUERY_RE = re.compile(r"^質問\s+(\S+)\s*:\s*(.+?)\s*=\s*\?$")
_QUANTIFIED_QUERY_RE = re.compile(
    r"^量化\s+(\S+)\s*:\s*(全称|存在)\s+(\?\S+)\s+in\s+([^:]+?)\s*:\s*(.+?)\s*=\s*(\S+)$"
)
_FOCUS_RE = re.compile(
    r"^(限定|焦点)\s+(\S+)\s*:\s*(.+?)\s+(only|のみ|だけ|しか|も|こそ)(?:\s+(\S+)\s+in\s+(\S+))?$"
)
_CLOSED_WORLD_RE = re.compile(r"^閉世界\s+(\S+)\s*:\s*(.+?)\s+in\s+(\S+)$")
_LITERAL_RE = re.compile(r"^([^()=\s,]+)\s*\((.*)\)\s*(?:=\s*(\S+))?$")


def _parse_literal(text: str, line_no: int, line: str) -> tuple[Atom, TruthValue]:
    m = _LITERAL_RE.match(text.strip())
    if m is None:
        raise JirParseError(
            f"リテラルとして解釈できません: {text.strip()!r}（形式: 述語(役割=値, ...) = 真理値）",
            line_no,
            line,
        )
    predicate, arg_str, truth_str = m.group(1), m.group(2), m.group(3)
    args: dict[str, str | Variable] = {}
    modality: str | None = None
    for part in (p.strip() for p in arg_str.split(",")):
        if not part:
            continue
        if "=" in part:
            role, _, value = part.partition("=")
            role, value = role.strip(), value.strip()
            if not role or not value:
                raise JirParseError(f"引数の形式が不正です: {part!r}", line_no, line)
            if role in args:
                raise JirParseError(f"役割 {role!r} が重複しています", line_no, line)
            # M3: ? で始まる値は変数
            if value.startswith("?"):
                if len(value) == 1:
                    raise JirParseError(f"変数名が空です: {part!r}", line_no, line)
                args[role] = Variable(value[1:])
            else:
                args[role] = value
        elif part in MODALITIES:
            if modality is not None:
                raise JirParseError("様相は1つだけ指定できます", line_no, line)
            modality = part
        else:
            raise JirParseError(
                f"引数 {part!r} は 役割=値 でも様相({'/'.join(MODALITIES)})でもありません",
                line_no,
                line,
            )
    if truth_str is None:
        value = TruthValue.TRUE
    else:
        try:
            value = TruthValue.from_text(truth_str)
        except ValueError as e:
            raise JirParseError(str(e), line_no, line) from e
    return Atom.make(predicate, args, modality), value


def _parse_conditions(text: str, line_no: int, line: str) -> tuple[Condition, ...]:
    conditions = []
    for part in (p.strip() for p in text.split("かつ")):
        if not part:
            raise JirParseError("空の条件があります", line_no, line)
        mode = MODE_ASSERTED
        if part.startswith("未証明 "):
            mode = MODE_NAF
            part = part.removeprefix("未証明 ").strip()
        atom, value = _parse_literal(part, line_no, line)
        conditions.append(Condition(atom, value, mode))
    return tuple(conditions)


def _parse_variable(text: str, line_no: int, line: str) -> Variable:
    if not text.startswith("?") or len(text) == 1:
        raise JirParseError(f"変数の形式が不正です: {text!r}", line_no, line)
    return Variable(text[1:])


def _parse_domain_spec(text: str) -> tuple[str, str]:
    spec = text.strip()
    if "." in spec:
        predicate, role = spec.rsplit(".", 1)
        return predicate.strip(), role.strip()
    return spec, "主体"


def parse_document(text: str) -> JirDocument:
    """JIR テキストを文書へ変換する。構文エラーは行番号つきの JirParseError。"""
    facts: list[FactStatement] = []
    rules: list[RuleStatement] = []
    priorities: list[PriorityStatement] = []
    queries: list[QueryStatement] = []
    quantified_queries: list[QuantifiedQueryStatement] = []
    focuses: list[FocusStatement] = []
    closed_worlds: list[ClosedWorldStatement] = []

    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.translate(_ZEN2HAN).strip()
        if not line or line.startswith("#"):
            continue

        if m := _FACT_RE.match(line):
            atom, value = _parse_literal(m.group(2), line_no, raw)
            facts.append(FactStatement(m.group(1), atom, value, raw.strip()))
        elif m := _RULE_RE.match(line):
            kind, stmt_id, body = m.group(1), m.group(2), m.group(3)
            bm = _RULE_BODY_RE.match(body)
            if bm is None:
                raise JirParseError(
                    "規則の形式が不正です（形式: もし 条件 [かつ 条件 ...] ならば 結論）",
                    line_no,
                    raw,
                )
            conditions = _parse_conditions(bm.group(1), line_no, raw)
            conclusion, value = _parse_literal(bm.group(2), line_no, raw)
            rules.append(
                RuleStatement(stmt_id, kind, conditions, conclusion, value, raw.strip())
            )
        elif m := _PRIORITY_RE.match(line):
            priorities.append(PriorityStatement(m.group(1), m.group(2), raw.strip()))
        elif m := _QUERY_RE.match(line):
            atom, value = _parse_literal(m.group(2) + "()" if "(" not in m.group(2) else m.group(2), line_no, raw)
            if value is not TruthValue.TRUE:
                raise JirParseError("質問に真理値は指定できません（= ? のみ）", line_no, raw)
            queries.append(QueryStatement(m.group(1), atom, raw.strip()))
        elif m := _QUANTIFIED_QUERY_RE.match(line):
            stmt_id, quantifier, var_text, domain_spec, atom_text, truth_text = m.groups()
            variable = _parse_variable(var_text, line_no, raw)
            domain_predicate, domain_role = _parse_domain_spec(domain_spec)
            atom, _ = _parse_literal(atom_text, line_no, raw)
            try:
                expected = TruthValue.from_text(truth_text)
            except ValueError as e:
                raise JirParseError(str(e), line_no, raw) from e
            quantified_queries.append(
                QuantifiedQueryStatement(
                    stmt_id,
                    quantifier,
                    variable,
                    domain_predicate,
                    atom,
                    expected,
                    domain_role,
                    raw.strip(),
                )
            )
        elif m := _FOCUS_RE.match(line):
            kind, stmt_id, literal_text, operator, role, domain_predicate = m.groups()
            atom, value = _parse_literal(literal_text, line_no, raw)
            focuses.append(
                FocusStatement(
                    stmt_id=stmt_id,
                    atom=atom,
                    value=value,
                    operator=operator,
                    role=role or "",
                    domain_predicate=domain_predicate or "",
                    source_text=raw.strip(),
                    kind=kind,
                )
            )
        elif m := _CLOSED_WORLD_RE.match(line):
            stmt_id, atom_text, domain_spec = m.groups()
            atom, value = _parse_literal(atom_text, line_no, raw)
            if value is not TruthValue.TRUE:
                raise JirParseError("閉世界宣言の命題に真理値は指定できません", line_no, raw)
            variables = tuple(atom.variables)
            if len(variables) != 1:
                raise JirParseError("閉世界宣言の命題は変数を1つだけ含めてください", line_no, raw)
            domain_predicate, domain_role = _parse_domain_spec(domain_spec)
            closed_worlds.append(
                ClosedWorldStatement(
                    stmt_id,
                    atom,
                    domain_predicate,
                    variables[0],
                    domain_role,
                    raw.strip(),
                )
            )
        else:
            raise JirParseError(
                "解釈できない行です（事実/規則/例外/優先/質問/量化/限定/焦点/閉世界/# のいずれかで始めてください）",
                line_no,
                raw,
            )

    return JirDocument(
        facts=tuple(facts),
        rules=tuple(rules),
        priorities=tuple(priorities),
        queries=tuple(queries),
        quantified_queries=tuple(quantified_queries),
        focuses=tuple(focuses),
        closed_worlds=tuple(closed_worlds),
    )
