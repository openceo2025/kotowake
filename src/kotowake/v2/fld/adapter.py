"""JFLD -> KOTOWAKE JIR/AST/Trace adapter.

The adapter uses the released ``*_formula`` columns as the semantic source of
truth.  Each formula becomes a finite ``FLD真(対象=...)`` proposition in JIR;
truth-table rules connect the proposition to its children, and implication
nodes receive a forward modus-ponens rule.  This keeps the conversion inside
the existing JIR/AST/logic/Trace pipeline without pretending that a Japanese
surface sentence can be re-parsed perfectly by the KOTOWAKE natural-language
bridge.

JFLD's own world-assumption label remains the benchmark gold label.  The
converted KOTOWAKE inference is retained as an independent diagnostic and a
conversion mismatch is recorded instead of being silently repaired.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from ...jir.ast import AstDocument
from ...logic.trace_schema import (
    TraceRecord,
    trace_records_from_jsonable,
)
from ..dataset import LogicResultRecord, V2Example
from .formula import (
    Formula,
    FormulaAnd,
    FormulaAtom,
    FormulaImplies,
    FormulaNot,
    FormulaOr,
    FormulaQuantifier,
    canonical_formula,
    collect_constants,
    formula_id,
    iter_subformulas,
    parse_formula,
    repair_text_encoding,
    structural_signature,
    substitute,
)


JFLD_DATASET = "hitachi-nlp/JFLD"
JFLD_LABELS = frozenset({"PROVED", "DISPROVED", "UNKNOWN"})
_LABEL_TO_TRUTH = {"PROVED": "真", "DISPROVED": "偽", "UNKNOWN": "不明"}
_FORMULA_FACT_RE = re.compile(r"(?<!\S)(fact\d+)\s*:")
_STEP_RE = re.compile(r"^(.+?)\s*(?:->|→)\s*(.+?)\s*$")


class JFLDAdapterError(ValueError):
    """Raised when a source row cannot be converted safely."""


def normalize_jfld_label(value: Any) -> str:
    label = str(value or "").strip().upper()
    if label in JFLD_LABELS:
        return label
    aliases = {
        "真": "PROVED",
        "偽": "DISPROVED",
        "不明": "UNKNOWN",
        "TRUE": "PROVED",
        "FALSE": "DISPROVED",
    }
    if label in aliases:
        return aliases[label]
    raise JFLDAdapterError(f"unknown JFLD label: {value!r}")


def stable_row_id(
    *,
    config: str,
    split: str,
    row_index: int,
    dataset_revision: str,
    dataset: str = JFLD_DATASET,
) -> str:
    """Return an ID bound to the pinned dataset and physical row position."""

    stable = "|".join(
        (dataset, dataset_revision, str(config), str(split), str(int(row_index)))
    )
    return "jfld-" + hashlib.sha256(stable.encode("utf-8")).hexdigest()[:20]


def split_formula_facts(text: str | Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Split the serialized ``fact1: ... fact2: ...`` formula column."""

    if isinstance(text, (list, tuple)):
        return tuple((f"fact{i}", str(value).strip()) for i, value in enumerate(text, 1))
    raw = repair_text_encoding(str(text or "")).strip()
    if not raw:
        return ()
    matches = list(_FORMULA_FACT_RE.finditer(raw))
    if not matches:
        return (("fact1", raw),)
    result: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        formula = raw[start:end].strip()
        if not formula:
            raise JFLDAdapterError(f"empty formula for {match.group(1)}")
        result.append((match.group(1), formula))
    return tuple(result)


def _formula_node_map(roots: Iterable[Formula]) -> dict[str, Formula]:
    """Collect root, child, and finite quantifier-instantiation nodes."""

    roots = tuple(roots)
    constants = collect_constants(roots)
    pending = list(roots)
    nodes: dict[str, Formula] = {}
    while pending:
        node = pending.pop()
        key = canonical_formula(node)
        if key in nodes:
            continue
        nodes[key] = node
        if isinstance(node, FormulaNot):
            pending.append(node.child)
        elif isinstance(node, (FormulaAnd, FormulaOr, FormulaImplies)):
            pending.extend((node.left, node.right))
        elif isinstance(node, FormulaQuantifier):
            pending.append(node.body)
            for constant in constants:
                pending.append(substitute(node.body, node.variable, constant))
    return nodes


def _truth_atom(node: Formula) -> str:
    return f"FLD真(対象={formula_id(node)})"


def _condition(atom: str, value: str) -> str:
    return f"{atom} = {value}"


def _rule(
    rule_id: str,
    conditions: Sequence[tuple[str, str]],
    conclusion: tuple[str, str],
) -> str:
    condition_text = " かつ ".join(_condition(atom, value) for atom, value in conditions)
    return (
        f"規則 {rule_id}: もし {condition_text} ならば "
        f"{_condition(conclusion[0], conclusion[1])}"
    )


def _definition_rules(node: Formula, constants: Sequence[str]) -> list[str]:
    """Lower one formula node into truth-table/forward-chaining JIR rules."""

    parent = _truth_atom(node)
    node_id = formula_id(node)
    rules: list[str] = []

    def add(suffix: str, conditions: Sequence[tuple[str, str]], value: str, target: str = parent) -> None:
        rules.append(_rule(f"DEF_{node_id}_{suffix}", conditions, (target, value)))

    if isinstance(node, FormulaNot):
        child = _truth_atom(node.child)
        add("N_TRUE", [(child, "偽")], "真")
        add("N_FALSE", [(child, "真")], "偽")
        add("N_CHILD_FALSE", [(parent, "真")], "偽", child)
        add("N_CHILD_TRUE", [(parent, "偽")], "真", child)
    elif isinstance(node, FormulaAnd):
        left, right = _truth_atom(node.left), _truth_atom(node.right)
        add("A_TRUE", [(left, "真"), (right, "真")], "真")
        add("A_LEFT_FALSE", [(left, "偽")], "偽")
        add("A_RIGHT_FALSE", [(right, "偽")], "偽")
        add("A_LEFT_TRUE", [(parent, "真")], "真", left)
        add("A_RIGHT_TRUE", [(parent, "真")], "真", right)
    elif isinstance(node, FormulaOr):
        left, right = _truth_atom(node.left), _truth_atom(node.right)
        add("O_LEFT_TRUE", [(left, "真")], "真")
        add("O_RIGHT_TRUE", [(right, "真")], "真")
        add("O_FALSE", [(left, "偽"), (right, "偽")], "偽")
        add("O_LEFT_FALSE", [(parent, "偽")], "偽", left)
        add("O_RIGHT_FALSE", [(parent, "偽")], "偽", right)
    elif isinstance(node, FormulaImplies):
        left, right = _truth_atom(node.left), _truth_atom(node.right)
        add("I_TRUE_LEFT_FALSE", [(left, "偽")], "真")
        add("I_TRUE_RIGHT_TRUE", [(right, "真")], "真")
        add("I_FALSE", [(left, "真"), (right, "偽")], "偽")
        add("I_LEFT_TRUE", [(parent, "偽")], "真", left)
        add("I_RIGHT_FALSE", [(parent, "偽")], "偽", right)
        # JFLD facts are forward rules.  This is the bridge that makes an
        # asserted ``A -> B`` plus asserted ``A`` derive ``B``.
        add("MP", [(parent, "真"), (left, "真")], "真", right)
    elif isinstance(node, FormulaQuantifier):
        instances = [
            substitute(node.body, node.variable, constant) for constant in constants
        ]
        instance_atoms = [_truth_atom(instance) for instance in instances]
        if node.kind == "forall":
            for index, child in enumerate(instance_atoms):
                add(f"Q_TRUE_{index}", [(parent, "真")], "真", child)
                add(f"Q_FALSE_{index}", [(child, "偽")], "偽")
            if instance_atoms:
                add("Q_ALL_TRUE", [(child, "真") for child in instance_atoms], "真")
        else:
            for index, child in enumerate(instance_atoms):
                add(f"Q_TRUE_{index}", [(child, "真")], "真")
                add(f"Q_FALSE_{index}", [(parent, "偽")], "偽", child)
            if instance_atoms:
                add("Q_ALL_FALSE", [(child, "偽") for child in instance_atoms], "偽")
    return rules


def formulas_to_jir(
    fact_formulas: Sequence[Formula],
    hypothesis: Formula,
) -> str:
    """Lower a JFLD formula set into a valid KOTOWAKE JIR document."""

    roots = tuple(fact_formulas) + (hypothesis,)
    nodes = _formula_node_map(roots)
    constants = collect_constants(roots)
    lines: list[str] = []
    for index, formula in enumerate(fact_formulas, start=1):
        lines.append(f"事実 F{index}: {_truth_atom(formula)} = 真")
    for formula in sorted(nodes.values(), key=canonical_formula):
        lines.extend(_definition_rules(formula, constants))
    lines.append(f"質問 Q1: {_truth_atom(hypothesis)} = ?")
    return "\n".join(lines)


def _proof_values(proofs: Sequence[str], query_atom: str, label: str) -> tuple[TraceRecord, ...]:
    value = _LABEL_TO_TRUTH[label]
    records: list[TraceRecord] = []
    for raw_step in proofs:
        for step_text in str(raw_step).split(";"):
            step_text = step_text.strip()
            if not step_text:
                continue
            match = _STEP_RE.match(step_text)
            if match is None:
                records.append(
                    TraceRecord(
                        kind="jfld_proof_step",
                        atom=query_atom,
                        value="",
                        message=step_text,
                        source_kind="JFLD",
                    )
                )
                continue
            left, right = match.groups()
            target = right.split(":", 1)[0].strip()
            references = tuple(
                (ref.strip(), "")
                for ref in re.split(r"\s*&\s*", left)
                if ref.strip()
            )
            final = target.lower() == "hypothesis"
            records.append(
                TraceRecord(
                    kind="jfld_proof_step",
                    atom=query_atom if final else target,
                    value=value if final else "",
                    message=step_text,
                    source_id=target,
                    source_kind="JFLD",
                    used=references,
                )
            )
    if not records and label != "UNKNOWN":
        records.append(
            TraceRecord(
                kind="jfld_proof_label",
                atom=query_atom,
                value=value,
                message=f"JFLDラベル: {label}",
                source_id="hypothesis",
                source_kind="JFLD",
            )
        )
    return tuple(records)


def _sequence(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value)


def _natural_input(row: Mapping[str, Any]) -> str:
    facts = repair_text_encoding(str(row.get("facts", "")))
    hypothesis = repair_text_encoding(str(row.get("hypothesis", "")))
    return f"{facts}\n仮説: {hypothesis}".strip()


@dataclass(frozen=True)
class JFLDExample:
    """One adapted JFLD row with both source and KOTOWAKE evidence."""

    example_id: str
    dataset: str
    dataset_revision: str
    config: str
    source_split: str
    row_index: int
    input: str
    hypothesis: str
    facts: str
    fact_formula_ids: tuple[str, ...]
    fact_formulas: tuple[Formula, ...]
    hypothesis_formula: Formula
    label: str
    proofs: tuple[str, ...]
    source_trace: tuple[TraceRecord, ...]
    v2_example: V2Example
    conversion_issues: tuple[str, ...] = ()

    @property
    def target_jir(self) -> str:
        return self.v2_example.target_jir

    @property
    def target_ast(self) -> AstDocument:
        return self.v2_example.target_ast

    @property
    def query_atom(self) -> str:
        if self.v2_example.logic_result.queries:
            return str(self.v2_example.logic_result.queries[0].get("atom", ""))
        return _truth_atom(self.hypothesis_formula)

    @property
    def gold_logic_result(self) -> LogicResultRecord:
        return LogicResultRecord(
            (
                {
                    "query_id": "Q1",
                    "atom": self.query_atom,
                    "value": _LABEL_TO_TRUTH[self.label],
                },
            )
        )

    @property
    def ast_family_id(self) -> str:
        return structural_signature((*self.fact_formulas, self.hypothesis_formula))

    @property
    def predicate_signature(self) -> str:
        predicates = sorted(
            {
                node.predicate
                for formula in (*self.fact_formulas, self.hypothesis_formula)
                for node in iter_subformulas(formula)
                if isinstance(node, FormulaAtom)
            }
        )
        digest = hashlib.sha256("|".join(predicates).encode("utf-8")).hexdigest()
        return f"pred-{digest[:16]}"

    def to_jsonable(self) -> dict[str, Any]:
        payload = self.v2_example.to_jsonable()
        payload["trace"] = [record.to_jsonable() for record in self.v2_example.trace]
        payload["source_trace"] = [record.to_jsonable() for record in self.source_trace]
        payload["gold_logic_result"] = self.gold_logic_result.to_jsonable()
        payload["gold_label"] = self.label
        payload["fld"] = {
            "dataset": self.dataset,
            "dataset_revision": self.dataset_revision,
            "config": self.config,
            "source_split": self.source_split,
            "row_index": self.row_index,
            "facts": self.facts,
            "hypothesis": self.hypothesis,
            "fact_formulas": [canonical_formula(f) for f in self.fact_formulas],
            "fact_formula_texts": [
                # The formula parser's readable form is sufficient to rebuild
                # a scoring artifact without retaining the original parquet
                # row object.
                _render_source_formula(f) for f in self.fact_formulas
            ],
            "hypothesis_formula": canonical_formula(self.hypothesis_formula),
            "hypothesis_formula_text": _render_source_formula(self.hypothesis_formula),
            "proofs": list(self.proofs),
            "conversion_issues": list(self.conversion_issues),
            "ast_family_id": self.ast_family_id,
            "predicate_signature": self.predicate_signature,
        }
        return payload

    @classmethod
    def from_jsonable(cls, obj: Mapping[str, Any]) -> "JFLDExample":
        v2 = V2Example.from_jsonable(dict(obj))
        metadata = dict(obj.get("fld", {}))
        source_trace = trace_records_from_jsonable(obj.get("source_trace", []))
        gold_label = normalize_jfld_label(obj.get("gold_label", "UNKNOWN"))
        fact_formula_texts = tuple(
            str(x) for x in metadata.get("fact_formula_texts", [])
        )
        hypothesis_formula_text = str(
            metadata.get("hypothesis_formula_text", "{JFLD}{a}")
        )
        fact_formulas = tuple(parse_formula(text) for text in fact_formula_texts)
        hypothesis_formula = parse_formula(hypothesis_formula_text)
        return cls(
            example_id=v2.example_id,
            dataset=str(metadata.get("dataset", JFLD_DATASET)),
            dataset_revision=str(metadata.get("dataset_revision", "")),
            config=str(metadata.get("config", "")),
            source_split=str(metadata.get("source_split", "")),
            row_index=int(metadata.get("row_index", 0)),
            input=v2.input,
            hypothesis=str(metadata.get("hypothesis", "")),
            facts=str(metadata.get("facts", "")),
            fact_formula_ids=tuple(formula_id(formula) for formula in fact_formulas),
            fact_formulas=fact_formulas,
            hypothesis_formula=hypothesis_formula,
            label=gold_label,
            proofs=tuple(str(x) for x in metadata.get("proofs", [])),
            source_trace=source_trace,
            v2_example=v2,
            conversion_issues=tuple(str(x) for x in metadata.get("conversion_issues", [])),
        )

def _render_source_formula(formula: Formula) -> str:
    """Local import-free readable serialization used by adapted JSONL."""

    from .formula import render_formula

    return render_formula(formula)


def adapt_jfld_row(
    row: Mapping[str, Any],
    *,
    config: str,
    split: str,
    row_index: int,
    dataset_revision: str,
    dataset: str = JFLD_DATASET,
) -> JFLDExample:
    """Convert one row from the HF JFLD schema.

    The function is pure and network-free.  Callers are responsible for
    obtaining rows from a manifest-pinned file.
    """

    fact_pairs = split_formula_facts(row.get("facts_formula", ""))
    if not fact_pairs:
        raise JFLDAdapterError("JFLD row has no facts_formula")
    fact_formulas = tuple(parse_formula(formula) for _fact_id, formula in fact_pairs)
    hypothesis_formula_text = repair_text_encoding(str(row.get("hypothesis_formula", ""))).strip()
    if not hypothesis_formula_text:
        raise JFLDAdapterError("JFLD row has no hypothesis_formula")
    hypothesis_formula = parse_formula(hypothesis_formula_text)
    label = normalize_jfld_label(row.get("world_assump_label") or row.get("proof_label"))
    proofs = _sequence(row.get("proofs_formula") or row.get("proofs"))
    example_id = stable_row_id(
        config=config,
        split=split,
        row_index=row_index,
        dataset_revision=dataset_revision,
        dataset=dataset,
    )
    target_jir = formulas_to_jir(fact_formulas, hypothesis_formula)
    v2 = V2Example.from_jir(
        example_id=example_id,
        input=_natural_input(row),
        target_jir=target_jir,
        answer="",
        metadata={
            "source_dataset": dataset,
            "source_revision": dataset_revision,
            "source_config": config,
            "source_split": split,
            "source_row_index": row_index,
            "jfld_label": label,
        },
    )
    expected_value = _LABEL_TO_TRUTH[label]
    actual_value = str(v2.logic_result.queries[0]["value"]) if v2.logic_result.queries else ""
    issues: list[str] = []
    if actual_value != expected_value:
        issues.append(f"converted_logic_label_mismatch:{actual_value or 'なし'}!={expected_value}")
    query_atom = str(v2.logic_result.queries[0]["atom"]) if v2.logic_result.queries else _truth_atom(hypothesis_formula)
    source_trace = _proof_values(proofs, query_atom, label)
    return JFLDExample(
        example_id=example_id,
        dataset=dataset,
        dataset_revision=dataset_revision,
        config=config,
        source_split=split,
        row_index=row_index,
        input=_natural_input(row),
        hypothesis=repair_text_encoding(str(row.get("hypothesis", ""))),
        facts=repair_text_encoding(str(row.get("facts", ""))),
        fact_formula_ids=tuple(formula_id(formula) for formula in fact_formulas),
        fact_formulas=fact_formulas,
        hypothesis_formula=hypothesis_formula,
        label=label,
        proofs=proofs,
        source_trace=source_trace,
        v2_example=v2,
        conversion_issues=tuple(issues),
    )


def load_adapted_jsonl(path: str) -> list[JFLDExample]:
    examples: list[JFLDExample] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                examples.append(JFLDExample.from_jsonable(json.loads(line)))
            except Exception as exc:
                raise ValueError(f"{path}:{line_no}: invalid adapted JFLD row: {exc}") from exc
    return examples


def dump_adapted_jsonl(examples: Iterable[JFLDExample], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_jsonable(), ensure_ascii=False, sort_keys=True) + "\n")


__all__ = [
    "JFLDAdapterError",
    "JFLD_DATASET",
    "JFLDExample",
    "JFLD_LABELS",
    "adapt_jfld_row",
    "dump_adapted_jsonl",
    "formulas_to_jir",
    "load_adapted_jsonl",
    "normalize_jfld_label",
    "split_formula_facts",
    "stable_row_id",
]
