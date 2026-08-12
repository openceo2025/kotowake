"""Input-grounded structural JIR candidates for the bounded M4 track.

This module deliberately exposes only two structural operations:

* ``exception_priority``: an explicit exception marker can turn the later
  rule into an ``例外`` and add its priority over the ordinary rule.
* ``quantification``: an explicit ``全員/すべて/誰か/いずれか`` marker can
  turn a plain subject query into a typed quantified query.

The generator never reads gold data.  It starts with the rule-layer JIR and
uses only markers and atoms visible in the input.  Candidates are deterministic
and the rule-layer output is always first.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..jir.parser import parse_document


_EXCEPTION_MARKERS = ("ただし", "ただ", "例外として", "しかし", "一方で")
_QUANTIFIER_MARKERS: tuple[tuple[str, str], ...] = (
    ("全員", "全称"),
    ("すべて", "全称"),
    ("皆", "全称"),
    ("誰か", "存在"),
    ("いずれか", "存在"),
)
_RULE_LINE = re.compile(r"^(規則|例外)\s+(\S+)\s*:")
_QUERY_LINE = re.compile(r"^質問\s+(\S+)\s*:\s*(.+?)\s*=\s*\?$")


@dataclass(frozen=True)
class StructuralCandidate:
    jir: str
    operation: str
    detail: str = ""


@dataclass(frozen=True)
class StructuralCandidateSet:
    example_id: str
    sentence: str
    rule_jir: str
    candidates: tuple[StructuralCandidate, ...]

    @property
    def jirs(self) -> tuple[str, ...]:
        return tuple(item.jir for item in self.candidates)


def _exception_candidate(sentence: str, jir: str) -> StructuralCandidate | None:
    if not any(marker in sentence for marker in _EXCEPTION_MARKERS):
        return None
    document = parse_document(jir)
    if len(document.rules) < 2:
        return None
    ordinary = document.rules[0]
    exceptional = document.rules[-1]
    if exceptional.stmt_id == ordinary.stmt_id:
        return None
    lines = jir.splitlines()
    changed = False
    output: list[str] = []
    for line in lines:
        match = _RULE_LINE.match(line.strip())
        if match and match.group(2) == exceptional.stmt_id:
            line = line.replace("規則 ", "例外 ", 1)
            changed = True
        output.append(line)
    if not changed:
        return None
    if not any(line.startswith("優先:") and exceptional.stmt_id in line for line in output):
        insertion = len(output)
        for index, line in enumerate(output):
            if line.startswith("質問 ") or line.startswith("量化 "):
                insertion = index
                break
        output.insert(insertion, f"優先: {exceptional.stmt_id} > {ordinary.stmt_id}")
    patched = "\n".join(output)
    if patched == jir:
        return None
    return StructuralCandidate(
        patched,
        "exception_priority",
        f"{exceptional.stmt_id} exception over {ordinary.stmt_id}",
    )


def _quantification_candidate(sentence: str, jir: str) -> StructuralCandidate | None:
    quantifier = next(
        (quantifier for marker, quantifier in _QUANTIFIER_MARKERS if marker in sentence),
        None,
    )
    if quantifier is None:
        return None
    document = parse_document(jir)
    if not document.queries or document.quantified_queries:
        return None
    query = document.queries[0]
    args = list(query.atom.args)
    if not any(role == "主体" for role, _value in args):
        return None
    quantified_args = [
        (role, "?X" if role == "主体" else str(value)) for role, value in args
    ]
    atom_text = str(query.atom.__class__(query.atom.predicate, tuple(quantified_args), query.atom.modality))
    # ``str(Atom)`` emits a stable, parser-compatible role ordering.
    domain = "担当者" if "担当者" in sentence else "人"
    target_line = f"量化 {query.stmt_id}: {quantifier} ?X in {domain}: {atom_text} = 真"
    lines = jir.splitlines()
    replaced = False
    output: list[str] = []
    for line in lines:
        if line.strip().startswith(f"質問 {query.stmt_id}:"):
            output.append(target_line)
            replaced = True
        else:
            output.append(line)
    if not replaced:
        return None
    patched = "\n".join(output)
    if patched == jir:
        return None
    return StructuralCandidate(patched, "quantification", f"{quantifier} {domain}")


def generate_structural_candidates(
    example_id: str,
    sentence: str,
    rule_jir: str,
    *,
    max_candidates: int = 64,
) -> StructuralCandidateSet:
    """Generate bounded, input-grounded structural candidates.

    The first candidate is always the rule-layer output.  Invalid candidates
    are discarded immediately; a malformed candidate must never reach a
    scorer or the symbolic core.
    """

    candidates = [StructuralCandidate(rule_jir, "rule")]
    seen = {rule_jir}
    for candidate_factory in (_exception_candidate, _quantification_candidate):
        if len(candidates) >= max_candidates:
            break
        try:
            candidate = candidate_factory(sentence, rule_jir)
            if candidate is None or candidate.jir in seen:
                continue
            parse_document(candidate.jir)
        except Exception:
            continue
        candidates.append(candidate)
        seen.add(candidate.jir)
    return StructuralCandidateSet(example_id, sentence, rule_jir, tuple(candidates))
