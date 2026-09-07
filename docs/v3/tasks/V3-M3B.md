# V3-M3B Task Card — Typed Meaning-Candidate Primitives

Status: **DRAFT — BLOCKED; DO NOT IMPLEMENT**

Contract: [V3-M3-data-contract.md](V3-M3-data-contract.md), proposed
`v3-m3-data.1-draft`, plus
[../mathematical-core.md](../mathematical-core.md) sections 1-6, 9, 12/M3,
and 13.

Accepted M2 commit: **UNSET**

Accepted M3-A contract commit: **UNSET**

Implementation start commit: **runtime value — capture `git rev-parse HEAD`
immediately before the first allowed edit and record it in the result; do not
edit this card during implementation**

Designated implementer after opening: **Claude Code, Opus 5**

Completion reviewer: a separate Sol/high task that did not implement this unit.

This card prepares only M3-B. M3-C candidate generation and M3-D ranking need
later cards and are not authorized here.

## 1. Entry gate

Do not change this card to `OPEN` and do not edit an implementation path until
all conditions are true:

1. `V3-M2.md` and `V3-M2-result.md` say `ACCEPTED` after a separate Sol/high
   review.
2. That review records whether TPR is eligible for later M3 candidate search.
3. The full M2 acceptance SHA replaces `Accepted M2 commit` above.
4. `V3-M3-data-contract.md` is changed from draft to a committed normative
   version without placeholders.
5. The separate Sol/high M2 review also records acceptance of the M3-A data
   contract and this M3-B task card; the authoring task cannot self-accept it.
   It records the decision in `docs/v3/tasks/V3-M3A-review.md`; that acceptance
   commit replaces `Accepted M3-A contract commit` above.
6. `AGENTS.md`, `docs/v3/README.md`, and `docs/v3/tasks.md` identify M3-B as
   the single OPEN implementation task.
7. The implementer captures the exact current `HEAD` before its first edit; it
   must contain conditions 1-6 and is later recorded in `V3-M3B-result.md`.

If any condition is false, Claude Code must return `blocked: M3 entry gate is
not open` without editing, generating data, running a long test suite, or
committing.

## 2. Objective

Implement immutable typed containers, fail-closed validation, canonical graph
identity, and canonical serialization for an already proposed N-best meaning
candidate set. This unit accepts no raw Japanese parser output other than the
literal `utterances` strings and declared source coordinates.

It does not tokenize Japanese, generate candidates, use a vector, call M1,
train a model, choose a clarification, or render an answer.

## 3. Strict write allowlist after OPEN

Only these paths may be created or edited:

```text
src/kotowake/v3/semantics/__init__.py
src/kotowake/v3/semantics/types.py
src/kotowake/v3/semantics/validation.py
src/kotowake/v3/semantics/serialization.py
tests/v3/test_m3b_types.py
tests/v3/test_m3b_validation.py
tests/v3/test_m3b_serialization.py
docs/v3/tasks/V3-M3B-result.md
```

Everything else is read-only. In particular, do not edit `AGENTS.md`, this
card, the data contract, mathematical-core.md, pyproject.toml, M0/M1/M2 source
or tests, any v2 path, `.claude/`, or any dataset/evaluation path.

## 4. Fixed public API

`src/kotowake/v3/semantics/__init__.py` exposes exactly:

```python
(
    "M3Error", "SourceSpanError", "MeaningValidationError",
    "CandidateSetError", "MeaningSerializationError", "DiagnosticCode",
    "MeaningElementKind", "BoundaryRoute", "ClarificationReason",
    "MeaningElementRef", "SourceSpan", "TruthIntent", "FillerIntent", "MeaningQuery",
    "MeaningGraph", "MeaningCandidate", "MeaningCandidateSet",
    "meaning_graph_key", "meaning_graph_sha256",
    "candidate_set_to_bytes", "candidate_set_from_bytes",
)
```

Ownership:

```text
types.py          exceptions, enum, SourceSpan, intents, graph, candidate values
validation.py     structural keys, graph SHA-256, set-level validation helpers
serialization.py  canonical JSON encoder and fail-closed decoder
```

`MeaningElementRef`, `SourceSpan`, `TruthIntent`, `FillerIntent`, `MeaningGraph`,
`MeaningCandidate`, and `MeaningCandidateSet` are
`@dataclass(frozen=True, slots=True)`. The exception classes, enums, and
`MeaningQuery` type alias are not dataclasses. Use the exact fields and
semantics in `V3-M3-data-contract.md`. No convenience coercion,
default diagnostic, silent sorting of invalid caller input, silent probability
normalization, or free-form metadata may be added.

`MeaningGraph` canonicalizes valid literal/equality tuple order. All other
ordered tuples must arrive in their required canonical order and fail if not.

## 5. Import boundary

The only V3 imports permitted are these existing M0 values:

```text
Atom, Binding, ConstantRef, Literal, Polarity, PredicateId, PredicateSignature,
RoleId, RoleSpec, SortId, SymbolId, TypedEquality, VarId, VariableRef
```

Import them directly from `kotowake.v3.core.types`. Passive Python package
initialization is tolerated, but M3 source must not directly import or use the
V3 core package root, M1 evidence/factors/inference/results/variables, M2
representation, v2, old vector code, NumPy, PyTorch, Transformers, fugashi, an
LLM, an API, or a model checkpoint.

## 6. Test-first sequence

1. Add public-surface, frozen/slotted, tuple, wrong-wrapper, and validation
   tests. Confirm they fail because `kotowake.v3.semantics` is absent.
2. Implement `types.py` only.
3. Add graph-key, variable accounting, probability, tie, span, and opaque-ID
   metamorphic tests. Implement `validation.py` only.
4. Add canonical bytes, duplicate-key, missing/extra-key, wrapper-tag,
   float-hex/overflow, round-trip, and malformed-input tests. Implement
   `serialization.py` only.
5. Run the three targeted files, then all `tests/v3`, then the official full
   WSL2 suite.
6. Inspect every changed path against the allowlist before writing the result.

Do not write implementation and tests in parallel agents. The implementer owns
one coherent diff; read-only review agents are allowed after the first green
targeted run.

## 7. Mandatory behaviors

Tests must prove at least:

- exact package `__all__`;
- wrong wrappers and lists in tuple fields fail closed;
- source coordinates use half-open Python code-point indexes and match the
  supplied utterance tuple;
- every graph element has at least one correctly targeted span and orphan or
  out-of-range element references fail closed;
- two graphs differing only in literal/equality enumeration compare equal;
- two atoms with subject/object or owner/owned fillers swapped compare unequal;
- positive and negative literals compare unequal;
- a possession-path fixture has literal `owns(owner=c0, owned=v0)`, local
  variable `v0`, and
  `FillerIntent(POSITIVE name_of(entity=v0, name=v1), target=v1)`;
  swapping either directed role pair changes the graph;
- a relative-clause fixture has literal `inspected(agent=c0, target=v0)`, local
  variable `v0`, and
  `FillerIntent(POSITIVE requires(subject=v0, action=v1), target=v1)`; swapping either
  directed role pair changes the graph;
- `FillerIntent.target` occurs exactly once in its literal atom and is excluded
  from unresolved reference variables;
- declared local join variables occur at least twice and are excluded from the
  canonical unresolved tuple; every other non-target graph variable appears
  exactly once in that tuple;
- conflicting `VarId`/`SymbolId` sorts or `PredicateId` signatures fail closed;
- positive and negative `TruthIntent` literals compare unequal;
- positive and negative `FillerIntent` literals compare unequal;
- unresolved references require the specified diagnostic;
- candidate probabilities are finite, non-positive, reject negative zero, and
  are normalized within absolute `1e-12` without coercion;
- an exact highest-probability tie yields `best_candidate is None`;
- structural route and clarification reasons obey the fixed precedence without
  a soft threshold and remain unchanged after serialization round-trip;
- duplicate graphs, wrong ordering, invalid `k`, empty candidates, bad spans,
  and inconsistent truncation diagnostics fail closed;
- serialization is byte-deterministic, rejects duplicate/missing/extra JSON
  keys and extreme float overflow, and round-trips byte-identically;
- `meaning_graph_sha256` excludes probability, spans, and diagnostics;
- a bijective opaque-ID rename preserves all structural assertions after the
  same rename is applied to the expected value;
- source inspection confirms the import boundary and contains no Japanese
  vocabulary table or expected-output shortcut.

Use synthetic opaque IDs in tests. Japanese parser examples belong to M3-C,
not this unit.

## 8. Commands after OPEN

From PowerShell in `C:\dev\kotowake`:

```powershell
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python -m pytest -q tests/v3/test_m3b_types.py tests/v3/test_m3b_validation.py tests/v3/test_m3b_serialization.py
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python -m pytest -q tests/v3
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\test-all-wsl.ps1
git diff --check
git diff --name-only
```

Because this checkout may appear under a different Windows SID, use a
command-local `git -c safe.directory=C:/dev/kotowake ...` if Git reports
`dubious ownership`. Do not modify global Git configuration as part of M3.

## 9. Acceptance criteria

1. Every mandatory behavior has a direct offline regression test.
2. Targeted, V3, and full suites exit zero.
3. `git diff --check` passes.
4. Every changed file is in the eight-path allowlist.
5. No protected artifact is read and no runtime dependency is added.
6. The complete diff receives a separate read-only review.
7. The result report says only `READY_FOR_INDEPENDENT_REVIEW` or `BLOCKED`.

## 10. Stop conditions

Stop without changing a contract if:

- the entry gate remains closed;
- any required behavior admits two semantic interpretations;
- a new type, field, enum, tolerance, normalization, threshold, or dependency
  appears necessary;
- an M0 type cannot express a fixed M3-B value;
- implementation appears to need M1, M2, v2, Japanese parser, dataset, or
  protected evaluation access;
- a test expectation must change after observing code;
- source order changes graph meaning where the contract says it must not, or a
  directed role/path becomes commutative;
- two repair attempts fail for the same cause.

## 11. Completion report

`V3-M3B-result.md` must state task/card versions, base and implementation SHA,
changed files, targeted/V3/full test counts, diff and allowlist checks,
protected-access/dependency/contract flags, review findings, stop conditions,
and limitations. M3-B proves only a typed container boundary. It proves no
Japanese understanding, candidate reachability, probability calibration,
truth inference, dialogue quality, or product readiness.

## 12. Ready-to-send Opus 5 prompt

Do **not** send this prompt until this card says `OPEN` and contains the M2
acceptance SHA.

```text
Read AGENTS.md, docs/v3/README.md, docs/v3/mathematical-core.md sections 1-6,
9, 12/M3 and 13, docs/v3/low-effort-playbook.md,
docs/v3/tasks/V3-M3-data-contract.md, and docs/v3/tasks/V3-M3B.md completely.

If V3-M3B.md is not OPEN or either Accepted M2 commit or Accepted M3-A contract
commit is unset, stop immediately and report the closed entry gate without
editing anything. Otherwise capture `git rev-parse HEAD` before the first edit
for the result report.

Implement only the M3-B typed meaning-candidate primitives using
Claude Code Opus 5. Treat the eight paths in the card as a strict write
allowlist. Add failing contract tests first. Do not implement Japanese parsing,
candidate generation, TPR/VSA, factor inference, ranking, training,
clarification policy, answers, UI, or any v2 adapter. Do not alter mathematics,
types, fields, enums, tolerances, expected values, dependencies, or protected
data. At any ambiguity or stop condition, stop and ask one precise contract
question.

Run the targeted tests, all tests/v3, the official full WSL2 suite,
git diff --check, and an exact allowlist check. Inspect the full diff. Commit
only if every gate passes, then write the result document in a separate commit
that names the implementation SHA. End at READY_FOR_INDEPENDENT_REVIEW; do not
accept M3-B or begin M3-C.
```
