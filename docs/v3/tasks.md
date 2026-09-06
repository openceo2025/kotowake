# KOTOWAKE V3 Implementation Roadmap

Status: active task board (2026-09-06)

This roadmap implements [mathematical-core.md](mathematical-core.md). It does
not authorize skipping a milestone merely because a later component is easy to
prototype.

## 1. Gate rule

Only one milestone is open at a time. A milestone opens only after:

1. its predecessor's targeted and full tests pass;
2. `git diff --check` passes;
3. its fixed mathematical invariants pass;
4. a separate review confirms that no contract semantics were changed;
5. the result is committed without unrelated files.

Passing a synthetic milestone is bounded evidence, not general Japanese
accuracy and not production authorization.

## 2. Status

| Milestone | Purpose | Status | Default implementer |
|---|---|---|---|
| V3-M0 | typed meaning objects and four-state belief | **ACCEPTED** | Terra/medium or Sol/medium |
| V3-M1 | finite-domain exact factor solver | **ACCEPTED** | independent Sol/high review |
| V3-M2 | fixed role-binding representation comparison | **OPEN** | Terra/medium |
| V3-M3 | Japanese to N-best typed meaning graphs | queued | Terra/high |
| V3-M4 | dialogue state, reference, and clarification policy | queued | Terra/high |
| V3-M5 | v2 adapters and local chat UI integration | queued | Terra/medium |

Luna may perform explicitly bounded mechanical subtasks, but it does not open,
close, or reinterpret milestones.

## 3. V3-M0 — Typed semantic core

Active card: [tasks/V3-M0.md](tasks/V3-M0.md)

Deliverables:

- opaque typed identifiers and terms;
- typed predicate signatures and role bindings;
- canonical atoms and literals;
- same-sort equality validation;
- deterministic four-state evidence algebra;
- `Belief4` validation and negation;
- factor provenance metadata only.

No Japanese, vector operations, factor solving, UI, or neural dependency enters
M0.

## 4. V3-M1 — Exact finite-domain solver

Accepted card: [tasks/V3-M1.md](tasks/V3-M1.md)

Accepted after separate contract review. The measured result is
[V3-M1-result.md](tasks/V3-M1-result.md).

Delivered scope:

- distinct `ValueVar` and `EvidenceVar` domains;
- table factors stored as log potentials;
- stable exhaustive enumeration and marginalization;
- MAP, entropy, and margin reporting;
- explicit state-space limits;
- source- and factor-grounded inference Trace;
- deterministic dog-name and ambiguity scenarios.

M1 does not choose confidence thresholds and does not parse Japanese. It must
never silently fall back to approximate inference. It receives precompiled
finite tables; concept/rule compilation and source-level evidence fusion are
later tasks. A tied MAP has `map_value=None`, duplicate dependence groups fail
closed, and `B` remains distinct from an unsatisfiable graph.

## 5. V3-M2 — Role-binding experiment

Active card: [tasks/V3-M2.md](tasks/V3-M2.md)

M1 is accepted and the fixed M2 experiment contract is committed. M2 may now
be implemented only within that card's write allowlist and stop rules.

Compare its exact tensor-product reference and phase-VSA baseline on generated
role-binding tasks. The same typed atoms, seeds, train/eval splits, 4,096-real
scalar budget, and metrics are fixed. Measure permutation invariance, role-swap
separation, filler recovery, serialization, and reproducibility.

The implementation measures candidate-search representations only. A separate
Sol/high review may decide whether an eligible tensor representation can serve
later candidate search; M2 itself cannot select a winner or redefine truth,
equality, factor semantics, or Trace.

## 6. V3-M3 — Japanese semantic boundary

Entry condition: M2 representation decision accepted and an M3 data contract
committed.

Output only N-best values of:

```text
MeaningCandidate(
  graph,
  log_probability,
  source_spans,
  unresolved_variables,
  diagnostics,
)
```

All invalid candidates fail closed. High uncertainty or unresolved reference
produces a clarification route, not a direct answer. Oracle-at-k and
semantic-family-held-out gates precede ranker training.

## 7. V3-M4 — Dialogue and clarification

Entry condition: M3 has independently reviewed Japanese meaning candidates.

Planned work:

- append-only source-aware dialogue factors;
- ordered correction/retraction semantics;
- reference candidates across turns;
- value-of-information or entropy-based clarification proposals;
- explicit distinction between semantic ambiguity and world uncertainty.

Thresholds require a versioned policy and held-out calibration. They are not
part of the mathematical solver.

## 8. V3-M5 — Product adapter

Entry condition: M4 passes bounded conversation scenarios.

Connect V3 through adapters to the existing JIR/AST/Trace renderer and local
chat UI. The v2 route must remain selectable as a comparison baseline. Product
default changes, pilot claims, or blind evaluation require separate approval.

## 9. Global stop conditions

Stop the active task and escalate to a separate Sol/high contract review if:

- the contract and a test disagree;
- more than one mathematically meaningful implementation is possible;
- a new type, operator, normalization, threshold, or tolerance is needed;
- an expected result would need to change to make tests pass;
- a V3 task appears to require a v2 source edit;
- an evaluation, blind, internal, frozen, or consumed artifact would be read;
- identifier text, cosine similarity, or model output would become truth;
- factor insertion order changes a result;
- an answer path would omit the Trace;
- two repair attempts fail for the same reason.

An escalation is a successful fail-closed result, not a failed implementation.
