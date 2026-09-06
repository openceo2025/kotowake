# Low-effort Agent Playbook for KOTOWAKE V3

Status: active execution procedure (2026-09-06)

This playbook lets a lower-effort coding agent implement a closed task without
being asked to make architecture or mathematical decisions.

## 1. Model selection

Use this routing by default:

| Situation | Model and effort |
|---|---|
| Define or change mathematics, types, factor semantics, thresholds | Sol/high |
| Implement an accepted task card | Terra/medium |
| Implement finite solver numerics or Japanese boundary | Terra/high |
| Implement the same fixed task when only Sol is available | Sol/medium |
| Add exact fixtures, serializers, reports, or mechanical tests | Luna/medium |
| Correct formatting or links without semantic changes | Luna/low |
| Independently accept a milestone | separate Sol/high task |

Increasing Luna to high does not grant authority to alter the contract. Sol/low
is also not authorized for semantic design.

## 2. Read only what is needed

Before editing, read in this order:

1. `AGENTS.md` active V3 directive and safety rules;
2. `docs/v3/README.md`;
3. the mathematical-contract sections named by the task card;
4. the single active task card;
5. only the source and tests within its allowed paths.

Old v2 roadmaps are evidence and history. They do not define V3 behavior.

## 3. Start-of-task procedure

1. Run `git status --short --branch` and `git log -1 --oneline`.
2. If unrelated changes exist, preserve them and do not stage them.
3. Restate the active task, allowed paths, fixed expected behavior, and stop
   conditions in the working note.
4. Add the smallest failing contract test before implementation.
5. Implement only enough to satisfy the fixed test and contract.

One task card equals one implementation unit. Do not begin the next milestone
in the same turn.

## 4. Forbidden inference by the coding agent

The implementation agent must not decide:

- whether a category relation is equality, inclusion, or membership;
- whether an object is an entity, concept, name, value, or proposition;
- what unknown, contradiction, negation, or fuzzy membership means;
- whether role binding, a path, an implication, or a scope is commutative;
- how probability and evidence should be normalized or combined;
- which confidence threshold is safe;
- whether a failed expected value should be changed;
- whether a milestone result is sufficient for product release.

Those decisions require an explicit contract revision by Sol/high.

## 5. Implementation discipline

- Prefer frozen dataclasses, enums, pure functions, and explicit exceptions.
- Fail closed on invalid type, shape, normalization, or provenance.
- Do not infer semantics from identifier spelling.
- Do not add convenience coercions unless the task card names them.
- Do not add a dependency when the task requires the standard library.
- Do not edit an old converter or dictionary to satisfy a V3 fixture.
- Do not read protected evaluation data to diagnose a result.
- Do not reduce a typed graph to a bag of words.
- Do not return an answer without a Trace route.
- Never weaken or delete a contract test to make the suite green.

## 6. Verification order

1. Run the task's targeted tests.
2. Run the complete suite using `scripts/test-all-wsl.ps1`.
3. Run `git diff --check`.
4. Run `git diff --name-only` and compare every path to the allowlist.
5. Inspect the complete diff, not only the test result.
6. Write the result report only from measured output.

Warnings do not fail the suite unless the task card says otherwise. A non-zero
exit code is a failure.

## 7. Stop and escalate

Stop immediately and return to Sol/high if any of these occurs:

1. the contract and existing behavior disagree;
2. two mathematically meaningful implementations remain;
3. a new type, operator, tolerance, normalization, or threshold is needed;
4. passing requires a test-expectation change;
5. V3 requires a v2 edit or protected-data read;
6. insertion order changes a semantic result;
7. the Trace cannot explain the result;
8. two repair attempts fail for the same reason.

Do not “make a reasonable choice” at an escalation point. A precise blocked
report is the correct output.

## 8. Result report template

```text
Task card:
Base commit:
Files changed:
Contract clauses implemented:
Targeted tests:
Full WSL2 tests:
git diff --check:
Allowlist check:
Protected artifacts accessed: no
Contract changed: no
Stop condition reached: no | yes, with reason
Known limitations:
Status: ready for independent review | blocked
Commit SHA: not committed | <sha>
```

Do not write “complete,” “accepted,” “production-ready,” or “general Japanese
accuracy” unless the task card explicitly assigns that decision to this task.

## 9. Ready-to-send implementation prompt

```text
Implement exactly the currently OPEN KOTOWAKE V3 task card.

Read AGENTS.md, docs/v3/README.md, the contract sections referenced by the
card, docs/v3/low-effort-playbook.md, and the card itself. Treat the card's
allowed paths as a strict write allowlist. Add contract tests first. Do not
change mathematics, expected meanings, tolerances, dependencies, v2 code, or
evaluation artifacts. Run the targeted tests, the official full WSL2 suite,
git diff --check, and an allowlist check. If any stop condition occurs, stop
and report the smallest precise contract question. End with the prescribed
result report and say only ready for independent review, not accepted.
```

## 10. Current handoff

V3-M1 is accepted. **V3-M2 is the only open implementation task**:
[V3-M2.md](tasks/V3-M2.md). A Terra/medium implementation agent must read its
fixed API, scalar budget, deterministic token-code formulas, synthetic corpus,
hard gates, and write allowlist before touching code. It may not choose an arm,
change an expected result, or begin M3. Luna/medium is limited to an explicitly
assigned mechanical subtask; it is not the sole M2 implementer or reviewer.

M2 is a synthetic representation measurement, not vector code for Japanese
parsing. It must not import v2/vector/JIR code, access evaluation artifacts, or
make vector scores decide truth, probability, evidence, a factor, type validity,
a clarification, or an answer.

The M1 decisions remain fixed for all later work:

```text
table axis order
dependence-group combination
MAP tie handling
entropy base
margin definition
meaning of B
meaning of no consistent assignment
state-space fallback
Trace contents
```

Those decisions are already fixed in the card. In particular:

```text
last scope variable changes fastest
duplicate dependence groups are rejected
tied MAP has map_value=None
entropy uses natural-log nats
B is a valid contradiction state
all-zero-weight graphs raise NoConsistentAssignment
there is no approximate fallback
```

If a later implementation requires a different behavior, stop under section 7.
Do not modify the task card or mathematical contract.
