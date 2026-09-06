# V3-M1 Result — Finite-Domain Exact Factor Solver

Status: ready for independent review

Task card: [V3-M1.md](V3-M1.md)

Accepted M0 code base: `651a30233cc0bde104583ba0ae76671ecd1fb01d`
Implementation start commit: `2219a33d3c609fedd37c61d980946337d6a1bc7e`

## Delivered scope

Implemented the M1 finite-table solver in the V3 namespace only:

- immutable `ValueVar` and fixed-domain `EvidenceVar`;
- locally validated row-major `TableFactor`;
- graph-level validation for IDs, evidence atoms, dependence groups, scope
  registration, and table shape;
- complete finite enumeration with explicit state limits and stable log-sum-exp;
- `TruthQuery`, `ValueQuery`, posterior, ambiguity, entropy, and margin;
- aggregate trace with factor provenance and value-level marginal
  contributions;
- explicit separation between evidence contradiction `B` and a genuinely
  unsatisfiable graph;
- the exact public API exported from `kotowake.v3.core`.

The M1 tests cover the fixed dog-name and two-candidate scenarios, four-state
contradiction, hard unsatisfiability, 100-factor underflow resistance,
row-major lookup, zero-arity factors, state-limit rejection before
enumeration, input-order invariance, dependence-group rejection, opaque-ID
rename invariance, Trace completeness, and validation failures.

## Measured verification

```text
V3 targeted tests              184 passed
V3 core compileall             passed
full WSL2 suite                1779 passed, 2 known SWIG deprecation warnings
git diff --check               passed
allowlist check                passed; only M1 allowed paths changed
protected artifacts accessed   no
runtime dependencies added     no
```

## Contract clauses implemented

- `v3-math-core.2` sections 3 and 7-12;
- `V3-M1.md` public API, local and graph validation, and exact inference
  algorithm;
- fixed M1 properties for ties, `B`, unsatisfiability, state-space overflow,
  row-major tables, provenance Trace, and opaque identifiers.

## Known limitations

M1 uses exhaustive finite enumeration. It does not parse Japanese, compile
rules, choose clarification thresholds, serialize results, adapt v2, render
answers, or establish product or general-language quality. It does not perform
approximate inference or source-level evidence-fusion compilation.

## Implementation report

Files changed: M1 task-card allowlist only.

Contract changed: no.

Stop condition reached: no.
Implementation commit SHA: `a1f61ee`.
