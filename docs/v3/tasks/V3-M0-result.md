# V3-M0 Result — Typed Meaning and Evidence

Status: ACCEPTED (independent review, 2026-09-05)

Base documentation commit: `a1b778f330f31a721d60d980965043717d8f5816`

## Delivered scope

The implementation adds only the V3 namespace and its dedicated tests:

```text
src/kotowake/v3/__init__.py
src/kotowake/v3/core/__init__.py
src/kotowake/v3/core/types.py
src/kotowake/v3/core/evidence.py
src/kotowake/v3/core/factors.py
tests/v3/
```

Implemented contract clauses:

- opaque, immutable IDs for sorts, symbols, variables, roles, predicates,
  factors, and sources;
- immutable typed terms, role specifications, predicate signatures, bindings,
  canonical atoms, literals, and same-sort equality;
- fail-closed validation for malformed IDs, roles, bindings, and sort errors;
- four deterministic evidence states `N/T/F/B`, double-negation, and
  coordinate-wise join;
- normalized four-state `Belief4`, including exact negation and derived support
  values;
- immutable factor provenance metadata with explicit dependence group.

## Measured verification

```text
V3 targeted tests              139 passed
V3 module compileall           passed
full WSL2 suite                1734 passed, 2 known SWIG deprecation warnings
git diff --check               passed
forbidden source scan          no references found
protected artifacts accessed   no
runtime dependencies added     no
```

The tests cover all M0 mandatory cases: four-by-four evidence join, double
negation, join laws, `Belief4` construction and rejection, canonical role
ordering, subject/target swap distinction, required/optional role validation,
same-sort equality, opaque-ID separation, external display-label invariance,
factor provenance validation, and importability.

## Deliberate exclusions

M0 does not implement a factor table, solver, posterior, confidence threshold,
Japanese parser, vector representation, dialogue integration, model training,
or product/UI change. It does not modify v2 code or evaluation artifacts.

## Independent review

REVIEW PASS on 2026-09-05. The independent review covered the implementation
against `docs/v3/mathematical-core.md` sections 2-7 and the M0 invariants,
including opaque-ID separation, canonical role binding without loss of role
direction, four-state evidence, `Belief4` normalization and negation, and
`FactorOrigin` provenance validation.

The reviewer also confirmed the allowed-path boundary and reran verification:
V3 targeted tests `139 passed`, full WSL2 suite `1734 passed` with 2 known
SWIG deprecation warnings, and `git diff --check` passed. M1 is ready to plan;
it is not opened by this acceptance record.
