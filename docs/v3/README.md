# KOTOWAKE V3 — Start Here

Status: active development directive (2026-09-06)

KOTOWAKE V3 is a typed probabilistic semantic-equation solver. It keeps the
inspectable JIR/AST/Trace discipline of v2, but rebuilds the mathematical core
before attempting broader Japanese conversation.

```text
Japanese utterances
  -> N-best typed meaning graphs
  -> validated factors over typed variables
  -> exact marginal inference
  -> answer, contradiction, or clarification request
  -> factor-grounded Trace and Japanese response
```

V3 is not a fluent-chat rewrite and it is not an attempt to make one embedding
perform parsing, truth evaluation, and inference at once.

## 1. Relationship to v2

The v2 code and local chat remain an immutable comparison baseline at commit
`b641a539882f7ecb8d99cad09ac5d0cadbd6db22`. Do not delete or silently modify
them while implementing V3.

V3 is developed in a parallel namespace:

```text
src/kotowake/v3/
tests/v3/
docs/v3/
```

Reusable v2 assets may be connected later through explicit adapters:

- JIR/AST parser and validator
- exact symbolic checker/prover
- Trace schema and deterministic renderer
- evaluation custody, hash, split, and receipt mechanisms
- the local chat UI shell

The large rule converter, the old VSA, and the old sequence-to-sequence model
are comparison baselines, not V3 dependencies.

## 2. Authoritative documents

For V3 work, use this order of precedence:

1. `AGENTS.md` safety, data-custody, and active V3 directive
2. [mathematical-core.md](mathematical-core.md)
3. [tasks.md](tasks.md)
4. the active task card under [tasks/](tasks/)
5. [low-effort-playbook.md](low-effort-playbook.md)
6. existing v2 documents, as history and comparison evidence only

If two documents disagree, stop. Do not choose the interpretation that makes a
test pass. Record the conflict and return it for a Sol/high contract decision.

## 3. Current status

[V3-M0](tasks/V3-M0.md), typed semantic objects and four-state evidence, is
accepted after independent review. Its measured result is
[V3-M0-result.md](tasks/V3-M0-result.md).

[V3-M1](tasks/V3-M1.md) is **ACCEPTED** after independent review. Its measured
result is [V3-M1-result.md](tasks/V3-M1-result.md): a standard-library finite
factor solver, posterior, and aggregate inference Trace. This bounded result
does not expand V3 into Japanese parsing, rule compilation, vector learning,
dialogue UI, approximate inference, or model training.

[V3-M2](tasks/V3-M2.md) is **OPEN**. It is a fixed, standard-library-only
role-binding experiment: an exact tensor-product reference and a phase-VSA
comparison baseline receive the same opaque typed synthetic atoms, scalar
budget, seeds, candidate pools, and hard gates. It does not parse Japanese,
learn, infer truth, or modify M1. Passing M2 can only make it ready for a
separate Sol/high review; it cannot authorize M3.

## 4. Non-negotiable boundaries

- A surface string such as `犬` is an observation label, not a logical identity.
- Concept inclusion is not equality: `Dog` is included in `Mammal`; it is not
  identical to `Mammal`.
- Equality is legal only between terms of the same declared sort.
- Role binding has direction. Swapping subject and object changes meaning.
- Only the enumeration order of already role-bound siblings is commutative.
- Negation swaps positive and negative evidence; it is not vector negation.
- Unknown and contradiction are different states.
- A query is answered by a marginal distribution, not by maximizing the number
  of propositions called true.
- Every answer or clarification must identify the factors that support it.
- V3 must not read frozen, blind, internal, or consumed evaluation gold.

## 5. Model routing

Use the smallest model that is authorized to make the required decision:

| Work | Default | May change the contract? |
|---|---|---:|
| Mathematical definitions and milestone acceptance | `gpt-5.6-sol`, high | yes |
| Fixed-contract implementation | `gpt-5.6-terra`, medium | no |
| Solver numerical work or Japanese boundary work | `gpt-5.6-terra`, high | no |
| Serializers, fixtures, reports, exact mechanical edits | `gpt-5.6-luna`, medium | no |
| Independent contract review | separate `gpt-5.6-sol`, high | review only |

If only Sol is available, use Sol/medium for fixed-card implementation. Do not
use Sol/low or Luna as the sole designer or approver of milestone semantics.

## 6. Official environment

The checkout is shared with Windows, but Python execution is owned by WSL2.

From PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\test-all-wsl.ps1
```

Targeted V3 tests:

```powershell
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python -m pytest -q tests/v3
```

Never install missing ML dependencies into Windows Python to repair a V3 test
run.

## 7. Completion reporting

Every implementation report must state:

```text
task card
files changed
contract clauses implemented
targeted test result
full test result
git diff --check result
known limitations
whether any stop condition was reached
commit SHA, if committed
```

Passing tests is necessary but does not authorize changing a mathematical
contract, opening a later milestone, or claiming general Japanese competence.
