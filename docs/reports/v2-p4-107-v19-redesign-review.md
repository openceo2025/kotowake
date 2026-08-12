# P4-107 v19 redesign review

Date: 2026-08-11

This is an independent, no-write review of the proposed v19 role corpus after
the v18 selector failures.  It is not an M3 measurement and it does not open
the proposed holdout.

## Review method

`scripts/audit_role_corpus_v19_dry_run.py` obtains rows in memory and checks
the contracts independently of the generator's split/count helpers.  It
checks row and role balance, template frequency, root/AST/predicate overlap,
protected-artifact references, and typed-candidate reachability.  The script
does not read any existing evaluation artifact and does not write JSONL or
boundary files.

## Result

```text
status                         pass
rows                          490
split                         train 280 / candidate-dev 70 / tune 70 / holdout 70
role balance                  70 per role (7 roles)
max template fingerprint     9
root/AST/predicate overlap    0
protected-artifact reads      0
typed-candidate reachable     490/490
rows sha256                   sha256:70ab5b9faac2515faac5467c10287d04364802d4e9eb83ec2035ac09109d1ef6
```

The candidate-generation correction is an input-clause locality check: a
normalized predicate and proposed value must be visible in the same input
clause before a role relabel or injection candidate is emitted.  This blocks
reuse of an earlier-clause subject in a later conclusion.  The full offline
suite after the correction is `1532 passed`.

## Train/tune safety prerequisite

Without opening a holdout, the v18 train/tune diagnostic selected a
break-free threshold in all six arm/seed runs:

```text
A seed 0: 100.00%   seed 1: 100.00%   seed 2: 97.14%
B seed 0: 100.00%   seed 1: 100.00%   seed 2: 98.57%
```

Every run had `break=0`.  This is a prerequisite for a new M3 measurement,
not evidence that M3 has passed.  A new v19 holdout still requires explicit
approval, then must be materialized and consumed exactly once with a receipt.

The generator now defaults to a no-write dry-run.  Materialization is refused
unless both `--materialize` and `--approve-new-holdout` are supplied.
