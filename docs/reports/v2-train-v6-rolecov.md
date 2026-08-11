# Train v6 role-coverage package (2026-08-11)

## Materialized package

`examples/v2_corpus_train_v6_rolecov.jsonl` is a new package consisting of:

```text
train_v5                         2370 rows (read-only source)
reviewed role supplement            4 rows
total                             2374 rows
```

The corresponding hash-boundary manifest is
`docs/evaluation/v2-boundaries/train-active-v6-rolecov.boundary.json`.
Neither `train_v5` nor any evaluation set was overwritten.

Historical validation warnings in train_v5 are preserved as-is.  The four new
rows pass the strict parse/validation/logic gate before they enter this package.

## Diagnostic result

The role audit on `dev_v4` remains unchanged:

```text
default wrong comparable slots   32
train predicate absent           27 (84.4%)
```

This is expected: the four reviewed predicates (`適合`, `封印`, `寄託`, `移行`)
were deliberately new and do not occur in `dev_v4`.  The supplement therefore
improves train coverage without leaking into the existing held-out measurement.

## Next step

Author a separate, semantically held-out role probe using the same contract and
review gate.  Measure the typed candidate oracle on that probe first.  Only if
the candidate set demonstrates gain and no break should A/B training use
`train_v6_rolecov`; do not reinterpret the unchanged `dev_v4` score as a
regression or a gain.
