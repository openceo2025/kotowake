# Corpus tier gate-order rebuild v4

This rebuild corrects the corpus gate order without changing or deleting the
historical source `data/corpus/judged.jsonl`.

## Result

| tier | before | after | delta |
|---|---:|---:|---:|
| train | 2,283 | 2,281 | -2 |
| dev_eval | 471 | 366 | -105 |
| quarantine | 669 | 776 | +107 |
| total | 3,423 | 3,423 | 0 |

The corrected order applies schema, provenance, mechanical, review,
duplicate, and leakage checks before assigning an eligible held-out tier.
It moved 103 mechanically or independently rejected dev rows and two
duplicate dev rows to quarantine.  Two duplicate train rows also moved to
quarantine.  No row was deleted and no split leak remained.

The 103 dev failures include overlapping mechanical reasons, so the counts
below are occurrences rather than distinct rows:

| reason family | occurrences |
|---|---:|
| negation introduced | 32 |
| question lost | 27 |
| assertion lost | 23 |
| inherited gold argument lost | 16 |
| modality changed | 13 |
| negation removed | 6 |
| entity preservation failure | 2 |
| number preservation failure | 1 |

The machine-readable, versioned rebuild report is
`data/corpus/judged_tierfix_v4.report.json`.  It records every moved candidate
ID, detailed failure keys, duplicate IDs, tier totals, and the zero-leak
result.  The generated tier file is
`data/corpus/judged_tierfix_v4.jsonl`; both files are derived artifacts and the
historical source remains untouched.

## Active exports

- Train base: `examples/v2_corpus_train_tierfix_v4.jsonl` (2,281 rows)
- Existing dev: `examples/v2_corpus_dev_tierfix_v4.jsonl` (366 rows)
- Independently approved thickening additions: 89 rows
- Active train: `examples/v2_corpus_train_v3.jsonl` (2,370 rows)

One previously accepted thickening candidate,
`cand-af32f96380053994`, was withdrawn rather than relying on a judge verdict
that had changed between review rounds.  The active train/dev exports have
zero overlap with the consumed Phase-A frozen boundary on candidate ID,
normalized input, semantic root, and canonical AST family.

## Reproducibility

Run the rebuild and export in WSL2.  Outputs are fresh-only and are never
silently overwritten.

```bash
.venv/bin/python scripts/corpus_rebuild_tiers.py \
  --records data/corpus/judged.jsonl \
  --output data/corpus/judged_tierfix_v4.jsonl \
  --report data/corpus/judged_tierfix_v4.report.json
```

The export evidence is in `docs/reports/v2-corpus-tierfix-v4-export.txt` and
the approved thickening merge evidence is in `docs/reports/merge-v3.txt`.
