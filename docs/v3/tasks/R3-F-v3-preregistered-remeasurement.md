# R3-F v3 — registered technical remeasurement

Contract: `r3f-opaque-identifiers.3`  
Identity: `r3f-technical-remeasurement-1`  
Corpus/run: `data/v3/r3f/corpus-2/` / `data/v3/r3f/run-2/`  
Date: 2026-09-27

## Decision and purpose

This is a new, one-shot technical remeasurement of the unchanged narrow R3-F
hypothesis. The owner-authorized thread objective explicitly requests R3-F
implementation and experiment execution after the first attempt failed. The
failed `run-1` remains immutable; this is not a resume, retry, or rescoring of
that run. No claim from its partial predictions is used.

The question remains: under a fixed, known quoted-value grammar, can the same
small model learn `Name`/`Owns` relation and direction when quote contents are
made opaque and recovered by occurrence pointer? This is not a test of general
Japanese understanding. The intervention is the complete opaque-input package:
it removes quote bytes and shortens the input, so an outcome cannot isolate
lexical masking from sequence shortening.

The prior v2 design review approved the scientific contract. This version
changes only experiment identity/custody and the failed runtime imports. Seeds,
source examples, transformations, model, optimiser, number of updates, gold,
metrics, and thresholds below are unchanged from
[`R3-F-opaque-identifiers.md`](R3-F-opaque-identifiers.md). No threshold or
expected value may be selected from `run-1` partial outputs.

## Inputs and immutable identities

- Build `corpus-2` deterministically from authenticated R3-E `corpus-1` train
  and `dev_tune` (224 rows each) and the authenticated R2 `context_a` train / 
  `dev_tune` documents only (40 / 8).
- Include 1,792 rename interventions (224 source rows × 4 lengths × 2
  directions); preserve the source-row mapping and occurrence-based gold.
- Record contract, run identity, source artifact hashes, per-file byte lengths
  and SHA-256 in a new manifest. Do not modify R3-E, R2, or R3-F `corpus-1`.
- Refuse if either `corpus-2` or `run-2` already exists. There is no resume or
  automatic retry.
- Before CUDA/model import, authenticate the R3-E/R2 inputs, current source
  fingerprint, new corpus manifest, and a fresh independent
  `review-v3.json` bound to this contract, corpus and run identity.

## Fixed experiment

Use the v2 card's exact RAW/OPAQUE definitions and pipeline. Train both arms
from the same R3-E initial state per seed, on identical examples and batch
schedules, with seeds 0/1/2, 2,000 updates, batch size 16, float32, and no early
stopping, checkpoint selection, tuning, or fallback. Save all six checkpoints
before any evaluation. Keep gold out of forward inputs and save all predictions
before gold scoring. Evaluate train, dev_tune, all rename interventions, and
R2 `context_a` train/dev_tune documents only.

The former implementation failed because both document helpers imported the
nonexistent `r3f.worlds` module. This version must use the existing
`r3e.worlds` implementation at both `_reconstruct` and `_score_worlds` call
sites, with regression tests that execute both helpers. No other runtime error
may be presumed fixed merely from the earlier traceback.

## Frozen acceptance contract

OPAQUE must meet every gate on all three seeds:

| Measurement | Required |
|---|---:|
| Original train fact exact / unique | 224/224, ties 0 |
| Original dev_tune fact exact / unique | 224/224, ties 0 |
| Rename interventions exact / unique | 1,792/1,792; each of 8 conditions 224/224; ties 0 |
| R2 document exact | train 40/40 and dev_tune 8/8, including names, edges, and sources; fact ties 0 |
| Rename probability invariance | max absolute difference ≤ 1e-6, `rtol=0` |
| OPAQUE final-evaluation exact-logit ties | 0 across train, dev_tune, interventions, and document facts |
| Structural checks | candidate/occurrence alignment, opaque token invariance, reversible source spans all pass |

Report RAW exactly as measured; it is not required to fail. Report per-seed
values, ties, paired fix/break only where both predictions are unique, timing,
memory, checkpoint and prediction hashes, and all eight intervention
conditions. No significance test over repeated rows/seeds.

An OPAQUE pass supports only a local reader for this fixed grammar and
representation. It does not demonstrate new-template Japanese generalization,
dialogue competence, vector arithmetic as logic, or a general reasoning-model
advantage. Any gate failure is recorded and stops this contract.

## Run authorization and review

The user-provided active objective authorizes this separately identified
remeasurement. Before the one-shot run, an independent reviewer must approve
the final v3 source, tests, corpus manifest/data, and this preregistration; the
review record must bind their hashes and identify the reviewer/method. The
implementer cannot approve its own work. After approval, do not modify any
fingerprinted source or preregistration before execution. After the run, update
only result/task-status documents and commit intended paths explicitly.

Never inspect frozen, blind, internal, consumed dev_eval, or other protected
evaluation data. Never rerun R3-F `run-1`; never overwrite either prior F
artifact. Do not continue into a further F run if `run-2` fails.
