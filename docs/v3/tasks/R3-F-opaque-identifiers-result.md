# R3-F one-shot run result

Date: 2026-09-27
Implementation commit: `a726e65` (`feat(v3): implement opaque identifier R3-F pilot`)
Status: **FAILED RUN / EXPERIMENT UNMEASURED**

## Outcome

The preregistered `run-1` did not complete. It trained all six RAW/OPAQUE seed jobs to the fixed 2,000 updates and saved all six checkpoints. During the first evaluation job (RAW, seed 0), it saved prediction artifacts for train (224 rows), dev_tune (224), and rename interventions (1,792), then stopped while beginning R2 document reconstruction:

```text
ModuleNotFoundError: No module named 'kotowake.v3.r3f.worlds'
elapsed_seconds: 133.780303254
```

The exception is recorded in the ignored local artifact `data/v3/r3f/run-1/failure.json`. The code imports `.worlds` from the R3-F package, but no `r3f/worlds.py` exists; the reusable implementation is under `r3e/worlds.py`. `_score_worlds` contains the same missing relative import and would also fail later.

## What is and is not established

Established from the run artifacts and independent read-only postmortem:

- All six training jobs completed 2,000 updates.
- All six checkpoint files exist and match the SHA-256 values recorded in `training-complete.json`.
- RAW seed 0 has saved prediction files for its three text-only datasets.
- The run stopped before document predictions, RAW seeds 1/2 evaluation, or any OPAQUE evaluation.
- No `evaluation.json`, per-arm summary, or final `summary.json` was produced.

Not established:

- No complete, auditable R3-F accuracy report or RAW-versus-OPAQUE comparison. The runner did compute per-file scores for RAW seed 0 in memory after saving each prediction file, but it failed before saving those scores; they are not a complete run result or gate outcome.
- No rename-invariance or tie-gate outcome.
- No R2 document-reconstruction result.
- No conclusion for or against the R3-F hypothesis.

Although RAW seed 0 prediction files were saved, the postmortem did not inspect or rescore their predictions. They are partial run evidence, not a completed evaluation. The final report/gates cannot be reconstructed by selectively reporting that subset.

## Custody and next decision

The failed `run-1`, its checkpoints, partial prediction files, `failure.json`, and the original source/review fingerprints are preserved unchanged. No training, inference, or retry was performed after the failure. The R3-F card now records `FAILED_ONE_SHOT`.

Do not delete or overwrite `run-1`, change its outputs, or rerun the same contract. A corrected implementation would be a new experiment version with a new corpus/run identity, fresh source review, and separate owner approval. R3-F remains **unmeasured**, not a positive or negative model result.

Pre-run validation for commit `a726e65`: 58 targeted tests passed; official WSL2 suite 2,434 passed with 2 third-party warnings; staged `git diff --check` passed. These validate implementation contracts, not R3-F model performance.
