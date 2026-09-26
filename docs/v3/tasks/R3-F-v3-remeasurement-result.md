# R3-F v3 — one-shot technical remeasurement result

Date: 2026-09-27
Contract: r3f-opaque-identifiers.3
Identity: r3f-technical-remeasurement-1
Corpus/run: corpus-2 / run-2
Status: **PASS; independent read-only result audit approved**

## Decision and scope

The original v2 run-1 remains a preserved infrastructure failure: the missing
world-helper import stopped evaluation before a complete result existed. This
v3 measurement used a new identity and separate run directory; it did not
resume, rescore, overwrite, or use partial run-1 predictions.

The registered question was narrow: under the fixed quoted-value grammar, can
the small model classify Name/Owns and argument direction when quoted values
are opaque, then restore values through occurrence pointers? This is not a
test of general Japanese understanding, new-template generalization, dialogue,
vector arithmetic as logic, or a general reasoning-model advantage. OPAQUE
changes both quoted content and input length/positions, so this result cannot
isolate which part of that package causes the difference.

## Acceptance result

Each cell below is exact unique top-1 / total; all listed prediction sets had
zero exact-logit ties.

| Arm / seed | Train facts | dev_tune facts | Rename interventions | R2 train documents | R2 dev_tune documents |
|---|---:|---:|---:|---:|---:|
| RAW 0 | 224/224 | 224/224 | 672/1792 | 0/40 | 0/8 |
| RAW 1 | 224/224 | 224/224 | 896/1792 | 0/40 | 0/8 |
| RAW 2 | 224/224 | 224/224 | 896/1792 | 0/40 | 0/8 |
| OPAQUE 0 | 224/224 | 224/224 | 1792/1792 | 40/40 | 8/8 |
| OPAQUE 1 | 224/224 | 224/224 | 1792/1792 | 40/40 | 8/8 |
| OPAQUE 2 | 224/224 | 224/224 | 1792/1792 | 40/40 | 8/8 |

OPAQUE passed every preregistered gate on all three seeds: original train and
dev_tune facts, every rename condition, exact R2 document reconstruction with
names/edges/sources, rename invariance, zero ties, and structural occurrence
alignment/reversibility. Each document contains 11 facts; the document totals
were 440 train facts and 88 dev_tune facts. RAW is reported as measured and is
not required to fail; it passed original single-fact train/dev but failed
document reconstruction and rename interventions.

### Eight rename conditions

Each condition contains 224 rows. There were zero ties in every cell.

| Condition | RAW seed 0 | RAW seed 1 | RAW seed 2 | OPAQUE seed 0 | OPAQUE seed 1 | OPAQUE seed 2 |
|---|---:|---:|---:|---:|---:|---:|
| L1 forward | 0/224 | 112/224 | 56/224 | 224/224 | 224/224 | 224/224 |
| L1 reverse | 0/224 | 112/224 | 56/224 | 224/224 | 224/224 | 224/224 |
| L2 forward | 224/224 | 224/224 | 224/224 | 224/224 | 224/224 | 224/224 |
| L2 reverse | 224/224 | 224/224 | 224/224 | 224/224 | 224/224 | 224/224 |
| L4 forward | 56/224 | 56/224 | 112/224 | 224/224 | 224/224 | 224/224 |
| L4 reverse | 56/224 | 56/224 | 112/224 | 224/224 | 224/224 | 224/224 |
| L8 forward | 56/224 | 56/224 | 56/224 | 224/224 | 224/224 | 224/224 |
| L8 reverse | 56/224 | 56/224 | 56/224 | 224/224 | 224/224 | 224/224 |

### Rename invariance and paired changes

OPAQUE maximum absolute probability differences from the original dev_tune
prediction were 1.1823431123048067e-11, 2.7284841053187847e-12, and
1.4551915228366852e-11 for seeds 0/1/2, respectively (registered limit
1e-6, rtol=0). Top-1 changes were 0/1792 on each seed. RAW's corresponding
maximum differences were 0.9999941587447502, 0.9999938011168513, and
0.9999877187987329, with 1120, 896, and 896 top-1 changes.

For the rename interventions, paired unique-prediction fix/break counts for
OPAQUE versus RAW were 1120/0, 896/0, and 896/0 for seeds 0/1/2. On original
train and dev_tune, both arms were correct on all 224 rows for each seed.
These are repeated transformations of 224 source rows and four opaque text
skeletons, not 1792 independent examples.

## Run integrity and resources

- The pre-run review was bound to the exact 15-file source fingerprint map,
  preregistration, corpus-2 manifest, R2 manifest, contract, and run identity.
- The run authenticated the pinned R3-E/R2 sources before importing PyTorch.
  All six checkpoints were saved before evaluation; evaluation gold was not
  passed into model forward inputs. All predictions were saved before scoring.
- Environment and fixed budget: PyTorch 2.7.1+cu118, CUDA 11.8, seeds 0/1/2,
  2,000 updates, batch size 16, float32; no early stopping, tuning, fallback,
  or retry.
- Per-seed training seconds (RAW 0/1/2; OPAQUE 0/1/2):
  30.1776 / 20.3365 / 20.3225; 20.3409 / 20.3889 / 20.6133.
  Total training time: 132.1796 seconds.
- Per-arm evaluation: RAW 4.7284 seconds; OPAQUE 4.8244 seconds.
  The stored aggregate time before writing the final summary was 9.7677
  seconds. The runner exited successfully and its post-write 600-second
  aggregate check passed; the exact post-write elapsed value was not
  persisted. No failure.json exists.
- Peak process RSS: 936,923,136 bytes. Peak CUDA allocated/reserved during
  evaluation was 34,985,984/50,331,648 bytes for RAW and
  27,842,560/50,331,648 bytes for OPAQUE. Peak training CUDA reservation was
  64 MiB. All registered time and memory limits passed.

### Artifact commitments

The immutable local run artifacts are under data/v3/r3f/run-2/ (gitignored).
The independent pre-run review record is data/v3/r3f/review-v3.json (also
gitignored). Their principal identities are:

| Artifact | SHA-256 |
|---|---|
| R3-F v3 preregistration | 42feb0d0b16874b037ddc617dc768985796e72d589c54236178a917a9c20b718 |
| Corpus-2 manifest | 3a7015fb39a1ef1c6ceb67ee4b7c8d1cab2b1bf1a8ab9e8f41e469805364b0cc |
| R2 v2 manifest | 6fcb0aa7e5350de85198106a3244cf6149c4cdaddc46c1cc79f5f12bf88ad214 |
| Review-v3 record | 022279b2c469ccc8154a3f32c43e40a075fc7416e922cadf73ca2ceb0c637918 |
| Training-complete record | 4076b712d257ef2598f74548c22fb97931c2959c084935f980787412da38316f |
| Run summary | f4c116d1967162028a810cca0e38c9ebbc88b478952665e7f7c491372fe90945 |

Checkpoint SHA-256:

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| RAW | 88fbe470db6097d135eebb616afb8c9c589fda7b1251b0d108dfe6758c72761a | ba89b229736cfd7002d8bcd17c58723aacd50b00d56f060132dbfc49008a45f9 | 8ff7fd716524fd59946f4596ab7ae1976a429ab583f4de36d508b5506aef712b |
| OPAQUE | 4a00fdc7caa6e754311cd76df7d4d83ec193e5e4490e5d845ec422a2a87c8424 | b0b2efec6430ab993c72d0d7781f340aabc52c11ae591fa4c35833ecdcc22965 | 70c3d704b5eb875172141144d4d972e754fd281430f611c81b4e1b32399b5ed0 |

Prediction SHA-256 (columns are train / dev_tune / interventions / worlds):

| Arm / seed | Train | dev_tune | Interventions | Worlds |
|---|---|---|---|---|
| RAW 0 | 608e4d4a4876189d16ff15d5fe517614f66f018a9613f113b6fcb9fc8d5be9d1 | b20fe1b7ff1bd9dd19fcb82a5539a328e6ae7da1459c279f4067b60a6721ad18 | dd3871aa846c7bd54549f89e43b063c238670c17460ae9dafe51c0b00fbdcc52 | 02ff7634e6be8cc0cb1120896cf45c10d2c101ed7d7bc5e2958e36930ad7692e |
| RAW 1 | 7045a8ba190cd1dce9c7b292fa841d9892791a57f32b7e6997b37e8dacdf0447 | a902342941ca4fe444fcbee66c8324788f683c0363c2f42d4dcd51f010c57b84 | 25364b67d325cd7adca7bd86062a310a4161d6586e739cb02e39b327271b1f16 | 956830369e79ae85ac1aff5684a3f78870cfe753b55142e33b24936325ad40a1 |
| RAW 2 | bb2bee8a69aa8c2e6369f8ca61cad28e458b5a79729412096ba5690d8ef56ed3 | f3bac50947a5e2ce4f0a8810c03807d6bba96cb48bfaec0ffc0ef68b52d729fd | 03ccf5660cacdadf65b949ed271a43d258dd835e447210866c4eee38e91ceaff | b5a6ba513758fe4524e238124426bb6ba9f4b8e7462d5ec2b191521f35a88bc8 |
| OPAQUE 0 | 2d40638d2d015d328e3e28e3b9854cfa443b3ea3143bc3281a67d31a935da5b4 | 1e6bd9970c912946fa6123c304bc383814adc2af087fc12d2d4080d268bddffb | 47e6c00c61a18980af775eca8212d2b92f8de7ef76b997ad443abfe0a5d302a5 | b2d0d7d9634bf60410de0a37a2242a7c5cf9ea1df61f54bd2795903d0c21a373 |
| OPAQUE 1 | d38f5706bd1984a3e4296e56efd51ba57dd563afd468da7afa904ac7d747e24d | b2e8bc9e0b5694abec3c502d282eba953c76d3145acae463376f25ab64dfea73 | 6eb7b32cfd11866ef1e1f1bd0168109e5d4858b18514278055085fab846ce904 | fa3eeef41d69f92b6c54370039514a34e5b75fb73e55661a29f7dc1203eb1a45 |
| OPAQUE 2 | b2954751de48cfd0d06f3dc5b77aefa24238332eff083483ec6bed32f6d6d7a5 | eaa732259412350d92bc275b2d7c143372996d88f0c44602438e1b21147ece67 | 39aa6cfc41e6bfa8d2c03b367112a12612e679b9de155d1d4ae86f168a969f4e | 1e67467896c8847527c66a8eeef5d6f7a5184e43a1372ca41bacf84f60ee671c |

## Independent audit and conclusion

The independent read-only result auditor approved run-2. It verified the
15-source fingerprint map, review/corpus/R2 bindings, all corpus file hashes
and counts, all six checkpoints and training schedules, saved prediction
hashes, all 16,608 candidate logits/probabilities/argmaxes, all eight
intervention conditions, document joins and scores, invariance, paired
fix/break counts, and resource/time gates. It did not rerun training,
inference, tests, or the experiment; it did not inspect run-1 or protected
evaluation data.

The registered local-reader acceptance gate is met. The useful finding is
limited but real: in these known synthetic skeletons, OPAQUE generalized the
relation/direction decision over the specified name-renaming interventions
and recovered the authorized R2 document values, while RAW did not. This does
not establish general Japanese input, new-template transfer, dialogue ability,
learned logical vector arithmetic, or a general model advantage. R3-G/H remain
separate structured-oracle diagnostics, not substitutes for natural-language
evaluation.
