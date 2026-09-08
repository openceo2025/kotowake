# V3-M3D Task Card — Candidate Ranking

Status: **OPEN for the mechanism; BLOCKED for acceptance** (authored and
implemented in the same owner-directed session)

Contract: [V3-M3-data-contract.md](V3-M3-data-contract.md), `v3-m3-data.1-draft`,
sections 1, 6, 7, 8; [../mathematical-core.md](../mathematical-core.md)
sections 12/M3 and 13.

Predecessor unit: M3-C, implementation commits `a1e06a2` and `897e080`, result
[V3-M3C-result.md](V3-M3C-result.md), status `READY_FOR_INDEPENDENT_REVIEW`
(**not accepted**).

## 0. Entry condition, and the measurement that limits this unit

The data contract opens M3-D only after the M3-C gates pass. They do:
oracle@4, grounding, validity, every separation metric, and the expected
outcome all read 100%, and cross-split overlap is zero.

A second condition is not written in the contract but is forced by arithmetic,
and it is **not** met. Measured on the committed corpus at `897e080`:

```text
rows                                     32
returned candidates                      38
accepted gold graphs                     38
returned candidates that are NOT gold     0
rows with more than one candidate         6
rows where a ranker must discriminate     0
```

Every candidate the enumerator returns is an accepted gold graph. The six
multi-candidate rows are genuinely ambiguous, and the corpus accepts every
reading of each. **There is therefore no row on which a ranker could be right
or wrong**, so ranking accuracy on this corpus is undefined, not perfect.

Consequences, both binding:

1. M3-D is opened only to build and prove the ranking **mechanism** and its
   contract invariants.
2. M3-D **must not** be accepted, and no ranking-quality number may be quoted,
   until an M3-C successor corpus supplies rows whose accepted set is a strict
   subset of the reachable candidates, annotated by a session that did not
   author them.

Inventing a preferred reading in this session to manufacture signal is
forbidden. It would be the same self-approval the data contract's
"an authoring session cannot approve its own gold" rule prohibits, applied to a
subtler judgment than role assignment.

## 1. Objective

A deterministic, standard-library-only ranker over already valid candidates.

In scope: feature extraction from an utterance and a candidate, an averaged
perceptron over those features, a scored ordering, and the invariants that keep
ranking separate from validity, probability, and truth.

Out of scope: repairing a candidate, deciding truth, N/T/F/B evidence, M1
factor potentials, clarification policy, question selection, answers, dialogue,
UI, and any M4 concern. TPR is forbidden because the independent M2 acceptance
that could permit it has not happened. Phase-VSA is not eligible for directional
role binding.

## 2. Strict write allowlist

```text
src/kotowake/v3/japanese/ranking.py
tests/v3/test_m3d_ranking.py
docs/v3/tasks/V3-M3D.md
docs/v3/tasks/V3-M3D-result.md
```

Everything else is read-only, including every M3-C source file. M3-D does not
edit `src/kotowake/v3/japanese/__init__.py`; consumers import
`kotowake.v3.japanese.ranking` directly, so the two allowlists stay disjoint.

## 3. Import boundary

The standard library, `kotowake.v3.core.types`, `kotowake.v3.semantics`, and the
public M3-C surface (`registry`, `segmentation`, `enumeration`). No M1, no M2,
no v2, no historical vector code, no NumPy, PyTorch, Transformers, fugashi,
SudachiPy, LLM, API, or checkpoint. No runtime dependency may be added.

## 4. Fixed separation of concerns

- The ranker **reads** a `MeaningCandidateSet` and never constructs, mutates, or
  invalidates one. Its result is a separate value carrying scores.
- `MeaningCandidate.log_probability` is the parser's probability conditional on
  the returned set. The ranker never overwrites it, never renormalizes it, and
  never mixes it into a score. The two live side by side.
- A score is an ordering signal only. It is not a probability, not evidence, not
  a truth value, and not permission to answer.
- An exact top tie yields no best candidate, exactly as at the M3-B boundary. A
  ranker may not break a tie it has no feature to break.

## 5. Fixed features

Features are opaque tuples. The ranker aligns each role of the main clause
literal to the surface chunk that filled it, using the M3-C parser and the same
pinned lexicon the enumerator used in the opposite direction. It never derives a
preference from the characters of an identifier.

```text
("particle", particle surface, role)
("order", predicate, earlier role, later role)      per ordered role pair
("polarity", polarity)
("query", "truth" | "filler" | "none")
```

The `order` feature is the reason ranking is a separate unit. The enumerator
must ignore word order, or a scrambled sentence would not reach one graph. A
ranker may use it as a soft preference. Nothing else in the pipeline is allowed
to treat word order as evidence.

## 6. Fixed algorithm

An averaged perceptron over candidate sets:

- weights start empty; iteration order is the given order, with no shuffling and
  no random seed, so training is bit-for-bit reproducible;
- for each training example, score every candidate, take the highest-scoring one
  with canonical graph bytes as the tie-break, and if it is not in the preferred
  set, add the features of the preferred candidate and subtract those of the
  predicted one;
- a fixed epoch count; weights are averaged over every update step;
- the resulting model is an immutable, sorted mapping from feature to weight.

## 7. Metrics

```text
mechanism recovery   preferred candidate ranked first / held-out examples
determinism          two trainings on the same input produce identical weights
invariants           every rule in section 4 holds on the committed corpus
discriminative rows  rows where the accepted set is a strict subset of the
                     reachable candidates
```

`mechanism recovery` is measured on a synthetic set whose preference labels come
from one explicitly stated order rule. **It measures whether the perceptron can
recover a stated rule from order features. It is not a Japanese ranking score
and must never be reported as one.**

`discriminative rows` is measured on the committed corpus and is expected to be
zero. A test asserts it, so that the day an M3-C successor corpus adds real
signal, that test fails and forces this card to be revisited rather than letting
a meaningless accuracy be published.

## 8. Acceptance criteria

1. Every invariant in section 4 has a direct offline regression test.
2. The mechanism recovers the stated rule and training is reproducible.
3. Targeted, `tests/v3`, and the official full WSL2 suite exit zero.
4. `git diff --check` passes and every changed file is in the section 2
   allowlist.
5. No protected artifact is read and no runtime dependency is added.
6. The result reports the discriminative-row count and states plainly that
   ranking quality is unmeasured.
7. The result says only `READY_FOR_INDEPENDENT_REVIEW` or `BLOCKED`, and it may
   not claim M3-D is complete as a product capability.

## 9. Stop conditions

Stop without changing this card if a preferred reading would have to be invented
to create training signal; if a feature would need to read the characters of an
identifier or any world knowledge; if the ranker would have to alter, revalidate,
or renormalize a candidate; if a score would have to be treated as a probability
or as evidence; if TPR or Phase-VSA appears necessary; or if two repair attempts
fail for the same cause.

## 10. Post-implementation revision

Unlike the M3-C repairs, this one was found by **running** the unit, so it is
recorded separately and held to a stricter standard: the metric and every test
expectation are unchanged, and only the pinned algorithm moved.

**Section 6's update rule becomes a strict-margin rule.** As first pinned, the
perceptron updated only when the argmax was not a preferred candidate. With an
empty model every score is zero, so the argmax is decided by the canonical
graph-bytes tie-break; whenever that tie-break already agreed with the preferred
reading, no update fired and the model stayed empty. Section 4 requires an exact
top tie to yield no best candidate, so a model that merely ties can never
satisfy the section 7 mechanism metric. The update therefore fires whenever the
best preferred candidate fails to *strictly* outscore every other candidate.

This is an algorithm defect, not a relaxed expectation: the pinned metric was
unreachable under the pinned rule. The alternative reading — weakening the
metric to accept a tie — was rejected, because it would let a ranker that has
learned nothing appear to succeed.
