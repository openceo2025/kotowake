# V3-M3C Task Card — Bounded Japanese Candidate Enumeration

Status: **OPEN** (authored and implemented in the same owner-directed session;
independent Sol/high review required before acceptance)

Contract: [V3-M3-data-contract.md](V3-M3-data-contract.md), `v3-m3-data.1-draft`,
sections 1, 2, 5, 6, 7, 8; [../mathematical-core.md](../mathematical-core.md)
sections 1-6, 9, 12/M3, 13.

Predecessor unit: M3-B, implementation commit `80a49b4`, result
[V3-M3B-result.md](V3-M3B-result.md), status
`READY_FOR_INDEPENDENT_REVIEW` (**not accepted**).

## 0. Authorship exception

The data contract assigns M3-C card authorship to a separate Sol/high task and
requires an independent review to accept M3-B before M3-C opens. Neither has
happened. The repository owner directed the completion of M3 in session, so this
card is authored by the implementing session and opened on that instruction.

Two safeguards are kept:

1. every fixed value below is pinned in this commit, **before** any corpus,
   enumerator, or metric exists, so no expected value can be fitted to an
   observed result;
2. the result document must record that authorship, implementation, and gold
   ground truth share one session, which is exactly what the contract's
   "an authoring session cannot approve its own gold" rule guards against. Gold
   rows are therefore written with `review_status: "pending_independent_review"`
   and must not be treated as accepted.

## 1. Objective

Enumerate a bounded, deterministic set of typed meaning candidates for a fixed
Japanese fixture corpus, and measure the contract's pre-ranker gates.

In scope: closed-class segmentation, particle-to-role proposal, clause and
modifier structure, query intents, bounded enumeration at `k = 4`, a fixed
non-learned prior, corpus custody, and the fixed metrics.

Out of scope: learned ranking (M3-D), truth inference, factor compilation, M1
calls, answers, dialogue, UI, TPR/VSA, any model, any training, any API call,
and any v2 module or dataset.

## 2. Strict write allowlist

```text
src/kotowake/v3/japanese/__init__.py
src/kotowake/v3/japanese/registry.py
src/kotowake/v3/japanese/segmentation.py
src/kotowake/v3/japanese/enumeration.py
src/kotowake/v3/japanese/corpus.py
src/kotowake/v3/japanese/evaluation.py
tests/v3/fixtures/m3c/examples.jsonl
tests/v3/fixtures/m3c/manifest.json
tests/v3/test_m3c_segmentation.py
tests/v3/test_m3c_enumeration.py
tests/v3/test_m3c_corpus.py
tests/v3/test_m3c_evaluation.py
docs/v3/tasks/V3-M3C.md
docs/v3/tasks/V3-M3C-result.md
```

Everything else is read-only, including `/data/`, `/data_*/`, `/artifacts/`,
`/checkpoints/`, every v2 path, `.claude/`, `pyproject.toml`, `AGENTS.md`, the
data contract, the M3-B card and result, and all M0/M1/M2/M3-B source.

The M3-C corpus is a version-controlled fixture, not a generated dataset under
`/data/`. `/data/` is both gitignored and protected v2 territory and must not
be read or written.

## 3. Import boundary

`src/kotowake/v3/japanese` may import the standard library,
`kotowake.v3.core.types`, and `kotowake.v3.semantics`. Nothing else. In
particular: no M1 evidence/factors/inference/results/variables, no M2
representation, no v2, no historical vector code, no NumPy, PyTorch,
Transformers, fugashi, SudachiPy, LLM, API, or checkpoint.

No runtime dependency may be added. Segmentation is closed-class and
lexicon-driven; a morphological analyzer is deliberately not used, because the
whole corpus vocabulary is pinned by this card.

## 4. Fixed registry

One sort, so that every directed role swap stays type-legal and role-swap
separation is actually measurable.

```text
sort: 実体
```

Predicate signatures, all roles required:

```text
渡す(主体, 相手, 対象)
送る(主体, 相手?, 対象, 場所?)
置く(主体, 場所, 対象)
行く(主体, 場所)
会う(主体, 相手)
読む(主体, 対象)
買う(主体, 対象)
点検する(主体, 対象)
必要(主体, 対象)
所有(所有者, 所有物)
名前(対象, 名前)
```

Constants:

```text
太郎 花子 次郎 本 資料 部品 東京 会社 学校 鍵 車 名前
```

Case particles propose roles; the predicate signature filters them:

```text
が  -> 主体
を  -> 対象
に  -> 相手, 場所          (genuine two-way ambiguity)
へ  -> 場所
で  -> 場所
は  -> 主体, 対象          (topic ambiguity)
```

Structural markers:

```text
の    possession or modification link
それ  anaphor
か    sentence-final yes/no question marker
誰    interrogative over 主体 / 相手
何    interrogative over 対象
```

Predicate surface forms map to `(predicate, polarity)` through one closed
table; each predicate has an affirmative past, a negative past, an affirmative
non-past, and a negative non-past form. The table maps morphology to a typed
predicate and polarity. It must never map an utterance to a graph.

`semantic_registry_sha256` is the lowercase SHA-256 of the canonical JSON
document of sorts, predicate signatures, constants, and the particle-role
table, encoded with `sort_keys=True, separators=(",", ":"), ensure_ascii=True`.

## 5. Fixed enumeration semantics

1. **Segmentation.** Longest match over the pinned lexicon, left to right, at
   code-point granularity. Every token carries its half-open code-point span.
   An unmatched character is a typed segmentation failure; no character is
   skipped, guessed, or normalized.
2. **Structure.** `X の Y` introduces `所有(所有者=X, 所有物=v)`, the equality
   `v = Y`, and binds `v` into the outer role. `... 点検した Y` introduces
   `点検する(主体=..., 対象=v)`, the equality `v = Y`, and binds `v` into the
   outer role. Both `v` values are declared local join variables. The two role
   pairs are directed and never commutative. The head noun's identity is
   carried by the equality, never by reversing the modifier's role pair.
3. **Role proposal.** Each `noun + particle` chunk proposes the particle's
   roles intersected with the clause predicate's signature. A candidate is one
   injective assignment filling every required role exactly once. Word order
   never contributes to the assignment.
4. **Query intent.** A trailing `か` yields `TruthIntent`. `誰` or `何` plus a
   particle yields `FillerIntent` whose target is the variable in the role that
   particle proposes; an ambiguous particle yields one candidate per role. An
   interrogative pronoun takes precedence over the sentence-final `か`, so a
   `誰`/`何` utterance ending in `か` is a filler question, never a truth
   question.
5. **Anaphor.** `それ` becomes a variable. With no in-utterance antecedent it
   stays an unresolved reference carrying `UNRESOLVED_REFERENCE`. With two or
   more in-utterance antecedents it yields one candidate per antecedent,
   recorded as the equality `v = antecedent`, each carrying
   `AMBIGUOUS_REFERENCE`. Antecedent choice never reads the characters of an
   identifier.
6. **Prior.** A fixed integer weight per assignment, from the pinned particle
   preference order only. No learning, no corpus counts, no tuning. Weights are
   normalized over the returned candidate set to produce log probabilities.
   Whenever more than one candidate exists because a particle admitted more
   than one role, every returned candidate carries `AMBIGUOUS_PARTICLE_ROLE`,
   so a weighted preference never hides the ambiguity from the route.
7. **k.** `requested_k = 4`. If the enumeration exceeds four, the four highest
   weighted candidates are returned and every returned candidate carries
   `TRUNCATED_NBEST`.
8. **Grounding.** Every literal, equality, and query receives at least one
   source span taken from the tokens that produced it.
9. **Failure.** An empty enumeration raises the typed failure
   `JapaneseEnumerationError`, with `SegmentationError` and `StructureError` as
   its only subclasses. A failure is never a candidate set and never an empty
   one.

Enumeration never reads gold, split, review status, or any metric.

## 6. Fixed corpus custody

`tests/v3/fixtures/m3c/examples.jsonl`, one example per line, each row carrying
exactly the contract's thirteen fields:

```text
schema_version example_id root_example_id semantic_family_id split utterances
accepted_gold_graphs gold_source_spans source_kind review_status review_method
review_notes
```

`tests/v3/fixtures/m3c/manifest.json` pins `schema_version`,
`semantic_registry_sha256`, `examples_sha256`, the row count, the per-split
counts, and the per-phenomenon counts.

Rules, all enforced by tests:

- splits are `train`, `dev_tune`, `dev_eval`, assigned by `root_example_id`
  before descendants are generated;
- normalized-input, `root_example_id`, and `semantic_family_id` overlap across
  the three splits is exactly zero;
- input duplicate normalization is NFKC, LF line endings, whitespace runs
  collapsed to one ASCII space, outer whitespace stripped; it is an audit key
  only and span validation always uses the unmodified utterance;
- `semantic_family_id` is the contract's alpha-normalized family digest, not
  `meaning_graph_sha256`; the exhaustive bijection is bounded at **five
  symbols and three variables** per family, which is 720 bijections, and
  exceeding it is quarantine, never a heuristic fallback. The M3-A contract
  requires M3-C to fix this maximum; eight and eight would be 1.6e9
  bijections and is not computable;
- `review_status` is `pending_independent_review` for every row, because the
  authoring session cannot approve its own gold;
- `source_kind` is `synthetic_template` and `review_method` is
  `generator_ground_truth`;
- the corpus is regenerated deterministically by `corpus.py` and a test asserts
  the regenerated bytes equal the committed file and the pinned SHA-256.

Phenomena that must each appear in the corpus with the fixed expected outcome
recorded per row:

```text
particle_permutation   scrambled variants share one gold graph
role_swap              swapped case particles yield a different gold graph
negation               negative predicate form flips polarity only
possession_path        ordered 所有 path with one local join variable
relative_clause        ordered 点検する path with one local join variable
particle_ambiguity     に yields two candidates
topic_ambiguity        は yields two candidates
truth_query            trailing か yields TruthIntent
filler_query           誰 / 何 yields FillerIntent
anaphora_unresolved    それ with no antecedent stays unresolved
anaphora_multiple      それ with two antecedents yields multiple candidates
```

## 7. Fixed metrics and denominators

```text
generation success = valid CandidateSet count / all input examples
candidate validity = valid returned candidates / all attempted candidates
element grounding  = graph elements with at least one valid SourceSpan /
                     all returned graph elements
oracle@4           = examples containing an accepted gold graph /
                     all input examples
```

Phenomenon metrics, each over the rows carrying that phenomenon:

```text
role-swap separation              swapped pair yields different gold graphs and
                                  both remain reachable
particle-preserving permutation   all scrambled variants of one root reach the
                                  identical gold graph
negation polarity                 affirmative and negative rows reach graphs
                                  differing only in polarity
ordered-path preservation         possession and relative-clause paths keep
                                  their directed role pairs
ambiguous local anaphora          the row's fixed expected outcome is produced
```

## 8. Gates before M3-D may open

```text
generation success                       100%
candidate validity                       100%
element grounding                        100%
oracle@4                                 100%
role-swap separation                     100%
particle-preserving permutation match    100%
negation polarity match                  100%
ordered-path preservation                100%
ambiguous local anaphora                 100% of rows meet their fixed outcome
dev_eval normalized/root/family overlap  0
```

Measured on the whole corpus and reported per split. If oracle@4 is below 100%,
M3-D stays closed and no ranker is written; the enumerator is fixed instead.
Ranking accuracy is explicitly **not** a gate here: reachability is.

## 9. Acceptance criteria

1. Every fixed behavior in sections 4-7 has a direct offline regression test.
2. Targeted, `tests/v3`, and the official full WSL2 suite exit zero.
3. `git diff --check` passes and every changed file is in the section 2
   allowlist.
4. No protected artifact is read and no runtime dependency is added.
5. The result reports every metric in section 7 with its denominator.
6. The result says only `READY_FOR_INDEPENDENT_REVIEW` or `BLOCKED`.

## 10. Stop conditions

Stop without changing this card if a new sort, predicate, role, particle
mapping, tolerance, or dependency appears necessary; if an M3-B type cannot
express a required M3-C value; if a metric expectation would have to change
after observing an implementation result; if a directed role pair or ordered
path becomes commutative; if enumeration would need gold, a split, a metric, or
a protected artifact; or if two repair attempts fail for the same cause.

## 11. Pre-implementation revision log

Found by reading this card against the M0/M3-B type contracts, before any
corpus, enumerator, or metric existed. No expected value was fitted to an
observed result.

1. **`送る` gains an optional `場所` role.** As first pinned, no predicate
   carried both `相手` and `場所`, so the signature filter always collapsed
   `に` to one role and the `particle_ambiguity` phenomenon was unreachable.
   With `場所` optional on `送る`, `に` is genuinely two-way. Because
   identifiers are opaque, the enumerator cannot use the characters of `会社`
   or `花子` to prefer one reading, which is exactly the ambiguity the
   diagnostic exists for.
2. **Head-noun identity is carried by an equality.** The structure rule bound
   `v` into the outer role but never said where `Y` went. `v = Y` is now
   explicit, so the modifier's directed role pair is never reversed to record
   the head, and `v` occurs at least twice as a local join variable requires.
3. **Interrogative precedence over sentence-final `か`.** `誰が本を読んだか`
   satisfied both the truth-question and filler-question rules. The
   interrogative now wins.
4. **`AMBIGUOUS_PARTICLE_ROLE` is mandatory on particle-driven multiplicity.**
   The fixed prior gives `に -> 相手` more weight than `に -> 場所`, which would
   otherwise route an ambiguous utterance to `READY`. The diagnostic makes the
   route `CLARIFICATION`.
5. **Family bijection bound lowered to five symbols and three variables.**
   Eight and eight is 1.6e9 bijections and cannot be enumerated exhaustively.
   The corpus maximum is four symbols and one variable.

`必要` and `名前` remain in the permitted registry but are unused by the
corpus. The registry is a permission list, as the M3-A contract's
`semantic_registry_sha256` describes, not a usage closure.

## 12. Second pre-implementation revision

Also found by reading, before any corpus, enumerator, or metric existed.

6. **`送る` makes `相手` optional as well as `場所`.** With `相手` required, the
   `に -> 場所` reading always left a required role unfilled and was discarded,
   so revision 1 alone still could not produce the `particle_ambiguity`
   phenomenon. `送る` genuinely licenses an omitted recipient, so
   `送る(主体, 相手?, 対象, 場所?)` is both the linguistically right signature
   and the one that makes `に` two-way.
7. **Relative-clause extent is nearest-first minimal attachment.** The embedded
   clause takes exactly `len(required roles) - 1` chunks from the end of the
   pending chunk list, and the head noun's variable fills the unique remaining
   required role. Zero or two or more remaining required roles is a
   `StructureError`. Word order is used only to delimit the clause, never to
   assign a role inside it.
8. **A query utterance's main literal lives in the query.** `literals` then
   holds only the modifier literals, so the queried proposition is never
   duplicated as an asserted fact. A statement keeps the main literal in
   `literals` with `query = None`.
9. **Truncation tie-break is canonical graph bytes ascending**, applied after
   the fixed weight. With the pinned registry no single corpus utterance can
   exceed four candidates while keeping a stable gold, so truncation is proven
   by a direct unit test rather than by a gated corpus phenomenon, and
   `truncation` is deliberately not added to the section 6 phenomenon list.
10. **Splits are assigned at root/family group granularity.** Two unrelated
    roots can be alpha-equivalent, for example the same predicate and roles
    with different constants, and would then share one `semantic_family_id`.
    Roots are therefore unioned by family and the whole group is assigned to
    one split, which is what the M3-A contract's "split the whole root/family
    group" requires. Assignment is by sorted group key, not by hashing.
11. **Exactly one antecedent resolves.** The card fixed `それ` for zero and for
    two or more antecedents. With exactly one, `それ` resolves to it through
    the same equality with no ambiguity diagnostic. No gated corpus row depends
    on this interpolation; it is covered by a unit test so the rule is not
    silently untested.
