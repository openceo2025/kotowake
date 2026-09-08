# V3-M3C Result — Bounded Japanese Candidate Enumeration

Status: **READY_FOR_INDEPENDENT_REVIEW** (not accepted)

Task card: [V3-M3C.md](V3-M3C.md), including its two pre-implementation
revision logs (sections 11 and 12)

Data contract: [V3-M3-data-contract.md](V3-M3-data-contract.md),
`v3-m3-data.1-draft`

Predecessor unit: M3-B, implementation commit `80a49b4`, itself
`READY_FOR_INDEPENDENT_REVIEW` and **not accepted**

Implementation base commit: `b60899356fe1faeb6e5979146b2be02d53873006`

Implementation commits: `a1e06a2` (boundary), `897e080` (corpus and gates)

Implementer: Claude Code, Opus 5

Completion reviewer: **UNSET**

## 1. Authorship and gate exceptions

Three contract rules were overridden on the repository owner's in-session
instruction. All three are recorded here rather than hidden.

1. **M3-B was never independently accepted.** M3-C was opened on top of a unit
   that is only `READY_FOR_INDEPENDENT_REVIEW`.
2. **The M3-C card was authored by the implementing session**, not by a separate
   Sol/high task. Its mitigation was to pin every fixed value in commits
   `e822b27`, `bdbd9c4`, and `69ee529` **before** any corpus, enumerator, or
   metric existed. The eleven defects those revisions repaired were all found by
   reading the card against the M0/M3-B type contracts, never by observing a
   measurement.
3. **The gold and the enumerator share one session.** This is exactly what the
   data contract's "an authoring session cannot approve its own gold" rule
   guards against. Every row therefore carries
   `review_status: "pending_independent_review"`, and `load_rows` refuses any
   other value, so the corpus cannot be silently promoted.

No protected document was edited to make any of this look authorized.
`AGENTS.md`, `docs/v3/README.md`, `docs/v3/tasks.md`, the data contract, and the
M3-B card and result are untouched.

## 2. Delivered scope

A deterministic, standard-library-only Japanese boundary that proposes typed
interpretations and measures whether the gold is reachable.

- `registry.py` — the pinned permission list: one sort, eleven predicate
  signatures, twelve constants, the particle-role table, the fixed prior
  weights, thirty-six predicate surface forms, and the canonical registry
  digest.
- `segmentation.py` — longest-match closed-class tokenization at code-point
  granularity with half-open spans, and the typed failure taxonomy
  `JapaneseEnumerationError` / `SegmentationError` / `StructureError`.
- `enumeration.py` — nearest-first relative-clause attachment, possession and
  anaphor equalities, injective role assignment filtered by signature, truth
  and filler query intents, the fixed non-learned prior, `k = 4` truncation,
  and element grounding.
- `corpus.py` — spec-driven generation of the fixture corpus, the contract's
  thirteen custody fields, alpha-normalized `semantic_family_id`, root/family
  split assignment, and one control digest per separation row.
- `evaluation.py` — every metric the card pinned, with its denominator.

No learning, no ranking, no truth decision, no factor inference, no M1 call, no
answer, no dialogue, no TPR/VSA, no model, no API call, and no v2 module or
dataset.

## 3. Changed files

Fourteen paths, all inside the card's section 2 allowlist:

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

`/data/`, `/data_*/`, `/artifacts/`, and `/checkpoints/` were neither read nor
written.

## 4. Measured gates

Whole corpus, 32 rows:

```text
generation success                32/32   (100.0%)
candidate validity                38/38   (100.0%)
element grounding                 52/52   (100.0%)
oracle@4                          32/32   (100.0%)
role-swap separation                3/3   (100.0%)
particle-preserving permutation     3/3   (100.0%)
negation polarity                   3/3   (100.0%)
ordered-path preservation           5/5   (100.0%)
ambiguous local anaphora            4/4   (100.0%)
expected outcome                  32/32   (100.0%)
dev split overlap                 normalized_input 0, root 0, family 0
```

Per split:

```text
train      23 rows   oracle@4 23/23   grounding 34/34   outcome 23/23
dev_tune    5 rows   oracle@4  5/5    grounding 10/10   outcome  5/5
dev_eval    4 rows   oracle@4  4/4    grounding  8/8    outcome  4/4
```

Corpus shape: 32 rows, 21 semantic families, all eleven pinned phenomena
present, `semantic_registry_sha256`
`58432b099ac4a01e3ae3348781b06dc8e6f0757b15d54dda68b8dbfad3f82eeb`,
`examples_sha256`
`ec06880c168a4d702c3554a4cff6350c208bd1c2f200ba9b9824843187260e07`.

**Every gate in card section 8 is met, so M3-D is authorized to open.**

## 5. Test results

```text
targeted M3-C files      63 passed
tests/v3                406 passed
official full WSL2 suite 2001 passed, 2 pre-existing warnings
git diff --check         clean
```

The two warnings are pre-existing SWIG `DeprecationWarning`s from an unrelated
dependency.

The evaluation tests deliberately break rows to prove no gate is vacuous: an
unreachable gold digest drops oracle@4, a control digest set equal to the gold
drops role-swap separation, a wrong expected outcome is reported, an
unsegmentable utterance becomes a generation failure, and a copied family id is
caught as split leakage.

## 6. What the enumerator actually decides

Word order never assigns a role. Roles come from the case particle, filtered by
the predicate signature, and every injective assignment that fills the required
roles is a candidate. That is why the four surface orders of
`太郎が花子に本を渡した` reach one identical graph while `花子が太郎に本を渡した`
reaches a different one, and why `太郎が東京に行った` and `太郎が東京へ行った`
agree once `行く` has no `相手` role to offer `に`.

Ambiguity is reported, never guessed away:

- `太郎が会社に資料を送った` yields both the `相手` and the `場所` reading, ranked
  by the fixed prior but carrying `AMBIGUOUS_PARTICLE_ROLE`, so the route is
  `CLARIFICATION` rather than `READY`;
- `太郎は本は読んだ` yields an exact tie, so `best_candidate` is `None`;
- `太郎が花子にそれを渡した` yields one candidate per antecedent with
  `AMBIGUOUS_REFERENCE`; `誰がそれを読んだか` keeps the anaphor unresolved with
  `UNRESOLVED_REFERENCE`.

Crucially, the enumerator never reads the characters of an identifier, so it
cannot prefer `会社` over `花子` as a location. That is a deliberate design
consequence, not an oversight: identifier opacity is a V3 core invariant, and
world knowledge about which entities are places belongs to a later layer.

## 7. Honest limitations

- **The gold and the enumerator share assembly shapes.** The generator takes
  roles from the spec table and never calls the enumerator, so a role-assignment
  error would be caught. A shared misunderstanding of how a graph should be
  *assembled* — say, both attaching a possession equality the same wrong way —
  would not be. Only an independent reviewer can close that gap.
- **The corpus is 32 synthetic rows over a twelve-word vocabulary.** It is a
  fixture, not a dataset. `dev_eval` holds four rows. Nothing here supports a
  claim about Japanese coverage, and 100% on these gates means the gold is
  *reachable*, not that the parser is accurate.
- **Oracle@4 is reachability, not ranking.** Nine of the 32 rows return more
  than one candidate, and two of those are exact ties where the system correctly
  refuses to choose. Choosing among valid candidates is M3-D's job.
- **`必要` and `名前` are declared in the registry but unused by the corpus.**
  The registry is a permission list; the enumerator's closure is smaller.
- **Truncation is proven by unit test, not by a corpus row.** With the pinned
  registry, an utterance that exceeds four candidates cannot also keep a stable
  gold, so `truncation` was deliberately left off the phenomenon list.
- **The `それ` single-antecedent rule is an interpolation.** The card fixed zero
  and two-or-more antecedents; exactly one resolves through the same equality.
  No gated row depends on it, and a unit test pins it.
- **Line endings.** This checkout converts LF to CRLF, so the corpus digest is
  defined over the canonical LF form and every comparison normalizes first. A
  `.gitattributes` entry would be the better fix, but that path is outside the
  M3-C allowlist.
- **Two rows are marginal Japanese.** `太郎は本は読んだ` and
  `花子は資料は買った` use contrastive topic marking to realize the pinned
  `topic_ambiguity` phenomenon. They are grammatical but not neutral.

## 8. Stop conditions

No stop condition in card section 10 fired during implementation. The eleven
contract defects were all repaired *before* implementation, in their own
commits, and are listed in the card's sections 11 and 12. One implementation
defect was found and fixed during the smoke run: `送る` still carried a required
`相手` in code after the card had made it optional, which suppressed the
`particle_ambiguity` phenomenon. The card was already correct; the code was
brought to it, not the reverse.

## 9. Review findings

None. This document is written by the implementing task and cannot accept
itself. A reviewer should re-derive at minimum:

1. that the fourteen-path allowlist held and no protected artifact was touched;
2. that the corpus gold is genuinely independent of the enumerator;
3. that the control digests really are the adjacent graphs they claim to be;
4. that no metric is satisfiable by a system that has collapsed a directed role
   pair, a polarity, or an ordered path;
5. whether building on an unaccepted M3-B and a self-authored card is
   acceptable, or whether this unit must be re-based.

## 10. What this does not prove

M3-C proves that a rule-based, standard-library-only boundary can reach the gold
graph within four candidates on a small fixed fixture, and can report the
ambiguity it cannot resolve. It proves **no** broad Japanese coverage, no
robustness to unseen vocabulary or morphology, no ranking quality, no
calibration, no truth inference, no M1 Trace, no dialogue quality, and no
product readiness.
