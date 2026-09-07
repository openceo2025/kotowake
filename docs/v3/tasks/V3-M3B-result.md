# V3-M3B Result — Typed Meaning-Candidate Primitives

Status: **READY_FOR_INDEPENDENT_REVIEW** (not accepted; M3-C remains closed)

Task card: [V3-M3B.md](V3-M3B.md)

Data contract: [V3-M3-data-contract.md](V3-M3-data-contract.md), identifier
`v3-m3-data.1-draft`

Normative mathematical contract: `v3-math-core.3`, sections 1-6, 9, 12/M3, 13

Implementation base commit: `b60899356fe1faeb6e5979146b2be02d53873006`

Implementation commit: `80a49b4c6ac900f096fde36a99fb9c9e3e8aebf4`

Implementer: Claude Code, Opus 5

Completion reviewer: **UNSET** — a separate Sol/high task that did not
implement this unit must review the full diff.

## 1. Entry-gate exception (read this first)

The card's entry gate in section 1 was **not open** when this unit was
implemented. At base commit `b608993` all of the following were true:

- `V3-M2-result.md` said `READY FOR INDEPENDENT REVIEW`, not `ACCEPTED`;
- `docs/v3/tasks/V3-M3A-review.md` did not exist;
- `V3-M3-data-contract.md` was `DRAFT — NOT AUTHORIZED FOR IMPLEMENTATION`;
- `V3-M3B.md` was `DRAFT — BLOCKED; DO NOT IMPLEMENT`, with
  `Accepted M2 commit` and `Accepted M3-A contract commit` both `UNSET`.

The card's own rule is that the implementer returns
`blocked: M3 entry gate is not open`. That is what an unattended agent must do.
This unit was implemented instead because the repository owner directed the M3
implementation explicitly in session, which is the human decision the gate
exists to protect. The gate was therefore overridden by the owner, not
self-authorized by the implementer.

Consequences the reviewer must weigh:

- the implemented semantics follow the **draft** contract `v3-m3-data.1-draft`;
  if the independent M2/M3-A review changes any fixed value, this unit must be
  revised rather than treated as accepted;
- no protected document was edited to make the gate look open. `V3-M3B.md`,
  `V3-M3-data-contract.md`, `AGENTS.md`, `docs/v3/README.md`, and
  `docs/v3/tasks.md` are untouched and still say `DRAFT`/`BLOCKED`;
- the two `UNSET` acceptance SHAs in the card remain unset and must be filled
  by the reviewing task, not by this one.

## 2. Delivered scope

Immutable typed containers, fail-closed validation, canonical graph identity,
and canonical serialization for an already proposed N-best meaning-candidate
set, exactly as fixed by sections 2-4 and 7 of the data contract:

- the complete public value model, frozen and slotted, with the exact field
  names and the three derived read-only properties;
- exact structural keys over complete typed wrapper values, plus
  `meaning_graph_key` and `meaning_graph_sha256`;
- registry closure derived from graph usage, with conflicting `VarId`/
  `SymbolId` sorts and conflicting `PredicateId` signatures rejected;
- local-join declaration rules, the derived unresolved-variable set, and the
  fixed local/requested/unresolved classification of every graph variable;
- half-open Unicode code-point source spans with element grounding, coverage,
  bounds, and non-blank selection;
- probability, exact-tie, storage-order, uniqueness, and truncation rules;
- the threshold-free structural route and its unique ordered reasons;
- schema `v3-m3-candidates.1` canonical JSON, and a decoder that accepts only
  that canonical byte form.

No Japanese parsing, tokenization, candidate generation, TPR/VSA, factor
inference, ranking, training, clarification policy, answer rendering, dataset,
or v2 adapter is included.

## 3. Changed files

All seven implementation paths are inside the card's eight-path allowlist:

```text
src/kotowake/v3/semantics/__init__.py
src/kotowake/v3/semantics/types.py
src/kotowake/v3/semantics/validation.py
src/kotowake/v3/semantics/serialization.py
tests/v3/test_m3b_types.py
tests/v3/test_m3b_validation.py
tests/v3/test_m3b_serialization.py
```

The eighth allowlist path is this document. No other file in the repository was
created, edited, moved, or deleted.

## 4. Test results

```text
targeted M3-B files      80 passed
tests/v3                343 passed
official full WSL2 suite 1938 passed, 2 pre-existing warnings
```

Commands run from PowerShell in `C:\dev\kotowake`:

```text
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python -m pytest -q \
  tests/v3/test_m3b_types.py tests/v3/test_m3b_validation.py tests/v3/test_m3b_serialization.py
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python -m pytest -q tests/v3
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\test-all-wsl.ps1
git diff --check
git diff --name-only
```

The three targeted files were added first and were confirmed to fail with
`ModuleNotFoundError: No module named 'kotowake.v3.semantics'` before any
implementation file existed. The two warnings are pre-existing SWIG
`DeprecationWarning`s from an unrelated dependency, not from this unit.

`git diff --check` reports nothing. Git reports the repository's usual
`LF will be replaced by CRLF` notice for new files; the index stores LF, which
matches the existing V3 sources.

## 5. Mandatory behaviors and where they are proven

| Card section 7 requirement | Test |
|---|---|
| exact package `__all__` | `test_public_surface_is_exactly_the_contract_tuple` |
| wrong wrappers and lists in tuple fields fail closed | `test_graph_collection_fields_accept_tuples_only`, `test_graph_rejects_wrong_wrappers_in_tuple_fields`, `test_candidate_collection_fields_accept_tuples_only`, `test_candidate_set_fields_accept_exact_builtin_types_only` |
| half-open code-point spans matching the utterance tuple | `test_spans_use_half_open_code_point_indexes_bounded_by_the_utterance` |
| every element has a correctly targeted span; orphans fail | `test_every_graph_element_requires_at_least_one_targeted_span`, `test_orphan_and_out_of_range_element_references_fail_closed` |
| enumeration-only differences compare equal | `test_literal_and_equality_enumeration_does_not_change_the_graph`, `test_equality_is_reconstructed_in_canonical_term_order`, `test_reordering_role_bound_siblings_does_not_change_the_graph` |
| swapped directed fillers compare unequal | `test_swapped_directed_role_pairs_produce_different_graphs` |
| positive and negative literals compare unequal | `test_positive_and_negative_literals_differ` |
| possession-path fixture and both swaps | `test_possession_path_fixture_is_ordered_and_directional` |
| relative-clause fixture and both swaps | `test_relative_clause_fixture_is_ordered_and_directional` |
| filler target occurs once and is excluded from unresolved | `test_filler_target_must_occur_in_exactly_one_binding`, `test_filler_target_is_excluded_from_unresolved_references` |
| local joins occur at least twice; other variables appear once | `test_local_variables_must_occur_at_least_twice`, `test_local_variables_must_be_unique_and_canonically_ordered`, `test_filler_target_may_not_be_declared_local`, `test_unresolved_tuple_must_equal_the_derived_expectation`, `test_every_non_target_non_local_variable_appears_once_in_the_unresolved_tuple` |
| conflicting sorts or signatures fail closed | `test_conflicting_variable_sorts_fail_closed`, `test_conflicting_symbol_sorts_fail_closed`, `test_conflicting_predicate_signatures_fail_closed` |
| truth and filler polarity distinctions | `test_truth_intent_polarity_is_preserved`, `test_filler_intent_polarity_is_preserved` |
| unresolved references require the diagnostic | `test_unresolved_references_require_a_reference_diagnostic` |
| finite, non-positive, negative-zero-free, normalized probabilities | `test_log_probability_scalar_rules`, `test_candidate_probabilities_must_be_normalized_without_coercion`, `test_single_candidate_uses_exactly_positive_zero` |
| exact top tie yields `best_candidate is None` | `test_exact_top_tie_yields_no_best_candidate` |
| route and reason precedence without a soft threshold, stable after round-trip | `test_route_precedence_is_structural`, `test_clarification_reasons_are_unique_and_value_ordered`, `test_round_trip_preserves_text_and_derived_boundary_state` |
| duplicates, ordering, k, empty sets, spans, truncation fail closed | `test_candidate_set_structural_failures`, `test_truncation_must_be_consistent_across_the_whole_set`, `test_spans_must_be_unique_and_ascending_and_non_empty`, `test_blank_selected_substrings_fail_closed` |
| deterministic bytes, key/tag/float strictness, byte-identical round trip | `test_canonical_bytes_are_deterministic_ascii_and_untrimmed`, `test_round_trip_is_value_and_byte_identical`, `test_document_shape_is_exact`, `test_truth_query_document_shape_is_exact`, `test_decoder_rejects_duplicate_json_keys`, `test_decoder_rejects_missing_extra_and_unknown_schema_keys`, `test_decoder_rejects_wrong_wrapper_tags`, `test_decoder_rejects_non_canonical_and_extreme_floats`, `test_decoder_rejects_non_canonical_scalar_json_types`, `test_decoder_rejects_non_canonical_array_order`, `test_decoder_rejects_byte_order_mark_and_surrounding_whitespace`, `test_decoder_rejects_invalid_utf8_and_json` |
| `meaning_graph_sha256` excludes probability, spans, diagnostics | `test_graph_sha256_is_a_lowercase_digest_of_graph_structure_only`, `test_graph_canonical_bytes_cover_graph_structure_only` |
| bijective opaque-ID rename preserves structural assertions | `test_bijective_opaque_rename_preserves_every_structural_assertion` |
| source inspection of the import boundary and absent vocabulary | `test_source_files_respect_the_declared_import_boundary` |
| specific error types survive decoding; core failures are wrapped | `test_decoder_preserves_specific_constructor_error_types`, `test_decoder_wraps_core_constructor_failures` |

Two regressions beyond the mandatory list were added because the contract
states the behavior explicitly and nothing else pinned it: overlapping spans
stay legal (`test_overlapping_spans_remain_legal_for_nested_constructions`) and
`requested_k` accepts both boundary values
(`test_requested_k_boundary_values_are_accepted`).

## 6. Boundary, dependency, and protected-artifact flags

- **Imports.** M3 source imports only `kotowake.v3.core.types` and the three
  intra-package modules, plus stdlib `dataclasses`, `enum`, `math`, `typing`,
  `json`, and `hashlib`. `test_source_files_respect_the_declared_import_boundary`
  parses every source file with `ast` and fails on any other module, on any
  relative import, and on any imported core name outside the fourteen the card
  permits. Each module was additionally confirmed to import standalone in all
  three entry orders, so the two lazy intra-package imports create no cycle.
- **No new runtime dependency.** `pyproject.toml` is unchanged.
- **No protected access.** M1 evidence/factors/inference/results/variables, M2
  representation, the V3 core package root, v2, the historical vector package,
  NumPy, PyTorch, Transformers, fugashi, any LLM, any API, and any model
  checkpoint are all unused. No frozen, blind, internal, consumed, or v2
  evaluation artifact was opened. No paid API call was made.
- **No Japanese vocabulary.** The same source test fails if any Hiragana,
  Katakana, half-width Kana, or CJK ideograph appears in a source file. Every
  test fixture uses synthetic opaque identifiers; the only non-ASCII text used
  anywhere is one astral code point in an utterance string, present solely to
  prove that spans index code points rather than UTF-8 bytes or UTF-16 units.
- **No contract edit.** The mathematics, types, fields, enums, tolerances,
  expected values, and fixed error mapping are implemented as written. Nothing
  in `docs/` was changed except this result document.

## 7. Design decisions inside the fixed contract

These are implementation mechanics, not semantic choices; a reviewer should
confirm each is inside the contract rather than an extension of it.

- `types.py` imports the two sibling modules lazily inside `__post_init__` and
  inside the three derived properties, and `meaning_graph_sha256` lazily imports
  the graph encoder. This is what the card's own ownership split requires:
  validation owns the keys that the graph constructor needs, serialization owns
  the encoder that the SHA-256 needs.
- `serialization.py` exposes `graph_canonical_bytes`, a module-level helper that
  is not part of the package `__all__`. It supplies both the SHA-256 input and
  the exact-tie storage-order key required by contract section 3.
- The decoder ends with a byte-identity check against a re-encode. Contract
  section 4 requires the canonical form on input, so a value that decodes but
  does not re-encode to the same bytes (non-canonical array order, padding,
  unescaped text) is a format error rather than a silently accepted variant.
- Registry closure is validated before local-variable occurrence counting, so a
  local variable declared with a conflicting sort is reported as a sort
  conflict rather than as a missing second occurrence.

## 8. Stop conditions

No stop condition in card section 10 was triggered during implementation. No
new type, field, enum, tolerance, normalization, threshold, or dependency was
needed; no M0 type failed to express a fixed M3-B value; no test expectation was
changed after observing implementation behavior; no repair attempt was retried
for the same cause. Two defects found during the first targeted run were both
in test fixtures, not in expectations: a span tuple built out of canonical order
and, later, the same mistake when appending an extra span. The implementation
correctly rejected both.

The one condition that *was* true is the closed entry gate of section 1, handled
as recorded in section 1 of this document.

## 9. Review findings

No independent review has occurred. This document is written by the implementing
task and cannot accept itself. The reviewer should at minimum re-derive:

1. that the eight-path allowlist held and no protected document was edited;
2. that every fixed value in contract sections 2-4 and 7 is implemented exactly,
   with particular attention to the error-type mapping, the route/reason
   precedence, and the exclusion rules for the filler target;
3. that the decoder cannot accept a non-canonical byte string;
4. whether implementing against `v3-m3-data.1-draft` before the M2/M3-A
   acceptance is acceptable, or whether this unit must be re-based on a revised
   contract.

## 10. Limitations

M3-B proves only a typed container boundary. It proves **no** Japanese
understanding, no tokenization or parsing ability, no candidate reachability,
no oracle-at-k, no probability calibration, no ranking quality, no truth
inference, no Trace from the M1 solver, no dialogue quality, and no product
readiness. "Trace grounding" here means only that every returned graph element
carries a validated source span.

Nothing in this unit authorizes M3-C. Dataset custody, fixture hashes,
generation denominators, and the `k = 4` enumeration remain future contract
work, and the TPR eligibility question from M2 is still undecided.
