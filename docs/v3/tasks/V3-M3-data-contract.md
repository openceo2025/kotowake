# V3-M3 Data and Meaning-Candidate Contract

Status: **DRAFT — NOT AUTHORIZED FOR IMPLEMENTATION**

Contract identifier: `v3-m3-data.1-draft`

This document prepares M3 for implementation by Claude Code with Opus 5. It
does not open M3. The entry gate remains:

1. a separate Sol/high review accepts or rejects M2 and explicitly decides
   whether the exact TPR may be used for later M3 candidate search;
2. that separate review also accepts or rejects this M3-A draft and M3-B card,
   naming their exact authoring commit in `V3-M3A-review.md`;
3. if accepted, a later contract-only activation commit records both review
   SHAs, removes every draft placeholder, and changes M3-B to `OPEN` in the
   card and governing task boards.

Until all three steps are complete, an implementation agent must make no source,
test, fixture, metric, or data change for M3.

## 1. Milestone decomposition

M3 is split into sequential units. Only one unit may be OPEN at a time.

| Unit | Owner | Scope | Explicit non-scope |
|---|---|---|---|
| M3-A | Sol/high | This contract, custody, types, metrics, gates | source code and data generation |
| M3-B | Claude Code Opus 5 | immutable candidate types, validation, canonical serialization | Japanese parsing, candidate generation, TPR, training |
| M3-C | Claude Code Opus 5 | bounded Japanese candidate enumeration and pre-ranker evaluation | learned ranking, answers, dialogue |
| M3-D | Claude Code Opus 5 | ranker only after M3-C gates pass | truth inference, M4 policy, UI |

Every unit ends at `READY_FOR_INDEPENDENT_REVIEW`. A separate Sol/high review
must accept it before the next unit is opened.

## 2. Fixed semantic boundary

M3 produces typed candidate interpretations. It does not decide truth and does
not call the M1 solver.

```text
Japanese utterance tuple
  -> one validated MeaningCandidateSet
  -> one through k typed MeaningCandidate values
```

The M3-B public value model is fixed as follows:

```python
class M3Error(ValueError): ...
class SourceSpanError(M3Error): ...
class MeaningValidationError(M3Error): ...
class CandidateSetError(M3Error): ...
class MeaningSerializationError(M3Error): ...

class MeaningElementKind(Enum):
    EQUALITY = "equality"
    LITERAL = "literal"
    QUERY = "query"

MeaningElementRef(kind: MeaningElementKind, index: int)

SourceSpan(
    element: MeaningElementRef,
    utterance_index: int,
    start: int,
    end: int,
)

TruthIntent(literal: Literal)
FillerIntent(literal: Literal, target: VariableRef)
MeaningQuery = TruthIntent | FillerIntent

MeaningGraph(
    literals: tuple[Literal, ...],
    equalities: tuple[TypedEquality, ...],
    local_variables: tuple[VariableRef, ...],
    query: MeaningQuery | None,
)

class DiagnosticCode(Enum):
    AMBIGUOUS_PARTICLE_ROLE = "ambiguous_particle_role"
    AMBIGUOUS_REFERENCE = "ambiguous_reference"
    TRUNCATED_NBEST = "truncated_nbest"
    UNRESOLVED_REFERENCE = "unresolved_reference"

class BoundaryRoute(Enum):
    CLARIFICATION = "clarification"
    INCOMPLETE_SEARCH = "incomplete_search"
    READY = "ready"

class ClarificationReason(Enum):
    AMBIGUOUS_PARTICLE_ROLE = "ambiguous_particle_role"
    AMBIGUOUS_REFERENCE = "ambiguous_reference"
    EXACT_TOP_TIE = "exact_top_tie"
    TRUNCATED_NBEST = "truncated_nbest"
    UNRESOLVED_REFERENCE = "unresolved_reference"

MeaningCandidate(
    graph: MeaningGraph,
    log_probability: float,
    source_spans: tuple[SourceSpan, ...],
    unresolved_variables: tuple[VariableRef, ...],
    diagnostics: tuple[DiagnosticCode, ...],
)

MeaningCandidateSet(
    utterances: tuple[str, ...],
    requested_k: int,
    candidates: tuple[MeaningCandidate, ...],
)

meaning_graph_key(graph: MeaningGraph) -> tuple[object, ...]
meaning_graph_sha256(graph: MeaningGraph) -> str
candidate_set_to_bytes(value: MeaningCandidateSet) -> bytes
candidate_set_from_bytes(data: bytes) -> MeaningCandidateSet
```

`MeaningCandidateSet.best_candidate -> MeaningCandidate | None`,
`MeaningCandidateSet.route -> BoundaryRoute`, and
`MeaningCandidateSet.clarification_reasons -> tuple[ClarificationReason, ...]`
are read-only derived properties. They are the only additional public
attributes beyond dataclass fields; the classes expose no mutation helpers or
alternate constructors.

These fields are the complete M3-B semantic surface. Opus must not add a rule,
scope, confidence, answer, factor, embedding, model, or free-form diagnostic
field. Rules, conditionals, quantifiers, corrections, and cross-turn reference
are later contract work.

## 3. Fixed validation semantics

### Source spans

- Indexing uses Python Unicode code-point positions, not UTF-8 bytes or UTF-16
  code units.
- Spans are half-open: `[start, end)`.
- `element` is exactly `MeaningElementRef`. Its `kind` is exactly
  `MeaningElementKind`; its `index` is a built-in non-boolean integer at least
  zero.
- `utterance_index`, `start`, and `end` are built-in non-boolean integers.
- `0 <= utterance_index < len(utterances)` and
  `0 <= start < end <= len(utterances[utterance_index])`.
- The selected substring must contain at least one non-whitespace character.
- Overlap is legal for nested Japanese constructions.
- A candidate has at least one span. Its spans are duplicate-free and arrive in
  ascending `(element.kind.value, element.index, utterance_index, start, end)`
  order; constructors reject rather than silently sort them.
- Literal and equality indexes address the canonical tuples in `MeaningGraph`.
  A present query has the sole reference `(QUERY, 0)`; no other query index is
  valid. Every graph element has at least one span and no span may reference an
  absent element. `MeaningCandidate` validates element coverage;
  `MeaningCandidateSet` validates utterance bounds and nonblank substrings.

No Unicode normalization changes span coordinates. Input normalization is used
only for duplicate auditing outside this value model.

### Meaning graphs

- All collection fields accept tuples only.
- At least one literal, equality, or query is required.
- Duplicate literals and duplicate equalities fail closed; they are not
  silently removed.
- Literals and equalities are stored by a deterministic structural key over
  complete typed wrapper values. Source spans are not part of graph identity.
- Across one graph, each `VarId` maps to exactly one `SortId`, each `SymbolId`
  maps to exactly one `SortId`, and each `PredicateId` maps to exactly one
  complete `PredicateSignature`. Any conflicting reuse fails closed.
- The registry is derived as the exact closure of values used by the graph;
  M3-B stores no separate registry. Unused entries are therefore impossible,
  while signatures and term sorts already participate in graph identity.
- `FillerIntent.target` occurs in exactly one binding of its query literal's
  atom and is
  not declared as a local variable.
- A `TruthIntent` asks about its `Literal`; positive and negative questions
  therefore retain distinct polarity without inventing an evidence state.
- Subject/object, owner/owned, antecedent/anaphor, modifier/head, and
  condition/conclusion are never made commutative.
- Reordering already role-bound sibling bindings remains harmless because M0
  `Atom` canonicalization preserves their role IDs.

M3-B supports factual literals, same-sort equalities, and truth/filler query
intents only. It must reject attempts to smuggle rules, factors, or answers into
these fields.

### Local joins, unresolved variables, and diagnostics

`MeaningGraph.local_variables` declares graph-internal join variables. The
tuple is duplicate-free and arrives in `(sort.value, id.value)` order. Each
declared local variable must occur at least twice across the graph's literals,
equalities, and query; this is an explicit binding declaration, not a guess
from identifier text. A local variable is neither an unresolved reference nor
a filler target.

The expected unresolved-variable set is every graph `VariableRef` except the
declared local variables and the exact `FillerIntent.target`. The candidate
tuple must equal this set and arrives in `(sort.value, id.value)` order. The
query target is wanted information, not a failed reference. Every variable is
therefore classified exactly once as local, requested, or unresolved.

If the unresolved tuple is non-empty, diagnostics must contain
`UNRESOLVED_REFERENCE` or `AMBIGUOUS_REFERENCE`. Diagnostics are a
duplicate-free tuple in enum-value order. They are parser diagnostics only;
they are not truth, posterior probability, or permission to answer.

### N-best probabilities and ties

- `requested_k` is a built-in non-boolean integer from 1 through 8.
- The returned candidate count is from 1 through `requested_k`.
- Every `log_probability` is a built-in finite float and is at most `0.0`.
- Negative zero is rejected. A one-candidate set uses exactly positive `0.0`.
- It is the natural logarithm of probability conditional on the returned
  candidate set, not a factor potential and not world confidence.
- `abs(fsum(exp(log_probability)) - 1.0) <= 1e-12` is required. Values are
  never silently normalized.
- Candidate graphs must be unique.
- Storage order is descending log probability, then canonical graph bytes for
  exact ties. This second key is serialization only; it never breaks a semantic
  tie.
- A `best_candidate` accessor returns the sole exact maximizer or `None` when
  the highest log probability is tied.
- If search was truncated, every returned candidate contains
  `TRUNCATED_NBEST`.

`MeaningCandidate.__post_init__` checks the scalar type, finiteness, sign, and
negative-zero rules immediately: wrong type raises `TypeError`; an invalid
float value raises `CandidateSetError`. `MeaningCandidateSet.__post_init__`
checks normalization, candidate ordering, graph uniqueness, exact ties, and
set-wide truncation consistency. An invalid standalone candidate is never
temporarily permitted.

`TRUNCATED_NBEST` must therefore be present on all candidates or on none; a
mixed set fails closed. M3-B validates this consistency but does not infer from
`len(candidates) == requested_k` whether an unseen candidate existed.

An empty result is a typed generation failure in M3-C, not a valid candidate
set. The exact failure type will be fixed in the M3-C card; Opus must not add it
in M3-B.

## 4. Canonical identity and serialization

Structural keys are exact:

```text
id_key(x)       = (wrapper class name, x.value)
constant_key(x) = ("constant", sort.value, symbol.value)
variable_key(x) = ("variable", sort.value, variable.value)
term_key(x)     = constant_key(x) or variable_key(x)
role_spec_key   = (role.value, sort.value, required)
signature_key   = (predicate.value, tuple(role_spec_key in signature order))
binding_key     = (role.value, term_key(term))
atom_key        = (signature_key, tuple(binding_key in Atom canonical order))
literal_key     = (polarity.value, atom_key)
equality_key    = tuple(sorted((term_key(left), term_key(right))))
truth_query_key = ("truth", literal_key)
filler_query_key= ("filler", literal_key, variable_key(target))
graph_key       = (
  tuple(sorted(literal_key values)),
  tuple(sorted(equality_key values)),
  tuple(local variable keys in required order),
  null or query key,
)
```

Equality is symmetric, so `MeaningGraph` reconstructs each valid equality in
term-key order before sorting the equality tuple. No other directed relation is
reversed. Identifier strings participate only as opaque serialization keys;
their characters never imply a role or meaning.

M3-B serialization uses schema `v3-m3-candidates.1` and UTF-8 canonical JSON:

```python
json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
```

`candidate_set_to_bytes` returns exactly those UTF-8 bytes with no BOM and no
trailing LF. `candidate_set_from_bytes` requires that canonical form: no BOM,
leading space, trailing space, or LF is accepted.

Every float is a canonical `float.hex()` string. Every opaque wrapper is
encoded with its type and complete value; a term also includes its sort. Atom
encoding includes the complete predicate signature, required flags, bindings,
and polarity where applicable. Query variants include an explicit `kind`.

The exact JSON document is:

```text
{
  "schema": "v3-m3-candidates.1",
  "utterances": [string, ...],
  "requested_k": integer,
  "candidates": [
    {
      "graph": {
        "literals": [literal_document, ...],
        "equalities": [equality_document, ...],
        "local_variables": [variable_document, ...],
        "query": null | truth_query_document | filler_query_document
      },
      "log_probability": canonical float.hex string,
      "source_spans": [
        {"element": {"kind": "literal" | "equality" | "query",
                     "index": integer},
         "utterance_index": integer, "start": integer, "end": integer}, ...
      ],
      "unresolved_variables": [variable_document, ...],
      "diagnostics": [DiagnosticCode.value string, ...]
    }, ...
  ]
}

id_document       = {"type": wrapper class name, "value": string}
constant_document = {"type": "ConstantRef", "id": SymbolId document,
                     "sort": SortId document}
variable_document = {"type": "VariableRef", "id": VarId document,
                     "sort": SortId document}
role_spec_document= {"id": RoleId document, "sort": SortId document,
                     "required": boolean}
signature_document= {"id": PredicateId document,
                     "roles": [role_spec_document, ...]}
binding_document  = {"role": RoleId document,
                     "term": constant_document | variable_document}
atom_document     = {"signature": signature_document,
                     "bindings": [binding_document, ...]}
literal_document  = {"atom": atom_document,
                     "polarity": "positive" | "negative"}
equality_document = {"left": term_document, "right": term_document}
truth_query_document = {"kind": "truth", "literal": literal_document}
filler_query_document= {"kind": "filler", "literal": literal_document,
                        "target": variable_document}
```

Every object has exactly the shown keys. Arrays preserve the validated
canonical tuple order. `id_document.type` is limited to the wrapper expected by
its containing field; accepting a different typed ID with the same value is a
format error.

`utterances` is a non-empty tuple. Every item is an exact built-in `str` with
at least one non-whitespace character. Text, whitespace, and Unicode code
points compare exactly after round-trip; `ensure_ascii=True` may escape their
UTF-8 JSON byte representation. No normalization is performed by this value
model.

The decoder must reject duplicate, missing, or extra keys, wrong wrapper tags,
invalid UTF-8/JSON, non-canonical hex floats (including negative zero),
overflow, non-finite values, invalid tuples after reconstruction, and any
object that fails the value-model rules. A valid value round-trips to equality
and byte-identical JSON.

`meaning_graph_sha256(graph)` is lowercase SHA-256 of the canonical graph JSON
with no source span, diagnostic, probability, or incidental statement ID. It
is a storage and split identity only, not semantic similarity.

Opaque-ID alpha-renaming invariance is evaluated separately; it does not make
renamed graphs byte-identical. Tests must apply the same bijection to input and
expected output and compare structure after that bijection.

Exception behavior is fixed. Wrong Python container/scalar/wrapper types passed
directly to constructors raise `TypeError`. Invalid static coordinates or span
target syntax raise `SourceSpanError`. Graph, registry, query, local-variable,
unresolved-variable, diagnostic, or grounding invariants raise
`MeaningValidationError`. Utterance, k, candidate-count, uniqueness, ordering,
probability, tie, or truncation-set invariants raise `CandidateSetError`.
Specifically, an utterance-index/end bound failure or a selected substring that
is blank raises `CandidateSetError`; graph-element reference/coverage failure
raises `MeaningValidationError`.
Encoding/decoding byte, UTF-8, JSON, schema, key, wrapper-tag, and float-format
errors raise `MeaningSerializationError`. After exact documents have been
decoded, constructor invariant errors retain their specified
`SourceSpanError`, `MeaningValidationError`, or `CandidateSetError` type. A
failure raised by an M0 wrapper or value constructor while decoding is wrapped
as `MeaningSerializationError` with the M0 exception chained. A wrong
top-level Python argument type raises `TypeError`. The four specific
errors directly subclass `M3Error`; `M3Error` directly subclasses `ValueError`.

## 5. Future M3-C dataset custody

No M3 dataset is created by M3-B. Before M3-C opens, its card must pin a
manifest and SHA-256 for every input. Each JSONL row must contain:

```text
schema_version
example_id
root_example_id
semantic_family_id
split
utterances
accepted_gold_graphs
gold_source_spans
source_kind
review_status
review_method
review_notes
```

The versioned M3-C manifest, outside each row, also pins
`semantic_registry_sha256`. That commitment covers the permitted sort,
predicate-signature, and role schema; characters in those opaque IDs are never
interpreted by M3-B.

Rules:

- one example per row; no bundled alternatives in a string;
- malformed or unreviewed rows go to `quarantine`;
- an authoring session cannot approve its own gold;
- all surface variants of one meaning share `root_example_id` and the exact
  accepted typed graph IDs;
- `semantic_family_id` is not `meaning_graph_sha256`. It is lowercase SHA-256
  of the alpha-normalized family document defined below; probabilities, spans,
  diagnostics, and review metadata are excluded;
- split the whole root/family group before generating descendants;
- normalized input, root, and semantic family overlap are zero across
  train/dev-tune/dev-eval;
- frozen, blind, internal, consumed, and v2 evaluation gold remain unopened;
- no paid API call occurs without a separate explicit user instruction.

Input duplicate normalization is fixed as Unicode NFKC, line-ending conversion
to LF, each whitespace run collapsed to one ASCII space, and outer whitespace
removed. It is an audit key only; span validation always uses the unmodified
utterance.

Semantic-family alpha normalization preserves `SortId`, `PredicateId`,
`RoleId`, signatures, polarities, graph topology, query kind, and the
local/requested/unresolved variable classification. It renames only
`SymbolId` and `VarId`, independently within each sort and category. For every
legal bijection to consecutive labels `c0..` and `v0..`, serialize the accepted
graph set with the M3 graph-document rules, sort graph documents by canonical
bytes, and choose the lexicographically smallest resulting JSON byte string.
The family ID is SHA-256 of that minimum. M3-C must impose a fixed maximum
symbol/variable count before using this exhaustive definition; exceeding it
is quarantine, never a heuristic fallback. Thus entity renaming cannot cross
splits while predicate or role changes remain different families.

## 6. Future M3-C and M3-D gates

M3-C fixes `k = 4` and performs no learning. Before any M3-D ranker work:

```text
candidate validation rate                100%
source-span grounding rate               100%
dev-eval normalized/root/family overlap  0
oracle@4 graph match                      100%
role-swap separation                      100%
particle-preserving permutation match    100%
negation polarity match                   100%
ordered-path preservation                 100%
ambiguous local anaphora                  multiple candidates or unresolved
```

The later M3-C card must replace the last alternative with one fixed expected
outcome per fixture and must pin these denominators before generation:

```text
generation success = valid CandidateSet count / all input examples
candidate validity = valid returned candidates / all attempted candidates
element grounding  = graph elements with at least one valid SourceSpan /
                     all returned graph elements
oracle@4           = examples containing an accepted gold graph /
                     all input examples
```

Exact fixture counts, hashes, Japanese constructions, and denominators must be
fixed in the separate M3-C card before generation. If oracle@4 is below 100%,
M3-D remains closed; do not train around an unreachable gold graph.

M3-D may rank only already valid candidates. Parser probability, world
uncertainty, N/T/F/B evidence, and M1 factor potentials remain separate. A
ranker score can never repair an invalid type, decide truth, or directly answer.
TPR use is forbidden unless the independent M2 acceptance explicitly permits
it and a later card defines an M3 registry that is not the fixed synthetic M2
registry. Phase-VSA is not eligible for directional M3 role binding.

## 7. Clarification and Trace boundary

M3 reports ambiguity and unresolved references; it does not choose a user-facing
clarification threshold or render a response. That policy belongs to M4.

For M3, “Trace grounding” means only that every returned graph has validated
element-targeted source spans covering every literal, equality, and query. It
does not
mean an M1 inference Trace has already run. Factor compilation and inference
remain downstream.

The structural route is derived without a learned threshold. Let `top` be all
exact maximizers of `log_probability`:

```text
INCOMPLETE_SEARCH:
  every candidate contains TRUNCATED_NBEST

CLARIFICATION:
  len(top) > 1, or a top candidate has unresolved variables, or a top
  candidate has AMBIGUOUS_PARTICLE_ROLE, AMBIGUOUS_REFERENCE, or
  UNRESOLVED_REFERENCE

READY:
  otherwise
```

Incomplete search takes precedence over clarification. Reasons are unique and
returned in `ClarificationReason.value` order. Incomplete search returns only
`TRUNCATED_NBEST`. Clarification adds `EXACT_TOP_TIE` iff `len(top) > 1`, adds
`UNRESOLVED_REFERENCE` iff any top candidate has unresolved variables, and
adds each ambiguity/reference diagnostic present on a top candidate. Ready
returns an empty tuple. They are not serialized. M3-C must later define a typed generation-
failure envelope, and M3-D may add calibrated ranking uncertainty. Soft margin
or entropy thresholds, question selection, and Japanese rendering remain M4
work.

## 8. Protected boundary

M3 code and fixtures may not import, read, derive from, or modify:

- any v2 source, dataset, evaluation, prompt, model, or result;
- frozen, blind, internal, consumed, or release-gate artifacts;
- the historical vector package;
- M1 solver/factor/result modules during M3-B;
- M2 representation modules during M3-B or M3-C.

Any need to cross one of these boundaries stops the task for a new Sol/high
contract decision.
