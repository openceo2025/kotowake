# KOTOWAKE V3 Mathematical Core Contract

Status: normative, version `v3-math-core.3` (2026-09-06)

> Scope note (2026-09-09): This remains the contract for existing M0/M1 and
> the historical M2 experiment, not the active research roadmap.
> [Research plan](research-plan.md) supersedes old milestone dependencies and
> mandatory representation selection for new R-tasks. New connection semantics
> receive a separate contract; the equations and existing APIs below are not
> changed by this planning reset.

This document fixes the meaning of the first V3 implementation. The key words
MUST, MUST NOT, SHOULD, and MAY are normative. A coding agent may implement this
contract, but may not reinterpret it.

## 1. Problem statement

Given utterances `u_1, ..., u_t`, construct a distribution over a finite set of
typed latent variables `Z` and answer a typed query `Q`.

```text
P(Z | u_1:t) = (1 / zeta) * product_j psi_j(Z_scope(j); u_1:t)
```

Each `psi_j` is a non-negative factor. The answer to a question is the marginal,
not merely the most convenient globally consistent story:

```text
P(Q = q | u_1:t) = sum over Z without Q of P(Z | u_1:t)
```

The system returns:

1. the marginal distribution and its MAP candidate;
2. uncertainty, contradiction, and ambiguity information;
3. the factors used in the result;
4. a clarification request when the answer is not sufficiently identified.

It MUST NOT maximize “the number of true propositions.” It MUST NOT let a
language model directly declare the logical answer.

## 2. Separate mathematical spaces

V3 uses multiple spaces because one undifferentiated vector cannot safely
represent identity, grammatical role, truth, scope, and uncertainty.

| Space | Objects | Purpose |
|---|---|---|
| lexical observation | tokens, chunks, surface spans | evidence from Japanese input |
| entity/value | individual entities and attribute values | variable domains |
| concept | unary predicates or regions over entities | category membership |
| relation | typed predicates | ownership, naming, transfer, comparison |
| role | subject, object, recipient, direction, and other argument labels | role-filler binding |
| evidence | `N`, `T`, `F`, `B` and distributions over them | support, denial, ignorance, conflict |

Identifiers in the core are opaque. Their string representation is for storage
and debugging only. Core logic MUST NOT tokenize, stem, translate, or infer
meaning from identifier text.

## 3. Required types

The implementation MUST provide immutable, hashable equivalents of the
following types. Names may be changed only by a contract revision.

```text
SortId, SymbolId, VarId, RoleId, PredicateId, FactorId, SourceId

SortDef(id, parents)
ConstantRef(id: SymbolId, sort: SortId)
VariableRef(id: VarId, sort: SortId)
Term = ConstantRef | VariableRef

RoleSpec(id: RoleId, sort: SortId, required: bool = True)
PredicateSignature(id: PredicateId, roles: tuple[RoleSpec, ...])
Binding(role: RoleId, term: Term)
Atom(signature: PredicateSignature, bindings: tuple[Binding, ...])
Literal(atom: Atom, polarity: POSITIVE | NEGATIVE)

TypedEquality(left: Term, right: Term)
FactorOrigin(source_id, mode, dependence_group)
```

`Atom` MUST canonicalize bindings by role identifier after validation. It MUST
reject duplicate roles, unexpected roles, missing required roles, and sort
mismatches. Canonicalization makes the enumeration order of role-bound siblings
irrelevant without erasing the roles themselves.

`TypedEquality` MUST reject unlike sorts. Category membership, subclassing,
ownership, naming, and similarity MUST NOT be encoded as equality.

M1 adds two distinct variable kinds:

```text
ValueVar(id, sort, domain: tuple[SymbolId, ...])
EvidenceVar(id, atom)
GraphVar = ValueVar | EvidenceVar
AssignmentValue = SymbolId | EvidenceState
```

This separation prevents an entity value from being assigned to a truth-state
variable. A value domain is a non-empty, duplicate-free tuple whose declared
order is retained as the corresponding factor-table axis. An evidence
variable's domain is fixed, and only fixed, as `(N, T, F, B)`. A
`FactorGraph` is the variable registry: variable IDs are unique across both
kinds, and at most one `EvidenceVar` may refer to a given canonical `Atom`.
Variables are canonicalized by `VarId.value`; domain order is never sorted.

## 4. Individuals, concepts, and equality

The sentence “a dog is a mammal” normally expresses inclusion:

```text
for every x: Dog(x) -> Mammal(x)
```

or equivalently a declared concept inclusion `Dog <= Mammal`. It does not mean
the concept identity `Dog = Mammal`.

The surface word `犬` may denote a concept or, in context, an individual. The
Japanese boundary therefore proposes typed candidates. It MUST NOT use the
surface string itself as the core object.

Examples:

```text
Dog(dog_1)                         # concept membership
Owns(owner=person_1, owned=dog_1) # relation between individuals
NameOf(entity=dog_1, name=name_1) # typed attribute relation
Dog <= Mammal                     # concept inclusion
```

`dog_1 = name_1` is a type error when `dog_1` has sort `Entity` and
`name_1` has sort `Name`. A high embedding similarity cannot override this
error. M1 consumes already compiled finite tables. Concept-inclusion rules and
the compiler that creates factors from `TypedEquality` or rules belong to a
later task.

## 5. Role binding and vector representation

A vector space has addition and scalar multiplication; it does not by itself
define the semantic “multiplication” needed here. V3 separates three operations.

### 5.1 Directional role-filler binding

For later M2 experiments, an atom MAY be encoded with a tensor-product
representation:

```text
phi(atom) = e(predicate) tensor r_pred
          + sum over roles i of e(filler_i) tensor e(role_i)
```

`tensor` is directional role-filler binding. In general,
`filler tensor role != role tensor filler`. Subject/object swapping therefore
changes the representation.

### 5.2 Commutative aggregation

The sum of already role-bound terms is commutative and associative. Thus
changing the enumeration order of `(subject=太郎, object=本, recipient=花子)`
does not change the atom when all role labels and dependencies remain intact.

### 5.3 Commutative factor combination

Factor potentials combine by multiplication. Their list order is irrelevant.
This algebraic factorization does not grant permission to duplicate one
evidence source as if it were independent: source dependence is tracked by
`dependence_group`. The variables inside each factor, their types, and their
directed semantic relations are not erased.

### 5.4 What is not commutative

The following MUST retain direction, path, order, or scope:

- condition versus conclusion;
- owner versus owned entity;
- subject versus object or recipient;
- nested possession and relative-clause paths;
- negation and quantifier scope;
- antecedent versus anaphoric reference;
- correction and source chronology.

“Japanese permits word-order variation” licenses permutation invariance only
after the same dependency and particle roles have been recovered. It does not
license a bag of words or universal word-order invariance.

Vector representations are candidate-search and ranking machinery. They MUST
NOT be the final authority for type validity, equality, negation, or truth.

### 5.5 Fixed M2 role-binding experiment

M2 is a bounded representation experiment, not a learned language model and
not an extension of M1 inference. It encodes only a validated M0 `Atom` whose
bindings contain `ConstantRef` values. `VariableRef`, `Literal`, evidence,
negation, rules, paths, scope, time, factor potentials, queries, and dialogue
state are deliberately outside M2. An unsupported term fails closed; it is not
silently stringified or embedded.

M2 further restricts its input to two through seven required roles from its
fixed registry, each with one `ConstantRef` of the registry's one shared sort.
Optional, missing, unknown, duplicate, or non-constant bindings are outside
the experiment. This gives both arms the same defined recovery question; it
does not redefine the broader M0 `Atom` contract.

The experiment has two arms, the same synthetic atoms, the same candidate
pools, seeds `(0, 1, 2)`, and the same encoded-atom budget of exactly 4,096
real binary64 scalars. No arm trains, tunes, or learns a parameter. The
"train" fixture partition exists only to establish a shared known-token pool;
the held-out partition measures new combinations of those same opaque tokens.
It is not evidence of language generalization.

Every vector key is a typed opaque token:

```text
(predicate, PredicateId)
(role, RoleId)
(constant, SortId, SymbolId)
(predicate_slot, fixed singleton)
```

Namespaces are part of identity. Thus a `RoleId`, `PredicateId`, and `SymbolId`
with the same printable value are three different tokens. Registry order may
use the complete wrapper values for deterministic storage, but code generation
MUST NOT inspect substrings, characters, morphology, Japanese text, or lexical
similarity. There is no opaque-ID-renaming invariance requirement for vector
payloads; only reproducibility under the same registry and seed is required.

#### M2-A: exact tensor-product reference arm

The reference arm has seven role slots and one predicate slot:

```text
role slots       7
predicate slot   1
slot count       S = 8
filler dimension F = 512
payload          F * S = 4,096 real binary64 scalars
```

For each seed, one deterministic permutation of all 512 coordinate indexes
assigns every registered predicate or constant token a different one-hot vector
`e_s(k)` in `R^512`: make the canonical sequence of all predicate tokens, then
all constant tokens, and map its ordinal to the same ordinal of that one
permutation. Its exact local seed is the unsigned big-endian value of the first
eight bytes of `SHA-256(ASCII("v3-m2-tpr.1|{seed}"))`; instantiate
`random.Random` with that integer, shuffle `list(range(512))`, and use no
process-global randomness. The role basis is the fixed eight-dimensional one-hot basis,
with predicate in slot 0 and the seven role IDs in canonical `RoleId.value`
order in slots 1 through 7.
For an atom, the row-major `512 x 8` matrix is exactly:

```text
M = e_s(predicate) outer r_pred
  + sum_i e_s(filler_i) outer r(role_i)
```

The left axis is filler/predicate and the right axis is role. The reverse
`r(role) outer e_s(filler)` has shape `8 x 512` and is not an encoding of the
same object. Contracting the stored matrix with a registered role basis must
recover the exact one-hot filler code without cross-talk. Because an M0 `Atom`
has one binding per role, the sum is commutative only after these directed
outer products have been formed.

#### M2-B: legacy phase-VSA comparison arm

The comparison arm reproduces only the old phase-VSA algebra in a new V3
module. It MUST NOT import `src/kotowake/vector/`, `AstEncoder`, `Codebook`,
JIR, or any old ranker. It has 2,048 complex coordinates, hence exactly 4,096
real binary64 scalars. A deterministic SHA-256 counter stream maps each typed
opaque token and seed to a unit-phasor code `c_s(k)`. For coordinate `d`, hash
the ASCII bytes of
`"v3-m2-phase-vsa.1|{seed}|{namespace}|{ordinal}|{d}"`; interpret
the first eight digest bytes as an unsigned big-endian integer, divide by
`2**64`, multiply by `math.tau`, and use `(cos(angle), sin(angle))`.

The namespace is exactly one of `predicate`, `role`, `constant`, and
`predicate_slot`; its ordinal is its zero-based index in the canonical registry
sequence, except for the singleton predicate slot whose ordinal is `0`.
Namespace is included in the hash, so equal ordinals in separate namespaces are
not equal tokens.

```text
bind(a, b) = componentwise complex multiplication
unbind(h, a) = h * conjugate(a)
h = bind(c_s(predicate), c_s(predicate_slot))
  + sum_i bind(c_s(filler_i), c_s(role_i))
```

Components are bundled in canonical token order so input binding permutations
produce byte-identical payloads. Candidate recovery uses normalized real
Hermitian similarity after unbinding and is an approximate diagnostic: bundled
terms create cross-talk. `bind(a, b) == bind(b, a)` in this arm. Typed
role-labelled atom encodings can still distinguish a role swap, but the binary
binding itself is not directional and cannot qualify as the directional M3
role-binding representation.

#### M2 measurements and authority boundary

Both arms must report raw per-seed counts for byte-exact binding permutation
invariance, role-swap separation, predicate and filler unique-top-1 recovery,
correct-item margin, serialized round-trip, and separate-process
reproducibility. Tensor contraction error is also reported. A tie is a failed
top-1 recovery, never a lexical-order answer. Cosine, norm, margin, and
unbinding are measurements only: they MUST NOT become a truth value,
probability, evidence state, factor potential, missing-premise decision, or
Japanese answer.

The tensor arm is eligible for later candidate-search use only if every fixed
M2 hard gate passes at every seed. If it fails, M2 is blocked; the phase-VSA
arm is not an automatic fallback. The implementation task only records its
measurements as `ready for independent review`. A separate Sol/high review
accepts or rejects M2 and decides whether its eligible tensor representation
may be used in M3.

## 6. Four evidence states

Every proposition has a deterministic evidence state in the four-element set:

```text
N = (0, 0)  # neither supported nor denied: unknown
T = (1, 0)  # supported only
F = (0, 1)  # denied only
B = (1, 1)  # both supported and denied: contradiction
```

Negation swaps the coordinates:

```text
neg(N)=N, neg(T)=F, neg(F)=T, neg(B)=B
neg(neg(x)) = x
```

Evidence join is coordinate-wise Boolean maximum. It is commutative,
associative, idempotent, and has `N` as its identity.

Negation MUST NOT be implemented as `-embedding`. `B` is a valid contradictory
evidence state; it is not a solver crash and it does not license arbitrary
conclusions.

## 7. Uncertain belief over evidence states

Continuous uncertainty is represented by a distribution over the four states:

```text
Belief4 = (p_N, p_T, p_F, p_B)
p_i >= 0
p_N + p_T + p_F + p_B = 1
```

The constructor MUST reject negative, non-finite, or incorrectly normalized
values; it MUST NOT silently normalize them. M0 uses an absolute sum tolerance
of `1e-12`.

Negation is:

```text
neg(p_N, p_T, p_F, p_B) = (p_N, p_F, p_T, p_B)
```

Derived display values are:

```text
positive support = p_T + p_B
negative support = p_F + p_B
ignorance        = p_N
conflict         = p_B
```

These two support values are summaries, not a complete probability state.
Parser confidence, world uncertainty, contradictory evidence, and fuzzy
concept membership MUST remain distinct fields or variables.

When two sources are explicitly independent, their evidence states combine by
the join convolution:

```text
P(X join Y = z) = sum over x,y where x join y = z of P(X=x)P(Y=y)
```

Factors with the same `dependence_group` MUST NOT be multiplied as independent
copies of evidence. M1 has no mathematically justified generic operator for
combining such dependent factors. It therefore rejects a graph containing two
or more factors with the same group. A caller must first represent correlated
evidence as one explicit joint `TableFactor`. The group is a safety
declaration, not an aggregation instruction.

## 8. Factor graph and exact inference

M1 represents every factor with a non-negative potential `psi`.
Implementation stores `log(psi)`; impossible cells use `-math.inf`.
Factor products become log-potential sums.

```text
TableFactor(
  id: FactorId,
  scope: tuple[VarId, ...],
  log_potential: tuple[float, ...],
  origin: FactorOrigin,
)

FactorGraph(
  variables: tuple[GraphVar, ...],
  factors: tuple[TableFactor, ...],
)
```

The responsibility boundary is fixed:

- `TableFactor` validates its wrappers, tuple structure, duplicate scope
  variables, and cells. A cell must be a built-in `float`, and it must be
  finite or exactly `-math.inf`. Integers, booleans, NaN, and
  `+math.inf` are invalid. Finite positive log potentials are valid.
- `FactorGraph` owns the variable registry and therefore validates duplicate
  variable IDs, duplicate evidence atoms, duplicate factor IDs, duplicate
  dependence groups, unregistered scope variables, and table shape.
- Variables and factors are canonicalized by their opaque ID values. A
  factor's `scope`, every variable's `domain`, and the potential cells are
  not reordered.

The table is flat row-major in `scope` order; the final scope variable changes
fastest. For domains of sizes `(d_0, ..., d_n)`, an assignment index is built
left to right as `index = index * d_i + position_i`. A zero-arity factor is
valid and has exactly one cell. A graph may have no factors, in which case its
variables have an explicit uniform marginal; an `EvidenceVar` is not
implicitly fixed to `N`.

Hard equality or any other deterministic relation may be represented by a
caller-created table with zero log potential on allowed cells and
`-math.inf` elsewhere. M1 does not provide a rule, equality, concept, or
Japanese compiler, nor a generic soft-equality builder.

`infer_exact(graph, query, *, max_assignments)` is the only M1 inference
entry point. Here “exact” means complete enumeration of a finite state space
with no approximation, sampling, pruning, or silent algorithm switch. It does
not claim exact real-number arithmetic: computation uses IEEE-754 binary64 in
log space.

`max_assignments` is a required keyword-only positive integer; booleans are
invalid. The product of every registered domain size is computed before
enumeration. A value greater than the limit raises `StateSpaceTooLarge`; a
value equal to the limit is allowed.

The solver enumerates variables in canonical registry order. For a complete
assignment it rejects the assignment if any factor cell is `-math.inf`;
otherwise it sums factor logs with `math.fsum`. Marginalization and
normalization use stable log-sum-exp over finite weights. A non-finite result
from finite inputs raises `NumericalInferenceError`.

If every complete assignment has zero weight, the solver raises
`NoConsistentAssignment`. The evidence state `B` is an ordinary domain
value and alone is never this error.

## 9. Queries, ambiguity, and clarification

A truth query asks for the four-state distribution of an atom. A value query
asks for the distribution of a typed variable.

```text
TruthQuery(atom)
ValueQuery(variable)

Posterior(
  variable_id,
  domain,
  probabilities,
)
```

For a `TruthQuery`, the graph resolves the single `EvidenceVar` whose atom
equals the query atom. Zero matches are `UnknownQuery`; multiple matches are
prevented when the graph is constructed. For a `ValueQuery`, the complete
`ValueVar` supplied by the query must equal the registered variable with that
ID. M1 does not infer a query target from identifier text.

The posterior validates a non-empty, duplicate-free domain and a finite,
non-negative probability tuple of the same length whose sum is within absolute
tolerance `1e-12` of one. It exposes:

```text
maximizers = every domain value whose probability equals the exact maximum
map_value  = the sole maximizer, or None when the maximum is tied
entropy    = -sum(p * ln(p)), in natural-log nats, with 0 * ln(0) = 0
margin     = largest probability minus second largest; 1.0 for a singleton
```

No approximate tie threshold and no identifier-order tie-break enter M1. The
posterior is the complete answer. M1 reports ambiguity numerically but never
chooses `NEEDS_CLARIFICATION`, a direct-answer threshold, or a Japanese
response; those are later policy decisions.

## 10. Canonical dog-name example

The user's intended pattern is represented without treating `犬` or a name as a
reserved word:

```text
Dog(dog_1)
Owns(owner=person_1, owned=dog_1)
NameOf(entity=person_1, name=name_haru)
SameName(left=person_1, right=dog_1)

Rule:
  SameName(x,y) AND NameOf(x,n) -> NameOf(y,n)

Query:
  NameOf(entity=dog_1, name=?name)
```

Exact inference gives `P(?name=name_haru)=1` in the deterministic single-dog
case. If ownership leaves two dogs equally possible, the system MUST expose the
ambiguous distribution and ask which dog is meant. It MUST NOT fabricate one.

Renaming every opaque ID while preserving the graph is a metamorphic test: the
posterior must be identical up to the same renaming.

## 11. Trace contract

Successful M1 inference returns an immutable `InferenceResult(posterior,
trace)`. The trace MUST contain:

- the query, resolved variable ID, and returned posterior;
- every factor exactly once in `FactorId.value` order;
- for every factor, its ID, scope, source, mode, and dependence group;
- for every query-domain value, its unnormalized log marginal, normalized
  probability, and number of feasible complete assignments;
- total complete-assignment count, finite-assignment count, and log partition;
- the fixed algorithm identifier `exact_enumeration.v1`;
- the unique reasoning modes, deterministically ordered by enum value.

The trace is aggregate: M1 does not retain a potentially huge list of every
complete assignment. `NoConsistentAssignment` retains the attempted
assignment count and every considered factor ID. M1 does not serialize this
trace or render Japanese. A later renderer may verbalize only information
present in the trace.

## 12. Milestone invariants

### M0

- double negation holds for every evidence state and every `Belief4`;
- join obeys commutativity, associativity, idempotence, and identity;
- role-bound sibling order does not affect `Atom` equality or hashing;
- subject/object swapping produces a different atom;
- missing, duplicate, unexpected, and wrongly sorted bindings fail closed;
- unlike-sort equality fails closed;
- display-label changes do not alter core identity or inference behavior;
- the implementation uses only the Python standard library.

### M1

- factor list permutations produce the same marginal within `1e-12`;
- the single-dog name example has posterior 1.0 for the entailed name;
- two unresolved dogs produce a `0.5/0.5` posterior, two maximizers, and
  `map_value=None`, not a guessed answer;
- 100 small-probability factors do not underflow;
- contradictory positive and negative evidence produces `B`, not explosion;
- a genuinely unsatisfiable hard constraint raises `NoConsistentAssignment`;
- state-space overflow fails explicitly;
- Trace identifies every factor used;
- renaming opaque IDs while preserving graph structure changes no numerical
  result after applying the same renaming to the output.

### M2

- all permutations of role-bound siblings produce the same vector;
- subject/object swapping changes the vector;
- contraction with orthogonal role bases recovers fillers on synthetic data;
- seed and serialization are reproducible;
- failure stops the vector experiment before learned HRR-style variants.

### M3

- particle-preserving chunk permutations yield the same meaning graph;
- subject/object changes yield a different graph;
- negation maps through the evidence operator;
- possession and relative-clause paths remain ordered;
- ambiguous anaphora yields multiple candidates or unresolved variables;
- candidate validity, oracle-at-k, semantic-family isolation, and Trace grounding
  gate any ranker training;
- frozen v2 evaluation data remains unopened.

## 13. Prohibited shortcuts

- editing `src/kotowake/nlp/converter.py` to make V3 examples pass;
- using surface-word dictionaries inside the V3 core;
- equating strings, embeddings, concepts, and individuals;
- treating cosine similarity as truth;
- implementing negation as `-v`;
- assuming `p_F = 1 - p_T` while `N` and `B` exist;
- mapping unknown to false;
- allowing contradiction to prove arbitrary propositions;
- making every word-order permutation invariant;
- reducing an ordered ownership or modifier path to a bag;
- multiplying duplicated dependent evidence as independent;
- returning a direct answer without typed graph, factors, and Trace;
- using evaluation gold to generate candidates;
- introducing PyTorch, an LLM, or Japanese-specific code in M0/M1;
- silently changing a test expectation or numerical tolerance.

Any required change to this document is a contract task for a separate
Sol/high review. It is not an implementation detail.
