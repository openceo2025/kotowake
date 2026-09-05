# KOTOWAKE V3 Mathematical Core Contract

Status: normative, version `v3-math-core.1` (2026-09-05)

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
EvidenceVar(id, atom, domain: (N, T, F, B))
GraphVar = ValueVar | EvidenceVar
AssignmentValue = SymbolId | EvidenceState
```

This separation prevents an entity value from being assigned to a truth-state
variable. Empty domains and duplicate variable IDs are invalid.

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

`dog_1 = name_1` is a type error when `dog_1` has sort `Entity` and `name_1`
has sort `Name`. A high embedding similarity cannot override this error.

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
copies of evidence.

## 8. Factor graph and exact inference

M1 represents every factor with non-negative potential `psi`. Implementation
uses `log(psi)`; impossible cells use negative infinity. Factor products become
log-potential sums.

```text
TableFactor(
  id,
  scope: tuple[VarId, ...],
  log_potential: tuple[float, ...],
  origin: FactorOrigin,
)
```

The number of cells MUST equal the product of the registered domain sizes in
scope order. A factor MUST reject repeated variables, unregistered variables,
NaN, positive infinity, and shape mismatches. Negative infinity is permitted
only to represent a zero-potential cell.

Hard typed equality uses:

```text
psi_eq(x,y) = 1 if x == y, otherwise 0
```

A soft equality factor, when explicitly requested, may use:

```text
psi_soft_eq(x,y) = exp(-lambda * indicator(x != y))
```

The solver MUST compute normalized marginals over finite domains using stable
log-sum-exp. It MUST expose an explicit `max_assignments` limit. Exceeding the
limit raises `StateSpaceTooLarge`; it MUST NOT silently switch to approximation.

If every complete assignment has zero weight, return
`NoConsistentAssignment`. The evidence state `B` alone is not this error.

## 9. Queries, ambiguity, and clarification

A truth query asks for the four-state distribution of an atom. A value query
asks for the distribution of a typed variable.

```text
TruthQuery(atom)
ValueQuery(variable)

Posterior(
  domain,
  probabilities,
  map_value,
  entropy,
  margin,
)
```

The posterior is the complete answer. MAP is only its leading candidate. A
later policy may answer directly only when a separately versioned confidence
contract is met. Otherwise it returns `NEEDS_CLARIFICATION` and identifies the
variable whose resolution would most reduce uncertainty. Thresholds are policy,
not solver semantics, and are not chosen in M0 or M1.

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

Every result MUST retain:

- the query and returned distribution;
- factor IDs used in inference;
- each factor's source and mode;
- relevant assignments or contributions;
- whether reasoning was deductive, observational, probabilistic, or abductive;
- uncertainty, conflict, and any clarification decision.

The renderer may verbalize only information present in this Trace.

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
- two unresolved dogs produce an ambiguous posterior, not a guessed answer;
- 100 small-probability factors do not underflow;
- contradictory positive and negative evidence produces `B`, not explosion;
- a genuinely unsatisfiable hard constraint raises `NoConsistentAssignment`;
- state-space overflow fails explicitly;
- Trace identifies every factor used.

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
