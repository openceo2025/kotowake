"""Deterministic generation, custody, and loading of the M3-C fixture corpus.

Gold here is generation-side ground truth: a row's roles come from the fixed
spec table, never from parsing its surface. The generator assembles surfaces
and graphs with its own code and never calls the enumerator, so a metric can
compare two independently produced structures.

The corpus is a version-controlled fixture. It never reads or writes ``/data/``,
which is both gitignored and protected v2 territory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import itertools
import json
import unicodedata

from kotowake.v3.core.types import (
    Atom,
    Binding,
    ConstantRef,
    Literal,
    Polarity,
    RoleId,
    SymbolId,
    TypedEquality,
    VarId,
    VariableRef,
)

from kotowake.v3.semantics import (
    FillerIntent,
    MeaningElementKind,
    MeaningElementRef,
    MeaningGraph,
    SourceSpan,
    TruthIntent,
    meaning_graph_sha256,
)
from kotowake.v3.semantics.serialization import graph_canonical_bytes

from kotowake.v3.japanese.registry import (
    ANAPHOR,
    INTERROGATIVES,
    LINK,
    OWNED,
    OWNER,
    POSSESSION_PREDICATE,
    PREDICATE_FORMS,
    QUESTION_MARKER,
    SORT,
    constant,
    registry_sha256,
    signature,
)

SCHEMA_VERSION = "v3-m3c-corpus.1"
SPLITS: tuple[str, ...] = ("train", "dev_tune", "dev_eval")
MAXIMUM_FAMILY_SYMBOLS = 5
MAXIMUM_FAMILY_VARIABLES = 3

ONE_READING = "one_reading"
TWO_READINGS_TIED = "two_readings_tied"
TWO_READINGS_RANKED = "two_readings_ranked"
UNRESOLVED_REFERENCE = "unresolved_reference"


class CorpusError(ValueError):
    """Raised when a corpus row cannot be generated or validated."""


class QuarantineError(CorpusError):
    """Raised when a row exceeds the fixed exhaustive family bound."""


@dataclass(frozen=True, slots=True)
class RelativeSpec:
    """An embedded clause and the role its head noun leaves open."""

    predicate_form: str
    chunks: tuple["ChunkSpec", ...]
    gap_role: str


@dataclass(frozen=True, slots=True)
class ChunkSpec:
    """One surface chunk and the role the generator assigned it."""

    noun: str
    particle: str
    role: str
    owner: str | None = None
    relative: RelativeSpec | None = None


@dataclass(frozen=True, slots=True)
class ExampleSpec:
    """One fixed corpus row before rendering."""

    root: str
    phenomenon: str
    expected: str
    predicate_form: str
    chunks: tuple[ChunkSpec, ...]
    question: bool = False
    role_variants: tuple[tuple[str, ...], ...] = ()
    antecedents: tuple[str | None, ...] = (None,)
    order: tuple[int, ...] = ()
    control: tuple[str, ...] = ()

    def rendering_order(self) -> tuple[int, ...]:
        """Surface order of the chunks; roles never depend on it."""
        if not self.order:
            return tuple(range(len(self.chunks)))
        if sorted(self.order) != list(range(len(self.chunks))):
            raise CorpusError("a rendering order must be a permutation of the chunks")
        return self.order

    def accepted_role_variants(self) -> tuple[tuple[str, ...], ...]:
        if self.role_variants:
            return self.role_variants
        return (tuple(chunk.role for chunk in self.chunks),)


@dataclass(slots=True)
class _Surface:
    """A surface being assembled, with the offset of every emitted piece."""

    text: str = ""
    marks: dict[str, tuple[int, int]] = field(default_factory=dict)

    def emit(self, piece: str, tag: str | None = None) -> None:
        start = len(self.text)
        self.text += piece
        if tag is not None:
            self.marks[tag] = (start, len(self.text))


def _render(spec: ExampleSpec) -> _Surface:
    surface = _Surface()
    for position in spec.rendering_order():
        chunk = spec.chunks[position]
        if chunk.owner is not None:
            surface.emit(chunk.owner)
            surface.emit(LINK, f"modifier:{position}")
            surface.emit(chunk.noun, f"head:{position}")
        elif chunk.relative is not None:
            for embedded in chunk.relative.chunks:
                surface.emit(embedded.noun)
                surface.emit(embedded.particle)
            surface.emit(chunk.relative.predicate_form, f"modifier:{position}")
            surface.emit(chunk.noun, f"head:{position}")
        elif chunk.noun == ANAPHOR:
            surface.emit(chunk.noun, f"anaphor:{position}")
        else:
            surface.emit(chunk.noun)
        surface.emit(chunk.particle)
    surface.emit(spec.predicate_form, "main")
    if spec.question:
        surface.emit(QUESTION_MARKER)
    return surface


def _atom(predicate: str, bindings: dict[str, ConstantRef | VariableRef]) -> Atom:
    return Atom(
        signature(predicate),
        tuple(Binding(RoleId(role), term) for role, term in bindings.items()),
    )


def _variable(position: int) -> VariableRef:
    return VariableRef(VarId(f"v{position}"), SORT)


def _needs_variable(chunk: ChunkSpec) -> bool:
    return (
        chunk.owner is not None
        or chunk.relative is not None
        or chunk.noun == ANAPHOR
        or chunk.noun in INTERROGATIVES
    )


def _control_graph(
    graph: MeaningGraph, control: tuple[str, ...], main_predicate: str
) -> MeaningGraph:
    """A structurally adjacent graph the enumerator must never produce."""
    if not control:
        raise CorpusError("a control requires a kind")
    kind = control[0]
    if kind == "polarity":
        return _map_literals(graph, _flip_polarity, main_predicate, on_main=True)
    if kind in ("main_roles", "path_roles"):
        left, right = control[1], control[2]

        def transform(item: Literal) -> Literal:
            return _exchange_roles(item, left, right)

        return _map_literals(
            graph, transform, main_predicate, on_main=kind == "main_roles"
        )
    raise CorpusError(f"unknown control kind: {kind}")


def _flip_polarity(item: Literal) -> Literal:
    other = Polarity.NEGATIVE if item.polarity is Polarity.POSITIVE else Polarity.POSITIVE
    return Literal(item.atom, other)


def _exchange_roles(item: Literal, left: str, right: str) -> Literal:
    bindings = {binding.role.value: binding.term for binding in item.atom.bindings}
    if left not in bindings or right not in bindings:
        raise CorpusError("a role control names a role this literal does not bind")
    bindings[left], bindings[right] = bindings[right], bindings[left]
    return Literal(_atom(item.atom.signature.id.value, bindings), item.polarity)


def _map_literals(
    graph: MeaningGraph, transform, main_predicate: str, on_main: bool
) -> MeaningGraph:
    """Transform the main clause literal, or every modifier literal."""

    def is_main(item: Literal) -> bool:
        return item.atom.signature.id.value == main_predicate

    if on_main and graph.query is not None:
        query = graph.query
        changed = transform(query.literal)
        replacement: TruthIntent | FillerIntent = (
            FillerIntent(changed, query.target)
            if isinstance(query, FillerIntent)
            else TruthIntent(changed)
        )
        return MeaningGraph(graph.literals, graph.equalities, graph.local_variables, replacement)
    selected = [item for item in graph.literals if is_main(item) is on_main]
    if not selected:
        raise CorpusError("a control found no literal to transform")
    return MeaningGraph(
        tuple(transform(item) if is_main(item) is on_main else item for item in graph.literals),
        graph.equalities,
        graph.local_variables,
        graph.query,
    )


@dataclass(frozen=True, slots=True)
class GoldReading:
    """One accepted gold graph and the tokens that ground its elements."""

    graph: MeaningGraph
    spans: tuple[SourceSpan, ...]


def _gold_reading(
    spec: ExampleSpec,
    surface: _Surface,
    roles: tuple[str, ...],
    antecedent: str | None,
) -> GoldReading:
    predicate, polarity = PREDICATE_FORMS[spec.predicate_form]
    if len(roles) != len(spec.chunks) or len(set(roles)) != len(roles):
        raise CorpusError("a gold role assignment must be injective over the chunks")
    variables: dict[int, VariableRef] = {}
    counter = 0
    for position, chunk in enumerate(spec.chunks):
        if _needs_variable(chunk):
            variables[position] = _variable(counter)
            counter += 1

    literals: list[tuple[Literal, str]] = []
    equalities: list[tuple[TypedEquality, str]] = []
    target: VariableRef | None = None
    bindings: dict[str, ConstantRef | VariableRef] = {}

    for position, (chunk, role) in enumerate(zip(spec.chunks, roles)):
        variable = variables.get(position)
        bindings[role] = variable if variable is not None else constant(chunk.noun)
        if chunk.owner is not None:
            literals.append(
                (
                    Literal(
                        _atom(
                            POSSESSION_PREDICATE,
                            {OWNER: constant(chunk.owner), OWNED: variable},
                        ),
                        Polarity.POSITIVE,
                    ),
                    f"modifier:{position}",
                )
            )
            equalities.append(
                (TypedEquality(variable, constant(chunk.noun)), f"head:{position}")
            )
        elif chunk.relative is not None:
            embedded_predicate, embedded_polarity = PREDICATE_FORMS[chunk.relative.predicate_form]
            embedded_bindings: dict[str, ConstantRef | VariableRef] = {
                chunk.relative.gap_role: variable
            }
            for embedded in chunk.relative.chunks:
                embedded_bindings[embedded.role] = constant(embedded.noun)
            literals.append(
                (
                    Literal(_atom(embedded_predicate, embedded_bindings), embedded_polarity),
                    f"modifier:{position}",
                )
            )
            equalities.append(
                (TypedEquality(variable, constant(chunk.noun)), f"head:{position}")
            )
        elif chunk.noun == ANAPHOR and antecedent is not None:
            equalities.append(
                (TypedEquality(variable, constant(antecedent)), f"anaphor:{position}")
            )
        elif chunk.noun in INTERROGATIVES:
            target = variable

    main = Literal(_atom(predicate, bindings), polarity)
    query: TruthIntent | FillerIntent | None
    if target is not None:
        query = FillerIntent(main, target)
    elif spec.question:
        query = TruthIntent(main)
    else:
        query = None
        literals.append((main, "main"))

    counts: dict[VariableRef, int] = {}

    def count(term: object) -> None:
        if isinstance(term, VariableRef):
            counts[term] = counts.get(term, 0) + 1

    for item, _ in literals:
        for binding in item.atom.bindings:
            count(binding.term)
    for item, _ in equalities:
        count(item.left)
        count(item.right)
    if query is not None:
        for binding in main.atom.bindings:
            count(binding.term)

    locals_ = tuple(
        sorted(
            (item for item, total in counts.items() if total >= 2 and item != target),
            key=lambda item: (item.sort.value, item.id.value),
        )
    )
    graph = MeaningGraph(
        tuple(item for item, _ in literals),
        tuple(item for item, _ in equalities),
        locals_,
        query,
    )
    return GoldReading(graph, _gold_spans(graph, surface, literals, equalities))


def _gold_spans(
    graph: MeaningGraph,
    surface: _Surface,
    literals: list[tuple[Literal, str]],
    equalities: list[tuple[TypedEquality, str]],
) -> tuple[SourceSpan, ...]:
    spans: list[SourceSpan] = []
    for index, item in enumerate(graph.literals):
        tag = next((tag for value, tag in literals if value == item), None)
        if tag is None:
            raise CorpusError("a gold literal lost its surface tag")
        spans.append(_span(MeaningElementKind.LITERAL, index, surface.marks[tag]))
    for index, item in enumerate(graph.equalities):
        tag = next(
            (
                tag
                for value, tag in equalities
                if (value.left, value.right) in ((item.left, item.right), (item.right, item.left))
            ),
            None,
        )
        if tag is None:
            raise CorpusError("a gold equality lost its surface tag")
        spans.append(_span(MeaningElementKind.EQUALITY, index, surface.marks[tag]))
    if graph.query is not None:
        spans.append(_span(MeaningElementKind.QUERY, 0, surface.marks["main"]))
    return tuple(
        sorted(
            spans,
            key=lambda item: (
                item.element.kind.value,
                item.element.index,
                item.utterance_index,
                item.start,
                item.end,
            ),
        )
    )


def _span(kind: MeaningElementKind, index: int, bounds: tuple[int, int]) -> SourceSpan:
    return SourceSpan(MeaningElementRef(kind, index), 0, bounds[0], bounds[1])


def _rename_term(term: object, symbols: dict[str, str], variables: dict[str, str]) -> object:
    if isinstance(term, ConstantRef):
        return ConstantRef(SymbolId(symbols[term.id.value]), term.sort)
    if isinstance(term, VariableRef):
        return VariableRef(VarId(variables[term.id.value]), term.sort)
    raise CorpusError("unexpected term while renaming")


def _rename_graph(graph: MeaningGraph, symbols: dict[str, str], variables: dict[str, str]) -> MeaningGraph:
    def rename_literal(item: Literal) -> Literal:
        return Literal(
            Atom(
                item.atom.signature,
                tuple(
                    Binding(binding.role, _rename_term(binding.term, symbols, variables))
                    for binding in item.atom.bindings
                ),
            ),
            item.polarity,
        )

    query = graph.query
    if isinstance(query, TruthIntent):
        renamed_query: TruthIntent | FillerIntent | None = TruthIntent(rename_literal(query.literal))
    elif isinstance(query, FillerIntent):
        renamed_query = FillerIntent(
            rename_literal(query.literal),
            _rename_term(query.target, symbols, variables),
        )
    else:
        renamed_query = None
    return MeaningGraph(
        tuple(rename_literal(item) for item in graph.literals),
        tuple(
            TypedEquality(
                _rename_term(item.left, symbols, variables),
                _rename_term(item.right, symbols, variables),
            )
            for item in graph.equalities
        ),
        tuple(
            sorted(
                (_rename_term(item, symbols, variables) for item in graph.local_variables),
                key=lambda item: (item.sort.value, item.id.value),
            )
        ),
        renamed_query,
    )


def semantic_family_id(graphs: tuple[MeaningGraph, ...]) -> str:
    """The contract's alpha-normalized family digest of an accepted gold set."""
    symbol_names: set[str] = set()
    variable_names: set[str] = set()
    for graph in graphs:
        for term in _graph_terms(graph):
            if isinstance(term, ConstantRef):
                symbol_names.add(term.id.value)
            else:
                variable_names.add(term.id.value)
    symbols = sorted(symbol_names)
    variables = sorted(variable_names)
    if len(symbols) > MAXIMUM_FAMILY_SYMBOLS or len(variables) > MAXIMUM_FAMILY_VARIABLES:
        raise QuarantineError("family exceeds the fixed exhaustive bijection bound")

    smallest: bytes | None = None
    for symbol_order in itertools.permutations(range(len(symbols))):
        symbol_map = {symbols[source]: f"c{target}" for target, source in enumerate(symbol_order)}
        for variable_order in itertools.permutations(range(len(variables))):
            variable_map = {
                variables[source]: f"v{target}" for target, source in enumerate(variable_order)
            }
            documents = sorted(
                graph_canonical_bytes(_rename_graph(graph, symbol_map, variable_map))
                for graph in graphs
            )
            payload = b"[" + b",".join(documents) + b"]"
            if smallest is None or payload < smallest:
                smallest = payload
    if smallest is None:
        raise CorpusError("a family requires at least one accepted gold graph")
    return hashlib.sha256(smallest).hexdigest()


def _graph_terms(graph: MeaningGraph) -> tuple[object, ...]:
    items: list[object] = []
    for item in graph.literals:
        items.extend(binding.term for binding in item.atom.bindings)
    for item in graph.equalities:
        items.append(item.left)
        items.append(item.right)
    if graph.query is not None:
        items.extend(binding.term for binding in graph.query.literal.atom.bindings)
    items.extend(graph.local_variables)
    return tuple(items)


def normalize_input(text: str) -> str:
    """The audit key only; span validation always uses the raw utterance."""
    collapsed = " ".join(unicodedata.normalize("NFKC", text).replace("\r\n", "\n").split())
    return collapsed.strip()


def _span_document(span: SourceSpan) -> dict[str, object]:
    return {
        "element": {"kind": span.element.kind.value, "index": span.element.index},
        "utterance_index": span.utterance_index,
        "start": span.start,
        "end": span.end,
    }


def build_rows(specs: tuple[ExampleSpec, ...] = ()) -> tuple[dict[str, object], ...]:
    """Render every spec into a custody row, split assignment included."""
    table = specs or CORPUS_SPECS
    drafts: list[dict[str, object]] = []
    for index, spec in enumerate(table):
        surface = _render(spec)
        readings = tuple(
            _gold_reading(spec, surface, roles, antecedent)
            for roles in spec.accepted_role_variants()
            for antecedent in spec.antecedents
        )
        graphs = tuple(reading.graph for reading in readings)
        family = semantic_family_id(graphs)
        control_digest: str | None = None
        if spec.control:
            main_predicate, _ = PREDICATE_FORMS[spec.predicate_form]
            control_digest = meaning_graph_sha256(
                _control_graph(readings[0].graph, spec.control, main_predicate)
            )
        drafts.append(
            {
                "schema_version": SCHEMA_VERSION,
                "example_id": f"{spec.root}#{index:03d}",
                "root_example_id": spec.root,
                "semantic_family_id": family,
                "split": "",
                "utterances": [surface.text],
                "accepted_gold_graphs": [
                    {
                        "graph": json.loads(graph_canonical_bytes(reading.graph).decode("utf-8")),
                        "meaning_graph_sha256": meaning_graph_sha256(reading.graph),
                    }
                    for reading in readings
                ],
                "gold_source_spans": [
                    [_span_document(span) for span in reading.spans] for reading in readings
                ],
                "source_kind": "synthetic_template",
                "review_status": "pending_independent_review",
                "review_method": "generator_ground_truth",
                "review_notes": (
                    "generated from the fixed M3-C spec table; gold roles come from the spec, "
                    "never from parsing the surface"
                ),
                "phenomenon": spec.phenomenon,
                "expected_outcome": spec.expected,
                "control_graph_sha256": control_digest,
            }
        )
    _assign_splits(drafts)
    return tuple(drafts)


def _assign_splits(rows: list[dict[str, object]]) -> None:
    """Union roots that share a family, then give each group one split."""
    parent: dict[str, str] = {}

    def find(root: str) -> str:
        parent.setdefault(root, root)
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = parent[root]
        return root

    def union(left: str, right: str) -> None:
        first, second = find(left), find(right)
        if first != second:
            parent[max(first, second)] = min(first, second)

    families: dict[str, list[str]] = {}
    for row in rows:
        find(str(row["root_example_id"]))
        families.setdefault(str(row["semantic_family_id"]), []).append(
            str(row["root_example_id"])
        )
    for roots in families.values():
        for other in roots[1:]:
            union(roots[0], other)

    groups: dict[str, set[str]] = {}
    for root in list(parent):
        groups.setdefault(find(root), set()).add(root)
    ordered = sorted(groups.values(), key=lambda group: sorted(group)[0])

    assignment: dict[str, str] = {}
    for index, group in enumerate(ordered):
        position = index % 5
        split = SPLITS[0] if position < 3 else SPLITS[1] if position == 3 else SPLITS[2]
        for root in group:
            assignment[root] = split
    for row in rows:
        row["split"] = assignment[str(row["root_example_id"])]


def corpus_bytes(rows: tuple[dict[str, object], ...]) -> bytes:
    """One canonical JSON object per line, in generation order."""
    lines = [
        json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True) for row in rows
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def manifest_bytes(rows: tuple[dict[str, object], ...]) -> bytes:
    """The pinned manifest for the generated corpus."""
    phenomena: dict[str, int] = {}
    splits: dict[str, int] = {name: 0 for name in SPLITS}
    for row in rows:
        phenomena[str(row["phenomenon"])] = phenomena.get(str(row["phenomenon"]), 0) + 1
        splits[str(row["split"])] += 1
    document = {
        "schema_version": SCHEMA_VERSION,
        "semantic_registry_sha256": registry_sha256(),
        "examples_sha256": hashlib.sha256(corpus_bytes(rows)).hexdigest(),
        "row_count": len(rows),
        "split_counts": splits,
        "phenomenon_counts": phenomena,
        "family_bounds": {
            "maximum_symbols": MAXIMUM_FAMILY_SYMBOLS,
            "maximum_variables": MAXIMUM_FAMILY_VARIABLES,
        },
    }
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    ) + b"\n"


def canonical_corpus_bytes(data: bytes) -> bytes:
    """The LF form the pinned digest is defined over.

    This checkout converts LF to CRLF on checkout, so a clone can hand back
    bytes that differ from the generated ones. The corpus digest is defined
    over the canonical LF form, and every comparison normalizes first.
    """
    if not isinstance(data, bytes):
        raise TypeError("corpus data must be bytes")
    return data.replace(b"\r\n", b"\n")


def load_rows(data: bytes) -> tuple[dict[str, object], ...]:
    """Parse the committed corpus, rejecting a malformed or short row."""
    text = canonical_corpus_bytes(data).decode("utf-8")
    if not text.endswith("\n"):
        raise CorpusError("the corpus must end with a newline")
    rows: list[dict[str, object]] = []
    for line in text.rstrip("\n").split("\n"):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise CorpusError("each corpus line must be a JSON object")
        missing = REQUIRED_FIELDS - set(row)
        if missing:
            raise CorpusError(f"corpus row is missing fields: {sorted(missing)}")
        if row["review_status"] != "pending_independent_review":
            raise CorpusError("an authoring session may not approve its own gold")
        if row["split"] not in SPLITS:
            raise CorpusError("unknown split")
        rows.append(row)
    return tuple(rows)


REQUIRED_FIELDS = frozenset(
    {
        "schema_version",
        "example_id",
        "root_example_id",
        "semantic_family_id",
        "split",
        "utterances",
        "accepted_gold_graphs",
        "gold_source_spans",
        "source_kind",
        "review_status",
        "review_method",
        "review_notes",
    }
)

OPTIONAL_FIELDS = frozenset({"phenomenon", "expected_outcome", "control_graph_sha256"})


def _chunk(noun: str, particle: str, role: str, **extra: object) -> ChunkSpec:
    return ChunkSpec(noun, particle, role, **extra)  # type: ignore[arg-type]


_HAND = (
    _chunk("太郎", "が", "主体"),
    _chunk("花子", "に", "相手"),
    _chunk("本", "を", "対象"),
)
_PUT = (
    _chunk("太郎", "が", "主体"),
    _chunk("会社", "に", "場所"),
    _chunk("本", "を", "対象"),
)
_READ = (_chunk("太郎", "が", "主体"), _chunk("本", "を", "対象"))

CORPUS_SPECS: tuple[ExampleSpec, ...] = (
    # particle-preserving permutations
    ExampleSpec("hand_base", "particle_permutation", ONE_READING, "渡した", _HAND),
    ExampleSpec("hand_base", "particle_permutation", ONE_READING, "渡した", _HAND, order=(2, 0, 1)),
    ExampleSpec("hand_base", "particle_permutation", ONE_READING, "渡した", _HAND, order=(1, 2, 0)),
    ExampleSpec("hand_base", "particle_permutation", ONE_READING, "渡した", _HAND, order=(2, 1, 0)),
    ExampleSpec("put_base", "particle_permutation", ONE_READING, "置いた", _PUT),
    ExampleSpec("put_base", "particle_permutation", ONE_READING, "置いた", _PUT, order=(2, 0, 1)),
    ExampleSpec("read_base", "particle_permutation", ONE_READING, "読んだ", _READ),
    ExampleSpec("read_base", "particle_permutation", ONE_READING, "読んだ", _READ, order=(1, 0)),
    # role swaps
    ExampleSpec(
        "hand_swap",
        "role_swap",
        ONE_READING,
        "渡した",
        (
            _chunk("花子", "が", "主体"),
            _chunk("太郎", "に", "相手"),
            _chunk("本", "を", "対象"),
        ),
        control=("main_roles", "主体", "相手"),
    ),
    ExampleSpec(
        "read_swap",
        "role_swap",
        ONE_READING,
        "読んだ",
        (_chunk("本", "が", "主体"), _chunk("太郎", "を", "対象")),
        control=("main_roles", "主体", "対象"),
    ),
    ExampleSpec(
        "put_swap",
        "role_swap",
        ONE_READING,
        "置いた",
        (
            _chunk("太郎", "が", "主体"),
            _chunk("本", "に", "場所"),
            _chunk("会社", "を", "対象"),
        ),
        control=("main_roles", "場所", "対象"),
    ),
    # negation
    ExampleSpec(
        "hand_negative", "negation", ONE_READING, "渡さなかった", _HAND, control=("polarity",)
    ),
    ExampleSpec(
        "read_negative", "negation", ONE_READING, "読まなかった", _READ, control=("polarity",)
    ),
    ExampleSpec(
        "put_negative", "negation", ONE_READING, "置かなかった", _PUT, control=("polarity",)
    ),
    # possession paths
    ExampleSpec(
        "possession_hand",
        "possession_path",
        ONE_READING,
        "渡した",
        (
            _chunk("次郎", "が", "主体"),
            _chunk("本", "を", "対象", owner="太郎"),
            _chunk("花子", "に", "相手"),
        ),
        control=("path_roles", "所有者", "所有物"),
    ),
    ExampleSpec(
        "possession_hand_swap",
        "possession_path",
        ONE_READING,
        "渡した",
        (
            _chunk("次郎", "が", "主体"),
            _chunk("本", "を", "対象", owner="花子"),
            _chunk("太郎", "に", "相手"),
        ),
        control=("path_roles", "所有者", "所有物"),
    ),
    ExampleSpec(
        "possession_read",
        "possession_path",
        ONE_READING,
        "読んだ",
        (_chunk("太郎", "が", "主体"), _chunk("資料", "を", "対象", owner="花子")),
        control=("path_roles", "所有者", "所有物"),
    ),
    # relative clauses
    ExampleSpec(
        "relative_hand",
        "relative_clause",
        ONE_READING,
        "渡した",
        (
            _chunk("次郎", "は", "主体"),
            _chunk(
                "部品",
                "を",
                "対象",
                relative=RelativeSpec("点検した", (_chunk("太郎", "が", "主体"),), "対象"),
            ),
            _chunk("花子", "に", "相手"),
        ),
        control=("path_roles", "主体", "対象"),
    ),
    ExampleSpec(
        "relative_buy",
        "relative_clause",
        ONE_READING,
        "買った",
        (
            _chunk("花子", "は", "主体"),
            _chunk(
                "部品",
                "を",
                "対象",
                relative=RelativeSpec("点検した", (_chunk("太郎", "が", "主体"),), "対象"),
            ),
        ),
        control=("path_roles", "主体", "対象"),
    ),
    # ambiguous case particle
    ExampleSpec(
        "send_company",
        "particle_ambiguity",
        TWO_READINGS_RANKED,
        "送った",
        (
            _chunk("太郎", "が", "主体"),
            _chunk("会社", "に", "相手"),
            _chunk("資料", "を", "対象"),
        ),
        role_variants=(("主体", "相手", "対象"), ("主体", "場所", "対象")),
    ),
    ExampleSpec(
        "send_school",
        "particle_ambiguity",
        TWO_READINGS_RANKED,
        "送った",
        (
            _chunk("花子", "が", "主体"),
            _chunk("学校", "に", "相手"),
            _chunk("本", "を", "対象"),
        ),
        role_variants=(("主体", "相手", "対象"), ("主体", "場所", "対象")),
    ),
    # topic ambiguity
    ExampleSpec(
        "topic_read",
        "topic_ambiguity",
        TWO_READINGS_TIED,
        "読んだ",
        (_chunk("太郎", "は", "主体"), _chunk("本", "は", "対象")),
        role_variants=(("主体", "対象"), ("対象", "主体")),
    ),
    ExampleSpec(
        "topic_buy",
        "topic_ambiguity",
        TWO_READINGS_TIED,
        "買った",
        (_chunk("花子", "は", "主体"), _chunk("資料", "は", "対象")),
        role_variants=(("主体", "対象"), ("対象", "主体")),
    ),
    # truth questions
    ExampleSpec("truth_read", "truth_query", ONE_READING, "読んだ", _READ, question=True),
    ExampleSpec("truth_hand", "truth_query", ONE_READING, "渡した", _HAND, question=True),
    # filler questions
    ExampleSpec(
        "filler_subject",
        "filler_query",
        ONE_READING,
        "読んだ",
        (_chunk("誰", "が", "主体"), _chunk("本", "を", "対象")),
        question=True,
    ),
    ExampleSpec(
        "filler_theme",
        "filler_query",
        ONE_READING,
        "読んだ",
        (_chunk("太郎", "が", "主体"), _chunk("何", "を", "対象")),
        question=True,
    ),
    ExampleSpec(
        "filler_hand_subject",
        "filler_query",
        ONE_READING,
        "渡した",
        (
            _chunk("誰", "が", "主体"),
            _chunk("花子", "に", "相手"),
            _chunk("本", "を", "対象"),
        ),
        question=True,
    ),
    # anaphora with no antecedent
    ExampleSpec(
        "anaphora_read_open",
        "anaphora_unresolved",
        UNRESOLVED_REFERENCE,
        "読んだ",
        (_chunk("誰", "が", "主体"), _chunk(ANAPHOR, "を", "対象")),
        question=True,
    ),
    ExampleSpec(
        "anaphora_buy_open",
        "anaphora_unresolved",
        UNRESOLVED_REFERENCE,
        "買った",
        (_chunk("誰", "が", "主体"), _chunk(ANAPHOR, "を", "対象")),
        question=True,
    ),
    # anaphora with two antecedents
    ExampleSpec(
        "anaphora_hand_two",
        "anaphora_multiple",
        TWO_READINGS_TIED,
        "渡した",
        (
            _chunk("太郎", "が", "主体"),
            _chunk("花子", "に", "相手"),
            _chunk(ANAPHOR, "を", "対象"),
        ),
        antecedents=("太郎", "花子"),
    ),
    ExampleSpec(
        "anaphora_hand_two_alt",
        "anaphora_multiple",
        TWO_READINGS_TIED,
        "渡した",
        (
            _chunk("次郎", "が", "主体"),
            _chunk("太郎", "に", "相手"),
            _chunk(ANAPHOR, "を", "対象"),
        ),
        antecedents=("次郎", "太郎"),
    ),
)
