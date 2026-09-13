"""Raw-world reference tests independent of the R2 generator and R1 pipeline."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
from fractions import Fraction
import itertools

import pytest

from kotowake.v3.research_data.world_reference import evaluate_world


def world(ids_and_names, edges=()):
    return {
        "entities": [{"id": identifier, "label": f"label:{identifier}", "name": name}
                     for identifier, name in ids_and_names],
        "edges": [list(edge) for edge in edges],
    }


def query(anchor="root", hops=1, focus=None):
    return {"anchor": anchor, "hops": hops, "focus": focus}


def test_zero_hops_answers_the_anchor_not_its_label_or_id():
    sample = world((("root", "ハル"), ("child", "アキ")), (("root", "child"),))
    result = evaluate_world(sample, query(hops=0))
    assert result.refs == ("root",)
    assert result.names == ("ハル",)
    assert result.probabilities == (Fraction(1),)
    assert result.needs_clarification is False


@pytest.mark.parametrize("hops,expected", ((0, "root"), (1, "a"), (2, "b"), (3, "c")))
def test_hops_means_exact_path_length_not_any_shorter_path(hops, expected):
    sample = world((("root", "root-name"), ("a", "a-name"), ("b", "b-name"), ("c", "c-name")),
                   (("root", "a"), ("a", "b"), ("b", "c")))
    result = evaluate_world(sample, query(hops=hops))
    assert result.refs == (expected,)
    assert result.names == (f"{expected}-name",)


def test_multiple_referents_with_one_name_do_not_require_clarification():
    sample = world((("root", "owner"), ("a", "ハル"), ("b", "ハル")),
                   (("root", "a"), ("root", "b")))
    result = evaluate_world(sample, query())
    assert result.refs == ("a", "b")
    assert result.names == ("ハル",)
    assert result.probabilities == (Fraction(1),)
    assert result.needs_clarification is False


def test_uniform_referents_push_forward_to_nonuniform_names():
    sample = world((("root", "owner"), ("a", "A"), ("b", "A"), ("c", "B")),
                   (("root", "a"), ("root", "b"), ("root", "c")))
    result = evaluate_world(sample, query())
    assert result.refs == ("a", "b", "c")
    assert result.names == ("A", "B")
    assert result.probabilities == (Fraction(2, 3), Fraction(1, 3))
    assert result.needs_clarification is True


def test_duplicate_paths_and_edges_never_count_as_extra_votes():
    sample = world((("root", "owner"), ("a", "unused"), ("b", "unused"),
                    ("x", "A"), ("y", "B")),
                   (("root", "a"), ("root", "b"), ("a", "x"), ("b", "x"),
                    ("b", "y"), ("b", "x"), ("root", "a")))
    result = evaluate_world(sample, query(hops=2))
    assert result.refs == ("x", "y")
    assert result.probabilities == (Fraction(1, 2), Fraction(1, 2))


def test_focus_restricts_reachable_entities_before_name_aggregation():
    sample = world((("root", "owner"), ("a", "A"), ("b", "B")),
                   (("root", "a"), ("root", "b")))
    result = evaluate_world(sample, query(focus="b"))
    assert result.refs == ("b",)
    assert result.names == ("B",)
    assert result.probabilities == (Fraction(1),)
    assert result.needs_clarification is False


def test_omitted_focus_is_equivalent_to_explicit_none():
    sample = world((("root", "owner"), ("a", "A")), (("root", "a"),))
    assert evaluate_world(sample, {"anchor": "root", "hops": 1}) == evaluate_world(sample, query())


def test_edge_direction_is_not_symmetric():
    sample = world((("root", "owner"), ("a", "A")), (("root", "a"),))
    with pytest.raises(ValueError, match="no permitted"):
        evaluate_world(sample, query(anchor="a"))


@pytest.mark.parametrize("focus", ("root", "unconnected"))
def test_registered_but_unreachable_focus_is_rejected(focus):
    sample = world((("root", "owner"), ("a", "A"), ("unconnected", "B")), (("root", "a"),))
    with pytest.raises(ValueError, match="no permitted"):
        evaluate_world(sample, query(focus=focus))


def test_empty_reachability_is_a_failure_not_an_empty_probability_distribution():
    sample = world((("root", "owner"),))
    with pytest.raises(ValueError, match="no permitted"):
        evaluate_world(sample, query())


def test_cycles_are_evaluated_by_step_without_global_visited_suppression():
    sample = world((("root", "A"), ("a", "B")), (("root", "a"), ("a", "root")))
    assert evaluate_world(sample, query(hops=2)).refs == ("root",)
    assert evaluate_world(sample, query(hops=3)).refs == ("a",)


def test_reference_does_not_impose_generator_world_size_or_two_name_restrictions():
    sample = world(tuple((f"e{i}", f"name{i}") for i in range(8)),
                   tuple(("e0", f"e{i}") for i in range(1, 8)))
    result = evaluate_world(sample, query(anchor="e0"))
    assert len(result.refs) == len(result.names) == 7
    assert result.probabilities == (Fraction(1, 7),) * 7


def test_entity_order_edge_order_and_id_renaming_preserve_name_distribution():
    sample = world((("root", "owner"), ("a", "A"), ("b", "B"), ("c", "A")),
                   (("root", "a"), ("root", "b"), ("root", "c")))
    original = evaluate_world(sample, query())
    renaming = {"root": "new.root", "a": "new.z", "b": "new.y", "c": "new.x"}
    changed = {
        "entities": [{"id": renaming[e["id"]], "label": "same label", "name": e["name"]}
                     for e in reversed(sample["entities"])],
        "edges": [[renaming[a], renaming[b]] for a, b in reversed(sample["edges"])],
    }
    transformed = evaluate_world(changed, query(anchor="new.root"))
    assert transformed.refs == tuple(sorted(renaming[identifier] for identifier in original.refs))
    assert transformed.names == original.names
    assert transformed.probabilities == original.probabilities
    assert transformed.needs_clarification is original.needs_clarification


def test_reference_agrees_with_independent_explicit_walk_enumeration():
    # All loop-free directed graphs on three vertices: independently enumerate
    # entire walks, then deduplicate endpoints, rather than propagating frontiers.
    ids = ("v0", "v1", "v2")
    possible_edges = tuple((a, b) for a in ids for b in ids if a != b)
    for mask in range(1 << len(possible_edges)):
        edge_set = {edge for index, edge in enumerate(possible_edges) if mask & (1 << index)}
        sample = world((("v0", "A"), ("v1", "B"), ("v2", "A")), tuple(sorted(edge_set)))
        for anchor in ids:
            for hops in range(4):
                endpoints = {
                    (anchor,) + tail for tail in itertools.product(ids, repeat=hops)
                    if all(pair in edge_set for pair in zip((anchor,) + tail, tail))
                }
                reached = {walk[-1] for walk in endpoints}
                if not reached:
                    with pytest.raises(ValueError):
                        evaluate_world(sample, query(anchor, hops))
                    continue
                answer = evaluate_world(sample, query(anchor, hops))
                assert answer.refs == tuple(sorted(reached))
                expected_a = Fraction(len(reached & {"v0", "v2"}), len(reached))
                actual = dict(zip(answer.names, answer.probabilities))
                assert actual.get("A", Fraction(0)) == expected_a
                assert actual.get("B", Fraction(0)) == 1 - expected_a
                assert sum(answer.probabilities) == 1


@pytest.mark.parametrize("hops", (True, False, 1.0, "1", None, -1, 4))
def test_invalid_hops_are_rejected(hops):
    with pytest.raises((TypeError, ValueError)):
        evaluate_world(world((("root", "A"),)), query(hops=hops))


@pytest.mark.parametrize("field,value", (("anchor", "absent"), ("focus", "absent"),
                                         ("anchor", None), ("anchor", ""), ("focus", 1)))
def test_unknown_or_invalid_query_entities_are_rejected(field, value):
    request = query(hops=0)
    request[field] = value
    with pytest.raises((TypeError, ValueError)):
        evaluate_world(world((("root", "A"),)), request)


@pytest.mark.parametrize("edges", ([["root", "absent"]], [["absent", "root"]],
                                 [["root"]], [["root", "root", "root"]],
                                 [["root", None]], [("root", "root")]))
def test_all_edges_are_validated_even_when_query_uses_zero_hops(edges):
    sample = world((("root", "A"),))
    sample["edges"] = edges
    with pytest.raises((TypeError, ValueError)):
        evaluate_world(sample, query(hops=0))


def test_duplicate_entity_ids_are_rejected_even_if_records_match():
    sample = world((("root", "A"), ("root", "A")))
    with pytest.raises(ValueError, match="unique"):
        evaluate_world(sample, query(hops=0))


@pytest.mark.parametrize("field", ("id", "label", "name"))
def test_missing_or_nonstr_entity_fields_are_rejected(field):
    sample = world((("root", "A"),))
    del sample["entities"][0][field]
    with pytest.raises(ValueError):
        evaluate_world(sample, query(hops=0))
    sample["entities"][0][field] = 42
    with pytest.raises(TypeError):
        evaluate_world(sample, query(hops=0))


@pytest.mark.parametrize("sample,query_input", ((None, {}), ({}, None), ({}, {}),
                                         ({"entities": (), "edges": []}, {}),
                                         ({"entities": [], "edges": ()}, {})))
def test_invalid_top_level_shapes_are_rejected(sample, query_input):
    with pytest.raises((TypeError, ValueError)):
        evaluate_world(sample, query_input)


def test_inputs_are_not_mutated_and_result_is_frozen():
    sample = world((("root", "owner"), ("a", "A")), (("root", "a"),))
    request = query()
    before = deepcopy((sample, request))
    result = evaluate_world(sample, request)
    assert (sample, request) == before
    with pytest.raises(FrozenInstanceError):
        result.needs_clarification = True
