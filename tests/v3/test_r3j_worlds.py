from collections import Counter

from kotowake.v3.research_data.audit import gold, validate_world
from kotowake.v3.research_data.generate import draft_rows, structures
from kotowake.v3.research_data.world_reference import evaluate_world
from kotowake.v3.r3j.worlds import (HOLDOUT_NAMES, holdout_structures, r2_structure_keys,
                                    random_query_rows, recipe_rows, train_structures)


NAMES = {"train": ["ハル", "アキ"], "dev_tune": ["ユイ", "ノア"]}


def test_recipe_reproduces_the_r2_generator_on_development_families():
    drafted = {}
    for row in draft_rows():
        if row["split"] in NAMES:
            drafted.setdefault(row["family_id"], []).append(row)
    assert len(drafted) == 48
    for index, edges in enumerate(structures()[:48]):
        split = "train" if index < 40 else "dev_tune"
        rows = recipe_rows(edges, index, NAMES[split], split)
        expected = drafted[rows[0]["family_id"]]
        assert [row["variant"] for row in rows] == [row["variant"] for row in expected]
        for ours, theirs in zip(rows, expected):
            for key in ("row_id", "family_id", "split", "world", "query", "text"):
                assert ours[key] == theirs[key]
            assert ours["gold"] == gold(theirs["world"], theirs["query"])


def test_holdout_structures_are_unused_distinct_families():
    held_out = holdout_structures()
    assert len(held_out) == 67
    rows = [recipe_rows(edges, 64 + offset, HOLDOUT_NAMES, "holdout_recipe")[0]
            for offset, edges in enumerate(held_out)]
    families = {row["family_id"] for row in rows}
    assert len(families) == 67
    assert not families & r2_structure_keys()
    assert len(r2_structure_keys()) == 64


def test_random_queries_are_deterministic_valid_and_cover_every_depth():
    selected = structures()[:6]
    rows = random_query_rows(selected, ["ハル", "アキ"], 20, 7, "train_augmented")
    assert rows == random_query_rows(selected, ["ハル", "アキ"], 20, 7, "train_augmented")
    assert rows != random_query_rows(selected, ["ハル", "アキ"], 20, 8, "train_augmented")
    assert len(rows) == 120 and len({row["text"] for row in rows}) > 100
    allowed = {recipe_rows(edges, index, ["ハル", "アキ"], "train")[0]["family_id"]
               for index, edges in enumerate(selected)}
    depths, focused, orders = Counter(), 0, set()
    for row in rows:
        validate_world(row["world"])
        assert row["family_id"] in allowed
        answer = evaluate_world(row["world"], row["query"])
        assert row["gold"]["names"] == list(answer.names)
        assert row["gold"]["accepted_refs"] == list(answer.refs)
        depths[row["query"]["hops"]] += 1
        focused += row["query"]["focus"] is not None
        orders.add(tuple(entity["id"] for entity in row["world"]["entities"]))
    assert set(depths) == {0, 1, 2, 3}
    assert depths[1] < len(rows) / 2, "the R2 recipe asks depth one in ten of twelve rows"
    assert 20 <= focused <= 80
    assert len(orders) > 50
    deep_focus = [row for row in rows if row["query"]["focus"] and row["query"]["hops"] >= 2]
    assert deep_focus, "the R2 recipe never combines a focus with depth two or three"


def test_train_structures_reads_one_structure_per_training_family():
    train = [row for row in draft_rows() if row["split"] == "train"]
    recovered = train_structures(train)
    assert len(recovered) == 40
    assert sorted(recovered) == sorted(tuple(sorted(edges)) for edges in structures()[:40])
