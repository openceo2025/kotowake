"""P4-090C: 意味族単位の分割と重なり検査のテスト。

完了条件5（train/dev_eval/frozen_eval の重なりゼロ）と
完了条件6（split とIDが再実行で決定的）をここで固定する。
"""

from kotowake.v2.corpus.splits import (
    DEV_EVAL,
    FROZEN_EVAL,
    TRAIN,
    GroupItem,
    assign_splits,
    build_groups,
    check_overlap,
)


def _items(n: int = 30) -> list[GroupItem]:
    return [
        GroupItem(
            example_id=f"ex-{i:03d}",
            root_example_id=f"ex-{i:03d}",
            ast_family_id=f"fam-{i:03d}",
            input_text=f"入力{i}",
            capability=f"L{i % 7}",
        )
        for i in range(n)
    ]


class TestGrouping:
    def test_distinct_items_are_distinct_groups(self):
        assert len(build_groups(_items(10))) == 10

    def test_shared_root_merges(self):
        items = [
            GroupItem("a", root_example_id="r1", ast_family_id="f1"),
            GroupItem("b", root_example_id="r1", ast_family_id="f2"),
        ]
        groups = build_groups(items)
        assert len(groups) == 1
        assert set(next(iter(groups.values()))) == {"a", "b"}

    def test_shared_family_merges(self):
        items = [
            GroupItem("a", root_example_id="r1", ast_family_id="f1"),
            GroupItem("b", root_example_id="r2", ast_family_id="f1"),
        ]
        assert len(build_groups(items)) == 1

    def test_transitive_merge(self):
        # a-b は root で、b-c は family で繋がる → 3件が1グループ
        items = [
            GroupItem("a", root_example_id="r1", ast_family_id="f1"),
            GroupItem("b", root_example_id="r1", ast_family_id="f2"),
            GroupItem("c", root_example_id="r3", ast_family_id="f2"),
        ]
        groups = build_groups(items)
        assert len(groups) == 1
        assert set(next(iter(groups.values()))) == {"a", "b", "c"}

    def test_missing_family_does_not_merge_everything(self):
        items = [
            GroupItem("a", root_example_id="r1", ast_family_id=""),
            GroupItem("b", root_example_id="r2", ast_family_id=""),
        ]
        assert len(build_groups(items)) == 2

    def test_group_ids_are_deterministic(self):
        assert set(build_groups(_items())) == set(build_groups(_items()))


class TestAssignment:
    def test_every_example_is_assigned(self):
        items = _items()
        assignment = assign_splits(items)
        assert set(assignment.by_example) == {i.example_id for i in items}

    def test_whole_group_lands_in_one_split(self):
        items = [
            GroupItem("a", root_example_id="r1", ast_family_id="f1", capability="L0"),
            GroupItem("b", root_example_id="r1", ast_family_id="f2", capability="L0"),
            GroupItem("c", root_example_id="r3", ast_family_id="f2", capability="L1"),
        ]
        assignment = assign_splits(items)
        assert len({assignment.split_of(x) for x in ("a", "b", "c")}) == 1

    def test_deterministic_across_runs(self):
        assert assign_splits(_items()).by_example == assign_splits(_items()).by_example

    def test_deterministic_regardless_of_input_order(self):
        items = _items()
        forward = assign_splits(items).by_example
        backward = assign_splits(list(reversed(items))).by_example
        assert forward == backward

    def test_respects_ratios_approximately(self):
        assignment = assign_splits(_items(70), ratios={TRAIN: 0.8, DEV_EVAL: 0.2})
        counts = {TRAIN: 0, DEV_EVAL: 0}
        for split in assignment.by_example.values():
            counts[split] += 1
        assert counts[TRAIN] > counts[DEV_EVAL]
        assert counts[DEV_EVAL] > 0

    def test_capability_distribution_is_reported(self):
        assignment = assign_splits(_items())
        assert assignment.capability_distribution
        total = sum(
            sum(v.values()) for v in assignment.capability_distribution.values()
        )
        assert total == len(assignment.by_example)

    def test_groups_are_exposed(self):
        assignment = assign_splits(_items(5))
        assert sum(len(v) for v in assignment.groups.values()) == 5


class TestOverlapCheck:
    def test_disjoint_splits_report_nothing(self):
        splits = {
            TRAIN: [
                {"candidate_id": "c1", "input": "A", "root_example_id": "r1", "ast_family_id": "f1"}
            ],
            DEV_EVAL: [
                {"candidate_id": "c2", "input": "B", "root_example_id": "r2", "ast_family_id": "f2"}
            ],
        }
        report = check_overlap(splits)
        assert report[f"{TRAIN}|{DEV_EVAL}"] == {}

    def test_detects_family_overlap(self):
        splits = {
            TRAIN: [{"candidate_id": "c1", "input": "A", "root_example_id": "r1", "ast_family_id": "f1"}],
            DEV_EVAL: [{"candidate_id": "c2", "input": "B", "root_example_id": "r2", "ast_family_id": "f1"}],
        }
        report = check_overlap(splits)
        assert report[f"{TRAIN}|{DEV_EVAL}"]["ast_family_id"] == ["f1"]

    def test_detects_root_overlap(self):
        splits = {
            TRAIN: [{"candidate_id": "c1", "input": "A", "root_example_id": "r1", "ast_family_id": "f1"}],
            DEV_EVAL: [{"candidate_id": "c2", "input": "B", "root_example_id": "r1", "ast_family_id": "f2"}],
        }
        assert check_overlap(splits)[f"{TRAIN}|{DEV_EVAL}"]["root_example_id"] == ["r1"]

    def test_detects_normalized_input_overlap(self):
        # 全角空白の差だけでは「別の入力」にならない
        splits = {
            TRAIN: [{"candidate_id": "c1", "input": "同じ 入力", "root_example_id": "r1", "ast_family_id": "f1"}],
            DEV_EVAL: [{"candidate_id": "c2", "input": "同じ　入力", "root_example_id": "r2", "ast_family_id": "f2"}],
        }
        assert check_overlap(splits)[f"{TRAIN}|{DEV_EVAL}"]["normalized_input"]

    def test_detects_candidate_id_overlap(self):
        splits = {
            TRAIN: [{"candidate_id": "c1", "input": "A", "root_example_id": "r1", "ast_family_id": "f1"}],
            FROZEN_EVAL: [{"candidate_id": "c1", "input": "B", "root_example_id": "r2", "ast_family_id": "f2"}],
        }
        assert check_overlap(splits)[f"{TRAIN}|{FROZEN_EVAL}"]["candidate_id"] == ["c1"]

    def test_group_aware_split_produces_zero_overlap(self):
        """完了条件5 のエンドツーエンド確認。"""
        items = _items(60)
        assignment = assign_splits(items, ratios={TRAIN: 0.7, DEV_EVAL: 0.3})
        rows: dict[str, list[dict]] = {TRAIN: [], DEV_EVAL: []}
        for item in items:
            rows[assignment.split_of(item.example_id)].append(
                {
                    "candidate_id": item.example_id,
                    "input": item.input_text,
                    "root_example_id": item.root,
                    "ast_family_id": item.ast_family_id,
                }
            )
        report = check_overlap(rows)
        assert report[f"{TRAIN}|{DEV_EVAL}"] == {}
