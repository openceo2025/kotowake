"""G3/B: 分布プロファイルと退化検出のテスト。

2026-07-26 の G3 失敗（dev で伸びた改善が凍結で転移しない）を
検出できる計測を固定する。
"""

import pytest

from kotowake.v2.corpus.profile import (
    FROZEN_CAPABILITY_COUNTS,
    capability_distance,
    compare,
    extract_predicates,
    profile_rows,
    render_report,
    target_capability_shares,
)
from kotowake.v2.corpus.splits import (
    DEV_EVAL,
    TRAIN,
    GroupItem,
    assign_splits,
    build_groups,
    largest_group_ratio,
    vocabulary_overlap,
)


def row(rid, jir, capability="L0", text="入力", residual="none"):
    return {
        "id": rid,
        "input": text,
        "target_jir": jir,
        "metadata": {"capability": capability, "residual_type": residual},
    }


class TestExtractPredicates:
    def test_fact(self):
        assert extract_predicates("事実 F1: 提出する(主体=佐藤) = 真") == ("提出する",)

    def test_rule_takes_condition_and_conclusion(self):
        found = extract_predicates(
            "規則 R1: もし 承認済() = 真 ならば 出荷(対象=品, 可能) = 真"
        )
        assert set(found) == {"承認済", "出荷"}

    def test_multiple_conditions(self):
        found = extract_predicates("規則 R1: もし A() かつ B() ならば C()")
        assert set(found) == {"A", "B", "C"}

    def test_deduplicates(self):
        found = extract_predicates(
            "事実 F1: 提出する(主体=佐藤) = 真\n質問 Q1: 提出する(主体=佐藤) = ?"
        )
        assert found == ("提出する",)

    def test_ignores_non_statements(self):
        assert extract_predicates("# 警告: 解析に失敗") == ()

    def test_empty(self):
        assert extract_predicates("") == ()


class TestProfile:
    def test_counts_rows_and_predicates(self):
        p = profile_rows(
            "t",
            [
                row("a", "事実 F1: 提出する(主体=佐藤) = 真"),
                row("b", "事実 F1: 承認する(主体=鈴木) = 真"),
            ],
        )
        assert p.rows == 2
        assert p.predicates == frozenset({"提出する", "承認する"})
        assert p.predicates_per_row == 1.0

    def test_capability_shares(self):
        p = profile_rows(
            "t",
            [row("a", "事実 F1: A() = 真", "L0"), row("b", "事実 F1: B() = 真", "L1")],
        )
        assert p.capability_shares == {"L0": 0.5, "L1": 0.5}

    def test_detects_low_vocabulary_diversity(self):
        # 同じ述語ばかりの 20 行 = テンプレート同族
        rows = [row(f"r{i}", "事実 F1: 提出する(主体=佐藤) = 真") for i in range(20)]
        warnings = profile_rows("t", rows).degeneracy_warnings()
        assert any("語彙多様性が低い" in w for w in warnings)

    def test_detects_capability_skew(self):
        rows = [row(f"r{i}", f"事実 F1: P{i}() = 真", "L0") for i in range(10)]
        warnings = profile_rows("t", rows).degeneracy_warnings()
        assert any("能力層が偏っている" in w for w in warnings)

    def test_healthy_profile_has_no_warning(self):
        caps = ["L0", "L1", "L2", "L3", "L4", "L5", "L6"] * 2
        rows = [row(f"r{i}", f"事実 F1: P{i}() = 真", c) for i, c in enumerate(caps)]
        assert profile_rows("t", rows).degeneracy_warnings() == ()


class TestCapabilityDistance:
    def test_target_shares_sum_to_one(self):
        assert sum(target_capability_shares().values()) == pytest.approx(1.0)

    def test_frozen_counts_are_the_published_ones(self):
        assert sum(FROZEN_CAPABILITY_COUNTS.values()) == 369

    def test_matching_profile_has_zero_distance(self):
        rows = []
        index = 0
        for capability, count in FROZEN_CAPABILITY_COUNTS.items():
            for _ in range(count):
                rows.append(row(f"r{index}", f"事実 F1: P{index}() = 真", capability))
                index += 1
        assert capability_distance(profile_rows("t", rows)) == pytest.approx(0.0)

    def test_all_l0_is_far(self):
        rows = [row(f"r{i}", f"事実 F1: P{i}() = 真", "L0") for i in range(20)]
        assert capability_distance(profile_rows("t", rows)) > 0.5


class TestComparison:
    def test_full_overlap(self):
        a = profile_rows("a", [row("x", "事実 F1: 提出する(主体=佐藤) = 真")])
        b = profile_rows("b", [row("y", "事実 F1: 提出する(主体=鈴木) = 真")])
        assert compare(a, b).right_covered_by_left == 1.0

    def test_no_overlap(self):
        a = profile_rows("a", [row("x", "事実 F1: 提出する(主体=佐藤) = 真")])
        b = profile_rows("b", [row("y", "事実 F1: 承認する(主体=鈴木) = 真")])
        assert compare(a, b).right_covered_by_left == 0.0

    def test_report_renders(self):
        a = profile_rows("a", [row("x", "事実 F1: 提出する(主体=佐藤) = 真")])
        text = render_report([a], [compare(a, a)])
        assert "Corpus distribution profile" in text
        assert "語彙の重なり" in text


class TestVocabularyAwareSplitting:
    def _items(self):
        # 2つの語彙島。島内で述語を共有し、島同士は共有しない。
        return [
            GroupItem(f"a{i}", f"a{i}", f"fam-a{i}", "入力", "L0", ("提出する",))
            for i in range(6)
        ] + [
            GroupItem(f"b{i}", f"b{i}", f"fam-b{i}", "入力", "L1", ("承認する",))
            for i in range(6)
        ]

    def test_vocabulary_grouping_merges_islands(self):
        plain = build_groups(self._items(), by_vocabulary=False)
        vocab = build_groups(self._items(), by_vocabulary=True)
        assert len(plain) == 12
        assert len(vocab) == 2  # 語彙島ごとに1グループ

    def test_largest_group_ratio_detects_degeneracy(self):
        vocab = build_groups(self._items(), by_vocabulary=True)
        assert largest_group_ratio(vocab, 12) == pytest.approx(0.5)

    def test_split_keeps_vocabulary_disjoint(self):
        assignment = assign_splits(
            self._items(), ratios={TRAIN: 0.5, DEV_EVAL: 0.5}, by_vocabulary=True
        )
        buckets = {TRAIN: [], DEV_EVAL: []}
        for item in self._items():
            buckets[assignment.split_of(item.example_id)].append(item)
        overlap = vocabulary_overlap(buckets[TRAIN], buckets[DEV_EVAL])
        assert overlap["right_covered_by_left"] == 0.0

    def test_default_is_unchanged(self):
        # 既定は従来どおり（語彙結合しない）
        assert len(build_groups(self._items())) == 12

    def test_vocabulary_overlap_metric(self):
        left = [GroupItem("a", predicates=("P", "Q"))]
        right = [GroupItem("b", predicates=("Q", "R"))]
        result = vocabulary_overlap(left, right)
        assert result["shared"] == 1
        assert result["right_covered_by_left"] == pytest.approx(0.5)
