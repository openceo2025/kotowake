"""7値真理値の演算テスト。CLAUDE.md §4 の否定表・併合表を行ごとに固定する。

後半 TestBilattice は G0（docs/roadmap-v3.md §4）の完了条件:
2次元 bilattice 表現が否定表・併合表を **全行** 再現することを網羅的に固定する。
"""

import itertools

import pytest

from kotowake.logic.truth_values import (
    DEFINITE_LEVEL,
    NO_CLAIM,
    PRESUMED_LEVEL,
    Evidence,
)
from kotowake.logic.truth_values import TruthValue as TV
from kotowake.logic.truth_values import (
    fold_evidence,
    merge,
    merge_evidence,
    negate,
    strength,
    weaken,
)


class TestNegation:
    def test_definite(self):
        assert negate(TV.TRUE) is TV.FALSE
        assert negate(TV.FALSE) is TV.TRUE

    def test_presumed(self):
        assert negate(TV.PRESUMED_TRUE) is TV.PRESUMED_FALSE
        assert negate(TV.PRESUMED_FALSE) is TV.PRESUMED_TRUE

    def test_unknown_negation_is_unknown(self):
        # 「とは限らない」の二重弱化:「Aではないとは限らない」も不明のまま
        assert negate(TV.UNKNOWN) is TV.UNKNOWN

    def test_fixed_points(self):
        assert negate(TV.SUSPENDED) is TV.SUSPENDED
        assert negate(TV.CONTRADICTION) is TV.CONTRADICTION

    def test_involution(self):
        for v in TV:
            assert negate(negate(v)) is v


class TestMerge:
    def test_idempotent(self):
        for v in TV:
            assert merge(v, v) is v

    def test_commutative(self):
        for a in TV:
            for b in TV:
                assert merge(a, b) is merge(b, a)

    def test_definite_conflict_is_contradiction(self):
        assert merge(TV.TRUE, TV.FALSE) is TV.CONTRADICTION

    def test_presumed_conflict_is_suspended_not_contradiction(self):
        # 弱い証拠の衝突を矛盾に格上げしない（CLAUDE.md §4）
        assert merge(TV.PRESUMED_TRUE, TV.PRESUMED_FALSE) is TV.SUSPENDED

    def test_definite_absorbs_presumed(self):
        assert merge(TV.TRUE, TV.PRESUMED_TRUE) is TV.TRUE
        assert merge(TV.TRUE, TV.PRESUMED_FALSE) is TV.TRUE
        assert merge(TV.FALSE, TV.PRESUMED_TRUE) is TV.FALSE

    def test_unknown_is_identity(self):
        for v in TV:
            assert merge(TV.UNKNOWN, v) is v

    def test_contradiction_is_absorbing(self):
        for v in TV:
            assert merge(TV.CONTRADICTION, v) is TV.CONTRADICTION

    def test_suspended(self):
        assert merge(TV.SUSPENDED, TV.TRUE) is TV.TRUE
        assert merge(TV.SUSPENDED, TV.PRESUMED_TRUE) is TV.SUSPENDED


class TestStrengthAndWeaken:
    def test_strength_order(self):
        assert strength(TV.TRUE) == strength(TV.FALSE) == 2
        assert strength(TV.PRESUMED_TRUE) == strength(TV.PRESUMED_FALSE) == 1
        assert strength(TV.UNKNOWN) == strength(TV.SUSPENDED) == 0

    def test_weaken(self):
        assert weaken(TV.TRUE) is TV.PRESUMED_TRUE
        assert weaken(TV.FALSE) is TV.PRESUMED_FALSE
        assert weaken(TV.PRESUMED_TRUE) is TV.PRESUMED_TRUE


def test_from_text_roundtrip():
    for v in TV:
        assert TV.from_text(v.value) is v
    with pytest.raises(ValueError):
        TV.from_text("たぶん")


# ---------------------------------------------------------------------------
# G0: bilattice 表現（docs/roadmap-v3.md §4）
# ---------------------------------------------------------------------------

# CLAUDE.md §4 の表を literal として固定する。実装から導出してはならない
# （導出すると同語反復になり、表現変更で結論が変わっても検出できない）。
# この表は G0 以前の実装の全出力と一致する。

_NEGATION_TABLE = {
    TV.TRUE: TV.FALSE,
    TV.FALSE: TV.TRUE,
    TV.PRESUMED_TRUE: TV.PRESUMED_FALSE,
    TV.PRESUMED_FALSE: TV.PRESUMED_TRUE,
    TV.UNKNOWN: TV.UNKNOWN,
    TV.SUSPENDED: TV.SUSPENDED,
    TV.CONTRADICTION: TV.CONTRADICTION,
}

_MERGE_TABLE = {
    (TV.TRUE, TV.TRUE): TV.TRUE,
    (TV.TRUE, TV.FALSE): TV.CONTRADICTION,
    (TV.TRUE, TV.PRESUMED_TRUE): TV.TRUE,
    (TV.TRUE, TV.PRESUMED_FALSE): TV.TRUE,
    (TV.TRUE, TV.UNKNOWN): TV.TRUE,
    (TV.TRUE, TV.SUSPENDED): TV.TRUE,
    (TV.TRUE, TV.CONTRADICTION): TV.CONTRADICTION,
    (TV.FALSE, TV.FALSE): TV.FALSE,
    (TV.FALSE, TV.PRESUMED_TRUE): TV.FALSE,
    (TV.FALSE, TV.PRESUMED_FALSE): TV.FALSE,
    (TV.FALSE, TV.UNKNOWN): TV.FALSE,
    (TV.FALSE, TV.SUSPENDED): TV.FALSE,
    (TV.FALSE, TV.CONTRADICTION): TV.CONTRADICTION,
    (TV.PRESUMED_TRUE, TV.PRESUMED_TRUE): TV.PRESUMED_TRUE,
    (TV.PRESUMED_TRUE, TV.PRESUMED_FALSE): TV.SUSPENDED,
    (TV.PRESUMED_TRUE, TV.UNKNOWN): TV.PRESUMED_TRUE,
    (TV.PRESUMED_TRUE, TV.SUSPENDED): TV.SUSPENDED,
    (TV.PRESUMED_TRUE, TV.CONTRADICTION): TV.CONTRADICTION,
    (TV.PRESUMED_FALSE, TV.PRESUMED_FALSE): TV.PRESUMED_FALSE,
    (TV.PRESUMED_FALSE, TV.UNKNOWN): TV.PRESUMED_FALSE,
    (TV.PRESUMED_FALSE, TV.SUSPENDED): TV.SUSPENDED,
    (TV.PRESUMED_FALSE, TV.CONTRADICTION): TV.CONTRADICTION,
    (TV.UNKNOWN, TV.UNKNOWN): TV.UNKNOWN,
    (TV.UNKNOWN, TV.SUSPENDED): TV.SUSPENDED,
    (TV.UNKNOWN, TV.CONTRADICTION): TV.CONTRADICTION,
    (TV.SUSPENDED, TV.SUSPENDED): TV.SUSPENDED,
    (TV.SUSPENDED, TV.CONTRADICTION): TV.CONTRADICTION,
    (TV.CONTRADICTION, TV.CONTRADICTION): TV.CONTRADICTION,
}

_STRENGTH_TABLE = {
    TV.TRUE: 2,
    TV.FALSE: 2,
    TV.PRESUMED_TRUE: 1,
    TV.PRESUMED_FALSE: 1,
    TV.UNKNOWN: 0,
    TV.SUSPENDED: 0,
    TV.CONTRADICTION: 0,
}

_WEAKEN_TABLE = {
    TV.TRUE: TV.PRESUMED_TRUE,
    TV.FALSE: TV.PRESUMED_FALSE,
    TV.PRESUMED_TRUE: TV.PRESUMED_TRUE,
    TV.PRESUMED_FALSE: TV.PRESUMED_FALSE,
    TV.UNKNOWN: TV.UNKNOWN,
    TV.SUSPENDED: TV.SUSPENDED,
    TV.CONTRADICTION: TV.CONTRADICTION,
}


class TestBilatticeReproducesTables:
    """G0 完了条件1: 2次元表現が否定表・併合表を全行再現する。"""

    def test_negation_table_complete(self):
        assert set(_NEGATION_TABLE) == set(TV)

    def test_merge_table_covers_all_unordered_pairs(self):
        pairs = {frozenset((a, b)) for a, b in itertools.combinations_with_replacement(TV, 2)}
        assert {frozenset(k) for k in _MERGE_TABLE} == pairs
        assert len(_MERGE_TABLE) == 28

    @pytest.mark.parametrize("value,expected", sorted(_NEGATION_TABLE.items()))
    def test_negation_row(self, value, expected):
        assert negate(value) is expected

    @pytest.mark.parametrize("pair,expected", sorted(_MERGE_TABLE.items()))
    def test_merge_row(self, pair, expected):
        a, b = pair
        assert merge(a, b) is expected
        assert merge(b, a) is expected  # 可換

    @pytest.mark.parametrize("value,expected", sorted(_STRENGTH_TABLE.items()))
    def test_strength_row(self, value, expected):
        assert strength(value) == expected

    @pytest.mark.parametrize("value,expected", sorted(_WEAKEN_TABLE.items()))
    def test_weaken_row(self, value, expected):
        assert weaken(value) is expected

    def test_contradiction_is_a_weaken_fixed_point(self):
        # G0 以前の挙動をそのまま保つ。clamp だけなら保留になるが、
        # G0 は結論を変えないため矛盾を不動点として明示的に維持している。
        assert weaken(TV.CONTRADICTION) is TV.CONTRADICTION


class TestEvidence:
    """bilattice 上の演算そのもの。"""

    def test_roundtrip_all_seven(self):
        for v in TV:
            assert Evidence.of(v).collapse() is v

    def test_seven_points_are_distinct(self):
        assert len({Evidence.of(v) for v in TV}) == 7

    def test_coordinates(self):
        assert Evidence.of(TV.TRUE) == Evidence(DEFINITE_LEVEL, NO_CLAIM)
        assert Evidence.of(TV.FALSE) == Evidence(NO_CLAIM, DEFINITE_LEVEL)
        assert Evidence.of(TV.UNKNOWN) == Evidence(NO_CLAIM, NO_CLAIM)
        assert Evidence.of(TV.SUSPENDED) == Evidence(PRESUMED_LEVEL, PRESUMED_LEVEL)
        assert Evidence.of(TV.CONTRADICTION) == Evidence(DEFINITE_LEVEL, DEFINITE_LEVEL)

    def test_negation_is_coordinate_swap(self):
        for v in TV:
            e = Evidence.of(v)
            assert e.negate() == Evidence(e.told_false, e.told_true)

    def test_merge_is_coordinatewise_max(self):
        for a, b in itertools.product(TV, repeat=2):
            ea, eb = Evidence.of(a), Evidence.of(b)
            assert ea.merge(eb) == Evidence(
                max(ea.told_true, eb.told_true),
                max(ea.told_false, eb.told_false),
            )

    def test_merge_is_associative(self):
        for a, b, c in itertools.product(TV, repeat=3):
            left = Evidence.of(a).merge(Evidence.of(b)).merge(Evidence.of(c))
            right = Evidence.of(a).merge(Evidence.of(b).merge(Evidence.of(c)))
            assert left == right

    def test_strength_is_polarity_magnitude(self):
        for v in TV:
            e = Evidence.of(v)
            assert e.strength == abs(e.told_true - e.told_false)

    def test_rejects_out_of_range_coordinates(self):
        with pytest.raises(ValueError):
            Evidence(3, 0)
        with pytest.raises(ValueError):
            Evidence(0, -1)


class TestTension:
    """G0 完了条件3: 真⊕推定偽 の緊張が値として残る。"""

    def test_definite_absorbing_presumed_keeps_tension(self):
        e = merge_evidence(TV.TRUE, TV.PRESUMED_FALSE)
        assert e == Evidence(2, 1)
        assert e.collapse() is TV.TRUE  # 結論は従来どおり
        assert e.hidden_tension == 1  # だが反対証拠は消えていない

    def test_mirror_case(self):
        e = merge_evidence(TV.FALSE, TV.PRESUMED_TRUE)
        assert e == Evidence(1, 2)
        assert e.collapse() is TV.FALSE
        assert e.hidden_tension == 1

    def test_no_tension_when_agreeing(self):
        assert merge_evidence(TV.TRUE, TV.PRESUMED_TRUE).hidden_tension == 0
        assert merge_evidence(TV.TRUE, TV.UNKNOWN).hidden_tension == 0

    def test_manifest_conflicts_report_no_hidden_tension(self):
        # 矛盾・保留は緊張が7値の側に現れているので隠れ緊張はない
        assert merge_evidence(TV.TRUE, TV.FALSE).collapse() is TV.CONTRADICTION
        assert merge_evidence(TV.TRUE, TV.FALSE).hidden_tension == 0
        assert merge_evidence(TV.PRESUMED_TRUE, TV.PRESUMED_FALSE).hidden_tension == 0

    def test_hidden_tension_only_at_the_two_off_lattice_points(self):
        witnesses = {
            merge_evidence(a, b)
            for a, b in itertools.product(TV, repeat=2)
            if merge_evidence(a, b).hidden_tension
        }
        assert witnesses == {Evidence(2, 1), Evidence(1, 2)}

    def test_fold_evidence_unknown_is_identity(self):
        assert fold_evidence([]) == Evidence.of(TV.UNKNOWN)
        for v in TV:
            assert fold_evidence([TV.UNKNOWN, v]).collapse() is v
