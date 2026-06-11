"""7値真理値の演算テスト。CLAUDE.md §4 の否定表・併合表を行ごとに固定する。"""

import pytest

from kotowake.logic.truth_values import TruthValue as TV
from kotowake.logic.truth_values import merge, negate, strength, weaken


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
