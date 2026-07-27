"""G2: VSA 代数のテスト。

束縛は厳密に可逆・ノルム保存・群をなすこと、束ねは可換・結合的であることを固定する。
これらが崩れると「語順自由は束ねの可換性の帰結」という主張が成り立たなくなる。
"""

import math

import pytest

from kotowake.vector.hyper import (
    DEFAULT_DIMENSION,
    bind,
    bundle,
    identity,
    inverse,
    magnitude,
    noise_floor,
    similarity,
    symbol_vector,
    unbind,
    zero,
)

D = 256  # テストは小さめの次元で回す（性質は次元に依らない）


def sym(name: str):
    return symbol_vector(name, D)


class TestSymbolVectors:
    def test_unit_phasors(self):
        for component in sym("太郎"):
            assert abs(component) == pytest.approx(1.0)

    def test_deterministic(self):
        assert sym("太郎") == sym("太郎")

    def test_distinct_symbols_differ(self):
        assert sym("太郎") != sym("花子")

    def test_unrelated_symbols_are_near_orthogonal(self):
        score = similarity(sym("太郎"), sym("花子"))
        assert abs(score) < noise_floor(D) * 6

    def test_self_similarity_is_one(self):
        assert similarity(sym("太郎"), sym("太郎")) == pytest.approx(1.0)

    def test_deterministic_across_processes(self):
        """組込み hash() を使っていたらプロセス間で変わる。"""
        import json
        import subprocess
        import sys

        code = (
            "import json;"
            "from kotowake.vector.hyper import symbol_vector;"
            "v = symbol_vector('太郎', 8);"
            "print(json.dumps([[c.real, c.imag] for c in v]))"
        )
        runs = []
        for seed in ("0", "999"):
            out = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True, text=True,
                env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"},
                check=True,
            )
            runs.append(json.loads(out.stdout))
        assert runs[0] == runs[1]


class TestBindingIsAGroup:
    def test_identity(self):
        v = sym("太郎")
        assert bind(v, identity(D)) == v

    def test_exact_inverse(self):
        a, b = sym("主体"), sym("太郎")
        recovered = unbind(bind(a, b), a)
        assert similarity(recovered, b) == pytest.approx(1.0, abs=1e-9)

    def test_inverse_is_involution(self):
        v = sym("太郎")
        assert similarity(inverse(inverse(v)), v) == pytest.approx(1.0, abs=1e-12)

    def test_commutative(self):
        a, b = sym("主体"), sym("太郎")
        assert similarity(bind(a, b), bind(b, a)) == pytest.approx(1.0, abs=1e-12)

    def test_associative(self):
        a, b, c = sym("a"), sym("b"), sym("c")
        left = bind(bind(a, b), c)
        right = bind(a, bind(b, c))
        assert similarity(left, right) == pytest.approx(1.0, abs=1e-12)

    def test_norm_preserving(self):
        a, b = sym("主体"), sym("太郎")
        assert magnitude(bind(a, b)) == pytest.approx(magnitude(a), rel=1e-9)

    def test_binding_moves_away_from_operands(self):
        # 束縛結果は元のどちらとも似ていない（これがあるから重ね合わせできる）
        a, b = sym("主体"), sym("太郎")
        bound = bind(a, b)
        assert abs(similarity(bound, a)) < noise_floor(D) * 6
        assert abs(similarity(bound, b)) < noise_floor(D) * 6

    def test_dimension_mismatch_raises(self):
        with pytest.raises(ValueError, match="dimension mismatch"):
            bind(symbol_vector("a", 8), symbol_vector("b", 16))


class TestBundlingIsCommutative:
    """語順自由の代数的な土台。"""

    def test_identity_element(self):
        v = sym("太郎")
        assert bundle([v, zero(D)]) == v

    def test_commutative_bit_exact(self):
        a, b, c = sym("a"), sym("b"), sym("c")
        assert bundle([a, b, c]) == bundle([c, a, b]) == bundle([b, c, a])

    def test_all_permutations_are_bit_identical(self):
        import itertools

        parts = [sym(f"s{i}") for i in range(5)]
        results = {bundle(list(p)) for p in itertools.permutations(parts)}
        assert len(results) == 1

    def test_associative_within_float_tolerance(self):
        # 入れ子にすると加算のグループ分けが変わるため、ビット一致までは保証しない。
        # ビット一致を保証するのは「同じ平坦な集合の順列」であり、
        # 語順自由に必要なのはそちらである（test_all_permutations_are_bit_identical）。
        a, b, c = sym("a"), sym("b"), sym("c")
        left = bundle([bundle([a, b]), c])
        right = bundle([a, bundle([b, c])])
        assert similarity(left, right) == pytest.approx(1.0, abs=1e-12)

    def test_bundle_stays_similar_to_members(self):
        parts = [sym(f"s{i}") for i in range(8)]
        composite = bundle(parts)
        # 理論値は概ね 1/sqrt(n)。床より十分上にあり、理論値付近に乗ること。
        expected = 1.0 / math.sqrt(len(parts))
        for part in parts:
            score = similarity(composite, part)
            assert score > noise_floor(D) * 3
            assert score == pytest.approx(expected, rel=0.4)

    def test_empty_bundle_is_zero(self):
        assert magnitude(bundle([])) == 0.0

    def test_dimension_mismatch_raises(self):
        with pytest.raises(ValueError, match="dimension mismatch"):
            bundle([symbol_vector("a", 8), symbol_vector("b", 16)])


class TestCrosstalk:
    """容量の限界を測る。神話ではなく実測値として記録する。"""

    def test_noise_floor_matches_theory(self):
        assert noise_floor(1024) == pytest.approx(1.0 / 32.0)

    def test_unbinding_from_a_bundle_recovers_the_filler(self):
        roles = [sym(f"役割{i}") for i in range(6)]
        fillers = [sym(f"値{i}") for i in range(6)]
        composite = bundle([bind(r, f) for r, f in zip(roles, fillers)])
        for role, filler in zip(roles, fillers):
            recovered = unbind(composite, role)
            assert similarity(recovered, filler) > 0.3

    def test_signal_degrades_gracefully_with_load(self):
        """束ねる対の数を増やすと信号が下がる。落ち方を記録しておく。"""
        scores = []
        for count in (2, 4, 8, 16, 32):
            roles = [symbol_vector(f"r{i}", 1024) for i in range(count)]
            fillers = [symbol_vector(f"f{i}", 1024) for i in range(count)]
            composite = bundle([bind(r, f) for r, f in zip(roles, fillers)])
            scores.append(similarity(unbind(composite, roles[0]), fillers[0]))
        # 単調に下がり、32対でもまだ床(0.031)より十分上にある
        assert scores == sorted(scores, reverse=True)
        assert scores[-1] > noise_floor(1024) * 3
        # おおよそ 1/sqrt(n) で落ちる
        assert scores[0] / scores[-1] == pytest.approx(math.sqrt(16), rel=0.5)
