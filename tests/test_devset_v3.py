"""dev set v3 の健全性テスト（roadmap-v3 G3 / 道1）。

このセットは「凍結セットを予測する開発セット」として作られた。
その性質が壊れたら検出できるように固定する。
"""

import json
from pathlib import Path

import pytest

from kotowake.v2.corpus.profile import capability_distance, profile_rows
from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.dataset import load_jsonl, validate_example

DEV_V3 = Path("examples/v2_dev_v3.jsonl")
FROZEN = Path("examples/v2_eval_phaseA.jsonl")

pytestmark = pytest.mark.skipif(
    not DEV_V3.exists(), reason="dev set v3 が未生成"
)


def rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class TestIntegrity:
    def test_all_examples_are_valid(self):
        for example in load_jsonl(DEV_V3):
            assert validate_example(example) == [], example.example_id

    def test_ids_are_unique(self):
        ids = [r["id"] for r in rows(DEV_V3)]
        assert len(ids) == len(set(ids))

    def test_inputs_are_unique_after_normalization(self):
        inputs = [normalize_text(str(r["input"])) for r in rows(DEV_V3)]
        assert len(inputs) == len(set(inputs))

    def test_metadata_is_complete(self):
        for row in rows(DEV_V3):
            metadata = row["metadata"]
            for key in (
                "capability",
                "operator",
                "register",
                "hardness",
                "residual_type",
                "split",
            ):
                assert metadata.get(key), f"{row['id']} は {key} を欠く"
            assert metadata["split"] == "dev_v3"


class TestNoFrozenContamination:
    """凍結セットとの汚染がゼロであること（最重要）。"""

    @pytest.mark.skipif(not FROZEN.exists(), reason="凍結セットが無い")
    def test_no_shared_input(self):
        mine = {normalize_text(str(r["input"])) for r in rows(DEV_V3)}
        frozen = {normalize_text(str(r["input"])) for r in rows(FROZEN)}
        assert mine & frozen == set()

    @pytest.mark.skipif(not FROZEN.exists(), reason="凍結セットが無い")
    def test_no_shared_ast_family(self):
        mine = {ast_family_id(str(r["target_jir"])) for r in rows(DEV_V3)} - {""}
        frozen = {ast_family_id(str(r["target_jir"])) for r in rows(FROZEN)} - {""}
        assert mine & frozen == set()


class TestDistribution:
    """凍結セットの分布に寄せていること。"""

    def test_capability_distance_is_small(self):
        # 旧 dev_tune は 0.580、旧 dev_eval は 0.567 だった
        distance = capability_distance(profile_rows("dev_v3", rows(DEV_V3)))
        assert distance < 0.10, distance

    def test_predicate_diversity_is_high(self):
        # 旧 dev プールは 0.23〜0.34。凍結は 1.21。
        profile = profile_rows("dev_v3", rows(DEV_V3))
        assert profile.predicates_per_row > 0.8, profile.predicates_per_row

    def test_no_degeneracy_warnings(self):
        assert profile_rows("dev_v3", rows(DEV_V3)).degeneracy_warnings() == ()

    def test_all_capability_levels_present(self):
        capabilities = {r["metadata"]["capability"] for r in rows(DEV_V3)}
        assert capabilities == {"L0", "L1", "L2", "L3", "L4", "L5", "L6"}

    def test_residual_share_is_substantial(self):
        data = rows(DEV_V3)
        residual = sum(1 for r in data if r["metadata"]["hardness"] == "residual")
        assert residual / len(data) > 0.30

    def test_registers_are_varied(self):
        registers = {r["metadata"]["register"] for r in rows(DEV_V3)}
        assert len(registers) >= 5, registers


class TestPredictiveValidity:
    """凍結セットを予測すること — このセットの存在理由。"""

    @pytest.mark.skipif(not FROZEN.exists(), reason="凍結セットが無い")
    def test_rule_bridge_score_is_close_to_frozen(self):
        from kotowake.evaluation.v2 import evaluate_jir_prediction
        from kotowake.nlp.converter import natural_to_jir

        def rate(data: list[dict]) -> float:
            hit = 0
            for row in data:
                try:
                    predicted = natural_to_jir(str(row["input"]))
                    if evaluate_jir_prediction(
                        predicted, str(row["target_jir"])
                    ).content_match:
                        hit += 1
                except Exception:
                    pass
            return hit / len(data)

        mine = rate(rows(DEV_V3))
        frozen = rate(rows(FROZEN))
        # 旧 dev_eval は +38.3pt ずれていた。15pt 以内なら代理として使える。
        assert abs(mine - frozen) < 0.15, f"dev_v3={mine:.1%} frozen={frozen:.1%}"
