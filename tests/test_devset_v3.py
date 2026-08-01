"""dev set v3 の構造的な健全性テスト（roadmap-v3 G3 / 道1）。

このセットは開発用の診断集合であり、消費済み凍結セットの代理分布とは
みなさない。通常テストは凍結 gold を開いたり採点したりしない。
"""

import hashlib
import json
from pathlib import Path

import pytest

from kotowake.v2.corpus.profile import capability_distance, profile_rows
from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.dataset import load_jsonl, validate_example

DEV_V3 = Path("examples/v2_dev_v3.jsonl")
FROZEN_SEAL = Path("docs/reports/v2-eval-phaseA-seal.json")

pytestmark = pytest.mark.skipif(
    not DEV_V3.exists(), reason="dev set v3 が未生成"
)


def rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def frozen_boundary() -> dict[str, list[str]]:
    seal = json.loads(FROZEN_SEAL.read_text(encoding="utf-8"))
    assert seal["state"] == "consumed"
    return dict(seal["boundary"])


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
    """hash-only 境界で凍結セットとの汚染がゼロであることを確認する。"""

    @pytest.mark.skipif(not FROZEN_SEAL.exists(), reason="凍結 seal が無い")
    def test_no_shared_input(self):
        mine = {
            hashlib.sha256(normalize_text(str(r["input"])).encode("utf-8")).hexdigest()
            for r in rows(DEV_V3)
        }
        frozen = set(frozen_boundary()["normalized_input_sha256"])
        assert mine & frozen == set()

    @pytest.mark.skipif(not FROZEN_SEAL.exists(), reason="凍結 seal が無い")
    def test_no_shared_ast_family(self):
        mine = {ast_family_id(str(r["target_jir"])) for r in rows(DEV_V3)} - {""}
        frozen = set(frozen_boundary()["ast_family_id"])
        assert mine & frozen == set()


class TestDistribution:
    """開発集合単体の能力層・述語・表現の偏りを検出する。"""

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
