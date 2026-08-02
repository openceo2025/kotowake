"""偽データと偽 manifest を対で作っても通らないことを固定する。

## 何が抜けていたか

manifest / audit の**内容**だけを照合していた。
偽 calibration と、そこに合わせた偽 audit を対で作れば通る。

`load_boundary_manifest` と `load_materialization_audit` は
manifest 自身の commitment（`manifest_sha256` / `audit_sha256`）を
再計算して照合する。**それを通さなければ封鎖にならない。**

## 拒否は下流処理より前に起きること

語彙構築・CUDA 初期化・訓練より前に落ちなければ、
評価集合の述語が語彙へ入ってからの拒否になる。
"""

import json
from pathlib import Path

import pytest

from kotowake.models.candidate_pool import GoldLeakError, build_lexicon
from kotowake.v2.dataset_roles import (
    DatasetRole,
    DatasetRoleError,
    require_boundary,
    require_role,
    sha256_of,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "examples" / "v2_corpus_train_v3.jsonl"
TRAIN_BOUNDARY = (
    ROOT / "docs" / "evaluation" / "v2-boundaries" / "train-active-v3.boundary.json"
)
CALIBRATION = (
    ROOT / "examples" / "evaluation_v2" / "20260801-v2" / "calibration.v2.jsonl"
)
AUDIT = (
    ROOT / "examples" / "evaluation_v2" / "20260801-v2" / "materialization-audit.json"
)

pytestmark = pytest.mark.skipif(
    not (TRAIN.exists() and CALIBRATION.exists() and AUDIT.exists()),
    reason="評価データセットが無い",
)


def write_rows(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


class TestFakeDataWithMatchingFakeManifestIsRejected:
    """内容を合わせただけの manifest では通らない。"""

    def test_a_fabricated_train_and_boundary_pair_fails(self, tmp_path):
        fake_data = write_rows(
            tmp_path / "v2_corpus_train_v3.jsonl",
            [
                {
                    "input": f"文{i}",
                    "target_jir": "事実 F1: 為る() = 真",
                    "metadata": {"corpus_tier": "train"},
                }
                for i in range(5)
            ],
        )
        # データに合わせて manifest を作る。commitment は付けない。
        fake_boundary = tmp_path / "b.json"
        fake_boundary.write_text(
            json.dumps(
                {
                    "schema_version": "kotowake.boundary-manifest.v1",
                    "dataset_id": "active-train-v3",
                    "role": "train",
                    "record_count": 5,
                    "source_sha256": sha256_of(fake_data),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        with pytest.raises(DatasetRoleError):
            require_boundary(
                fake_data, fake_boundary, expected_dataset_id="active-train-v3"
            )

    def test_a_fabricated_calibration_and_audit_pair_fails(self, tmp_path):
        fake_data = write_rows(
            tmp_path / "calibration.v2.jsonl",
            [
                {
                    "input": "x",
                    "target_jir": "事実 F1: 為る() = 真",
                    "metadata": {
                        "corpus_tier": "evaluation_only",
                        "eval_split": "calibration",
                        "review_status": "approved",
                    },
                }
            ],
        )
        fake_audit = tmp_path / "audit.json"
        fake_audit.write_text(
            json.dumps(
                {
                    "outputs": {
                        "calibration_v2": {
                            "file": "calibration.v2.jsonl",
                            "count": 1,
                            "sha256": sha256_of(fake_data),
                        }
                    }
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        with pytest.raises(DatasetRoleError, match="自己検証"):
            require_role(fake_data, DatasetRole.CALIBRATION, audit=fake_audit)

    def test_a_tampered_boundary_manifest_fails_its_own_commitment(self, tmp_path):
        manifest = json.loads(TRAIN_BOUNDARY.read_text(encoding="utf-8"))
        manifest["record_count"] = 9999  # commitment は元のまま
        tampered = tmp_path / "b.json"
        tampered.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(DatasetRoleError, match="自己検証"):
            require_boundary(TRAIN, tampered, expected_dataset_id="active-train-v3")

    def test_a_tampered_audit_fails_its_own_commitment(self, tmp_path):
        audit = json.loads(AUDIT.read_text(encoding="utf-8"))
        audit["outputs"]["calibration_v2"]["count"] = 1
        tampered = tmp_path / "audit.json"
        tampered.write_text(json.dumps(audit, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(DatasetRoleError, match="自己検証"):
            require_role(CALIBRATION, DatasetRole.CALIBRATION, audit=tampered)


class TestTheRealArtifactsStillPass:
    def test_the_real_boundary_authenticates(self):
        assert (
            require_boundary(
                TRAIN, TRAIN_BOUNDARY, expected_dataset_id="active-train-v3"
            ).record_count
            == 2370
        )

    def test_the_real_audit_authenticates(self):
        assert (
            require_role(CALIBRATION, DatasetRole.CALIBRATION, audit=AUDIT).record_count
            == 1187
        )


class TestLexiconBuildingIsGuardedByHash:
    """語彙構築の口そのものに hash を通す。CLI だけでは飾りになる。"""

    def test_the_real_train_builds_a_lexicon(self):
        lexicon = build_lexicon(
            [TRAIN],
            boundary=TRAIN_BOUNDARY,
            expected_dataset_id="active-train-v3",
        )
        assert lexicon

    def test_a_tier_only_train_file_is_rejected_at_the_lexicon(self, tmp_path):
        # 役割検査だけなら通ってしまうファイル。hash で落ちること。
        fake = write_rows(
            tmp_path / "v2_corpus_train_v3.jsonl",
            [
                {
                    "target_jir": "事実 F1: 為る() = 真",
                    "metadata": {"corpus_tier": "train"},
                }
            ],
        )
        with pytest.raises(GoldLeakError):
            build_lexicon(
                [fake],
                boundary=TRAIN_BOUNDARY,
                expected_dataset_id="active-train-v3",
            )

    def test_calibration_is_rejected_at_the_lexicon(self):
        with pytest.raises(GoldLeakError, match="学習・語彙構築に使うことはできない"):
            build_lexicon([CALIBRATION])


class TestRejectionHappensBeforeExpensiveWork:
    """拒否がデータ読込・CUDA より前であること。

    `build_lexicon` は role 検査を通ってからでないと本文を読まない。
    読んでから落としたのでは、述語が語彙へ入った後になる。
    """

    def test_the_lexicon_is_not_built_from_a_rejected_source(self, tmp_path):
        marker = write_rows(
            tmp_path / "calibration.v2.jsonl",
            [
                {
                    "target_jir": "事実 F1: 秘密の述語(主体=X) = 真",
                    "metadata": {
                        "corpus_tier": "evaluation_only",
                        "eval_split": "calibration",
                    },
                }
            ],
        )
        with pytest.raises(GoldLeakError):
            build_lexicon([marker])
        # 例外が出た以上、語彙は返っていない。述語は外へ出ていない。
