"""データセットの同一性が hash で封鎖されていることを固定する。

## なぜ件数だけでは足りないか

初版は materialization audit の**件数しか**比べていなかった。
件数は同じまま 1 バイト書き換えた calibration が通る。
役割も、全行に `corpus_tier=train` を付けた別ファイルなら名乗れる。

**hash を検証しなければ封鎖にならない。**
"""

import json
from pathlib import Path

import pytest

from kotowake.v2.dataset_roles import (
    DatasetRole,
    DatasetRoleError,
    require_boundary,
    require_role,
    require_row_contract,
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


class TestTheRealArtifactsSatisfyTheirContracts:
    def test_train_matches_its_boundary_manifest(self):
        evidence = require_boundary(
            TRAIN, TRAIN_BOUNDARY, expected_dataset_id="active-train-v3"
        )
        assert evidence.role is DatasetRole.TRAIN
        assert evidence.record_count == 2370

    def test_calibration_matches_the_materialization_audit(self):
        evidence = require_role(CALIBRATION, DatasetRole.CALIBRATION, audit=AUDIT)
        assert evidence.record_count == 1187

    def test_every_calibration_row_carries_the_review_contract(self):
        count = require_row_contract(
            CALIBRATION,
            corpus_tier="evaluation_only",
            eval_split="calibration",
            review_status="approved",
        )
        assert count == 1187


class TestTamperingIsRejected:
    """件数を保ったまま中身を変えたものを拒否する。"""

    def test_a_one_byte_edit_with_the_same_count_is_rejected(self, tmp_path):
        rows = CALIBRATION.read_text(encoding="utf-8").splitlines()
        first = json.loads(rows[0])
        # 件数は変えない。入力を一文字だけ変える。
        first["input"] = str(first["input"]) + "。"
        rows[0] = json.dumps(first, ensure_ascii=False)
        tampered = tmp_path / "calibration.v2.jsonl"
        tampered.write_text("\n".join(rows) + "\n", encoding="utf-8")

        assert len(rows) == 1187, "件数は保たれている前提"
        assert sha256_of(tampered) != sha256_of(CALIBRATION)
        with pytest.raises(DatasetRoleError, match="SHA-256"):
            require_role(tampered, DatasetRole.CALIBRATION, audit=AUDIT)

    def test_a_file_renamed_to_the_expected_name_is_still_rejected(self, tmp_path):
        # 名前を合わせても hash は合わない。
        other = tmp_path / "calibration.v2.jsonl"
        other.write_text(
            json.dumps(
                {
                    "input": "x",
                    "target_jir": "事実 F1: 為る() = 真",
                    "metadata": {
                        "corpus_tier": "evaluation_only",
                        "eval_split": "calibration",
                    },
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(DatasetRoleError):
            require_role(other, DatasetRole.CALIBRATION, audit=AUDIT)


class TestAnyTrainTierFileCannotImpersonateTrainV3:
    """`corpus_tier=train` を付けただけでは train-v3 を名乗れない。"""

    def test_a_fabricated_train_file_fails_the_boundary(self, tmp_path):
        fake = tmp_path / "v2_corpus_train_v3.jsonl"
        fake.write_text(
            "\n".join(
                json.dumps(
                    {
                        "input": f"文{i}",
                        "target_jir": "事実 F1: 為る() = 真",
                        "metadata": {"corpus_tier": "train"},
                    },
                    ensure_ascii=False,
                )
                for i in range(2370)  # 件数まで合わせる
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(DatasetRoleError, match="SHA-256"):
            require_boundary(fake, TRAIN_BOUNDARY, expected_dataset_id="active-train-v3")

    def test_the_previous_train_version_is_rejected(self):
        older = ROOT / "examples" / "v2_corpus_train_v2.jsonl"
        if not older.exists():
            pytest.skip("train-v2 が無い")
        with pytest.raises(DatasetRoleError):
            require_boundary(
                older, TRAIN_BOUNDARY, expected_dataset_id="active-train-v3"
            )


class TestRowContract:
    def test_a_single_unapproved_row_fails(self, tmp_path):
        rows = CALIBRATION.read_text(encoding="utf-8").splitlines()
        first = json.loads(rows[0])
        first["metadata"]["review_status"] = "pending"
        rows[0] = json.dumps(first, ensure_ascii=False)
        path = tmp_path / "c.jsonl"
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        with pytest.raises(DatasetRoleError, match="review_status"):
            require_row_contract(path, review_status="approved")


class TestUnauthenticatedManifestsAreRejectedFirst:
    """commitment を持たない manifest / audit は、内容を見る前に落ちる。

    以前は内容（sha256 欄の有無）で判断していたが、真正性を先に見る
    ようにしたので、**署名の無いものはそこへ到達しない**。
    それが正しい順序である。
    """

    def test_a_manifest_without_a_commitment_is_rejected(self, tmp_path):
        manifest = tmp_path / "b.json"
        manifest.write_text(
            json.dumps({"dataset_id": "x", "role": "train", "record_count": 1}),
            encoding="utf-8",
        )
        data = tmp_path / "d.jsonl"
        data.write_text(
            json.dumps(
                {"target_jir": "事実 F1: 為る() = 真", "metadata": {"corpus_tier": "train"}},
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(DatasetRoleError, match="自己検証"):
            require_boundary(data, manifest)

    def test_an_audit_without_a_commitment_is_rejected(self, tmp_path):
        audit = tmp_path / "a.json"
        audit.write_text(
            json.dumps({"outputs": {"calibration_v2": {"count": 1}}}), encoding="utf-8"
        )
        data = tmp_path / "calibration.v2.jsonl"
        data.write_text(
            json.dumps(
                {
                    "target_jir": "事実 F1: 為る() = 真",
                    "metadata": {
                        "corpus_tier": "evaluation_only",
                        "eval_split": "calibration",
                    },
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(DatasetRoleError, match="自己検証"):
            require_role(data, DatasetRole.CALIBRATION, audit=audit)
