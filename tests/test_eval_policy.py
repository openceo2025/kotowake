"""成果物の信頼アンカーが manifest の外にあることを固定する。

## なぜ自己 hash では足りないか

`manifest_sha256` の再計算は「この manifest は書き換えられていない」と
しか言わない。**偽データを作り、それに合わせた manifest を作り、
正しく自己署名すれば通る。**

追跡されたコード（`eval_policy.py`）に期待 commitment を書き固め、
それと照合して初めて「正しいものである」と言える。
成果物の更新には policy の変更が要る＝レビューと履歴に残る。
"""

import json
from pathlib import Path

import pytest

from kotowake.v2.dataset_roles import DatasetRoleError, require_policy
from kotowake.v2.eval_policy import (
    CALIBRATION_20260801_V2,
    EVALUATION_POLICIES,
    TRAIN_ACTIVE_V3,
    TRAIN_ACTIVE_V7_ROLECOV,
    DatasetPolicy,
    PolicyError,
    contract_of,
    require_same_contract,
    resolve,
)

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not TRAIN_ACTIVE_V3.resolved_dataset().exists(),
    reason="評価データセットが無い",
)


class TestPolicyResolution:
    def test_a_known_name_resolves(self):
        assert resolve("train-active-v3") is TRAIN_ACTIVE_V3

    def test_an_unknown_name_is_refused(self):
        with pytest.raises(PolicyError, match="policy に無い"):
            resolve("whatever-i-like")

    def test_policies_can_be_injected_for_tests(self):
        fake = DatasetPolicy(
            name="x", dataset_path="a", dataset_id="b", role="train", record_count=1
        )
        assert resolve("x", {"x": fake}) is fake

    def test_every_registered_artifact_is_accounted_for(self):
        # 旧版も残す。契約の版が違えば数字を直接比べられないので、
        # 消して置き換えると「比べられないものを並べた」ことが見えなくなる。
        assert set(EVALUATION_POLICIES) == {
            "train-active-v3",
            "calibration-20260801-v2",
            "train-active-v4",
            "calibration-20260805-v3",
            "train-active-v5",
            "calibration-20260806-v4",
            "train-active-v7-rolecov",
            "role-candidate-dev-v1",
            "role-candidate-dev-v2",
            "role-corpus-v2-train",
            "role-corpus-v2-candidate-dev",
            "role-corpus-v2-selector-tune",
            "role-corpus-v2-selector-holdout",
            "role-corpus-v3-train",
            "role-corpus-v3-candidate-dev",
            "role-corpus-v3-selector-tune",
            "role-corpus-v3-selector-holdout",
            "role-corpus-v4-train",
            "role-corpus-v4-selector-tune",
            "role-corpus-v5-train",
            "role-corpus-v5-selector-tune",
            "role-corpus-v6-train",
            "role-corpus-v6-selector-tune",
            "role-selector-tune-v7",
            "role-selector-holdout-v3",
            "role-selector-holdout-v4",
            "role-selector-holdout-v5",
            "role-selector-holdout-v6",
            "role-selector-holdout-v7",
            "role-selector-holdout-v8",
            "role-selector-holdout-v9",
            "role-selector-holdout-v10",
            "role-corpus-v16-train",
            "role-candidate-dev-v16",
            "role-selector-tune-v16",
            "role-selector-holdout-v16",
            "role-corpus-v17-train",
            "role-candidate-dev-v17",
            "role-selector-tune-v17",
            "role-selector-holdout-v17",
            "role-corpus-v18-train",
            "role-candidate-dev-v18",
            "role-selector-tune-v18",
            "role-selector-holdout-v18",
            "role-corpus-v19-train",
            "role-candidate-dev-v19",
            "role-selector-tune-v19",
            "role-selector-holdout-v19",
            "structural-corpus-v1-train",
            "structural-candidate-dev-v1",
            "structural-selector-tune-v1",
            "structural-selector-holdout-v1",
            "structural-corpus-v2-train",
            "structural-candidate-dev-v2",
            "structural-selector-tune-v2",
            "structural-selector-holdout-v2",
        }

    def test_every_artifact_declares_its_annotation_contract(self):
        # 版の宣言が無い成果物があれば、混在を検出できない。
        for name in EVALUATION_POLICIES:
            assert contract_of(name)

    def test_mixing_contract_versions_is_refused(self):
        assert require_same_contract("train-active-v5", "calibration-20260806-v4")
        with pytest.raises(PolicyError, match="注釈契約の版が混在"):
            require_same_contract("train-active-v3", "calibration-20260805-v3")


class TestTheRealArtifactsSatisfyTheirPolicy:
    def test_train_passes(self):
        evidence = require_policy("train-active-v3")
        assert evidence.record_count == 2370

    def test_rolecov_v7_passes(self):
        evidence = require_policy("train-active-v7-rolecov")
        assert evidence.record_count == 2374
        boundary = json.loads(
            TRAIN_ACTIVE_V7_ROLECOV.resolved_boundary().read_text(encoding="utf-8")
        )
        assert evidence.sha256 == boundary["source_sha256"].removeprefix("sha256:")

    def test_calibration_passes(self):
        evidence = require_policy("calibration-20260801-v2")
        assert evidence.record_count == 1187


class TestCorrectlyResignedFakesAreStillRejected:
    """**自己署名が正しくても**、policy の固定値と違えば通さない。"""

    def test_a_fake_train_with_a_correctly_signed_boundary_is_rejected(self, tmp_path):
        from kotowake.v2.eval_boundaries import BoundaryManifest

        data = tmp_path / "train.jsonl"
        data.write_text(
            "\n".join(
                json.dumps(
                    {
                        "input": f"文{i}",
                        "target_jir": "事実 F1: 為る() = 真",
                        "metadata": {"corpus_tier": "train"},
                    },
                    ensure_ascii=False,
                )
                for i in range(3)
            )
            + "\n",
            encoding="utf-8",
        )
        # 実物の manifest を土台に、偽データへ合わせて作り直し、正しく再署名する。
        original = json.loads(
            TRAIN_ACTIVE_V3.resolved_boundary().read_text(encoding="utf-8")
        )
        forged = BoundaryManifest.from_jsonable(original)
        from dataclasses import replace as _replace
        from kotowake.v2.dataset_roles import sha256_of

        forged = _replace(forged, source_sha256=sha256_of(data), record_count=3)
        forged = forged.with_commitment()   # 自己署名は正しい
        boundary = tmp_path / "b.json"
        boundary.write_text(
            json.dumps(forged.to_jsonable(), ensure_ascii=False), encoding="utf-8"
        )

        policy = DatasetPolicy(
            name="forged",
            dataset_path=str(data.relative_to(ROOT)) if data.is_relative_to(ROOT) else str(data),
            dataset_id=TRAIN_ACTIVE_V3.dataset_id,
            role="train",
            record_count=3,
            boundary_path=str(boundary),
            # policy の固定値は**元のまま**。偽 manifest の commitment とは違う。
            boundary_commitment=TRAIN_ACTIVE_V3.boundary_commitment,
        )
        with pytest.raises(DatasetRoleError, match="固定値と違う"):
            require_policy(policy)

    def test_a_fake_calibration_with_a_correctly_signed_audit_is_rejected(
        self, tmp_path
    ):
        from kotowake.v2.eval_materialize import (
            MATERIALIZATION_AUDIT_VERSION,
            _audit_commitment,
        )
        from kotowake.v2.dataset_roles import sha256_of

        data = tmp_path / "calibration.v2.jsonl"
        data.write_text(
            json.dumps(
                {
                    "input": "x",
                    "target_jir": "事実 F1: 為る() = 真",
                    "metadata": {
                        "corpus_tier": "evaluation_only",
                        "eval_split": "calibration",
                        "review_status": "approved",
                    },
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        unsigned = {
            "schema_version": MATERIALIZATION_AUDIT_VERSION,
            "outputs": {
                "calibration_v2": {
                    "file": "calibration.v2.jsonl",
                    "count": 1,
                    "sha256": sha256_of(data),
                }
            },
        }
        signed = dict(unsigned)
        signed["audit_sha256"] = _audit_commitment(unsigned)  # 自己署名は正しい
        audit = tmp_path / "audit.json"
        audit.write_text(json.dumps(signed, ensure_ascii=False), encoding="utf-8")

        policy = DatasetPolicy(
            name="forged",
            dataset_path=str(data),
            dataset_id="calibration",
            role="calibration",
            record_count=1,
            audit_path=str(audit),
            # 固定値は元のまま
            audit_commitment=CALIBRATION_20260801_V2.audit_commitment,
            audit_key="calibration_v2",
        )
        with pytest.raises(DatasetRoleError, match="固定値と違う"):
            require_policy(policy)


class TestPolicyMustPinSomething:
    def test_a_policy_without_a_commitment_is_refused(self, tmp_path):
        data = tmp_path / "d.jsonl"
        data.write_text(
            json.dumps(
                {"target_jir": "事実 F1: 為る() = 真", "metadata": {"corpus_tier": "train"}},
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        policy = DatasetPolicy(
            name="loose",
            dataset_path=str(data),
            dataset_id="x",
            role="train",
            record_count=1,
        )
        with pytest.raises(DatasetRoleError, match="固定するものが無ければ"):
            require_policy(policy)


class TestUpdatingAnArtifactRequiresAPolicyChange:
    """成果物を差し替えるには、追跡されたコードの変更が要る。"""

    def test_the_pinned_commitments_match_the_current_artifacts(self):
        boundary = json.loads(
            TRAIN_ACTIVE_V3.resolved_boundary().read_text(encoding="utf-8")
        )
        assert boundary["manifest_sha256"] == TRAIN_ACTIVE_V3.boundary_commitment

        audit = json.loads(
            CALIBRATION_20260801_V2.resolved_audit().read_text(encoding="utf-8")
        )
        assert audit["audit_sha256"] == CALIBRATION_20260801_V2.audit_commitment
