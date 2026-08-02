"""データセットの役割検証が fail-closed であることを固定する。

`build_lexicon` は名前に dev / frozen / eval / test を含むパスを拒否していた。
だが `calibration.v2.jsonl` はそのどれも含まない。**calibration を
`--train` に渡せば評価集合の gold から語彙が作られる。**
名前の推定は、名前が変われば黙って破れる。

ここでは誤配線を実際に再現し、始まる前に落ちることを確かめる。
"""

import json

import pytest

from kotowake.v2.dataset_roles import (
    DatasetRole,
    DatasetRoleError,
    assert_lexicon_came_from,
    infer_role,
    require_distinct,
    require_role,
    require_training_source,
    sha256_of,
)


def write(path, rows):
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def train_row(predicate="確認する"):
    return {
        "input": "前田が帳簿を確認した。",
        "target_jir": f"事実 F1: {predicate}(主体=前田, 対象=帳簿) = 真",
        "metadata": {"corpus_tier": "train", "source_split": "train"},
    }


def calibration_row(predicate="点検する"):
    return {
        "input": "検査担当1237が設備記録1237を点検した。",
        "target_jir": f"事実 F1: {predicate}(主体=検査担当1237) = 真",
        "metadata": {
            "corpus_tier": "evaluation_only",
            "eval_split": "calibration",
            "review_status": "approved",
        },
    }


def internal_row():
    return {
        "input": "x",
        "target_jir": "事実 F1: 為る() = 真",
        "metadata": {"corpus_tier": "evaluation_only", "eval_split": "internal_test"},
    }


class TestRoleComesFromContentNotFilename:
    def test_a_train_corpus_is_recognised(self, tmp_path):
        path = write(tmp_path / "anything.jsonl", [train_row()])
        assert infer_role(path).role is DatasetRole.TRAIN

    def test_calibration_is_recognised_under_a_harmless_name(self, tmp_path):
        # 名前に dev / eval / test を含まない。名前では防げない。
        path = write(tmp_path / "calibration.v2.jsonl", [calibration_row()])
        assert infer_role(path).role is DatasetRole.CALIBRATION

    def test_a_mixed_file_is_unknown_not_majority_vote(self, tmp_path):
        # 多数決で train にすると、少数の評価行が語彙へ紛れ込む。
        path = write(tmp_path / "mixed.jsonl", [train_row()] * 9 + [calibration_row()])
        assert infer_role(path).role is DatasetRole.UNKNOWN


class TestTheMiswiringIsRejectedBeforeAnythingIsRead:
    """監査が指摘した穴を再現する。"""

    def test_calibration_cannot_be_used_as_a_training_source(self, tmp_path):
        path = write(tmp_path / "calibration.v2.jsonl", [calibration_row()])
        with pytest.raises(DatasetRoleError, match="学習・語彙構築に使うことはできない"):
            require_training_source(path)

    def test_internal_test_cannot_be_used_as_a_training_source(self, tmp_path):
        path = write(tmp_path / "internal_test.v2.jsonl", [internal_row()])
        with pytest.raises(DatasetRoleError):
            require_training_source(path)

    def test_an_unknown_role_cannot_be_used_as_a_training_source(self, tmp_path):
        path = write(tmp_path / "x.jsonl", [{"input": "a", "target_jir": "事実 F1: 為る() = 真"}])
        with pytest.raises(DatasetRoleError):
            require_training_source(path)

    def test_a_train_corpus_is_allowed(self, tmp_path):
        path = write(tmp_path / "train.jsonl", [train_row()])
        assert require_training_source(path).role is DatasetRole.TRAIN


class TestRequireRole:
    def test_the_wrong_role_is_rejected(self, tmp_path):
        path = write(tmp_path / "a.jsonl", [calibration_row()])
        with pytest.raises(DatasetRoleError, match="役割が違う"):
            require_role(path, DatasetRole.TRAIN)

    def test_a_consumed_internal_set_is_rejected_outright(self, tmp_path):
        path = write(tmp_path / "b.jsonl", [internal_row()])
        with pytest.raises(DatasetRoleError):
            require_role(path, DatasetRole.CALIBRATION)

    def test_an_empty_file_is_rejected(self, tmp_path):
        path = tmp_path / "empty.jsonl"
        path.write_text("", encoding="utf-8")
        with pytest.raises(DatasetRoleError, match="空"):
            infer_role(path)

    def test_a_missing_file_is_rejected(self, tmp_path):
        with pytest.raises(DatasetRoleError, match="無い"):
            infer_role(tmp_path / "nope.jsonl")


class TestAuditAgreement:
    """audit との照合は file / count / sha256 の三つで行う。

    件数だけを比べていた版は、件数を保ったまま中身を書き換えた集合を
    通した。詳しい検査は `tests/test_dataset_identity.py`。

    ここで作る audit は**正規の commitment を持つ**。commitment が無い
    ものは真正性の段階で落ちてしまい、その先の内容検査を試せない。
    """

    def _audit(self, tmp_path, **entry):
        from kotowake.v2.eval_materialize import (
            MATERIALIZATION_AUDIT_VERSION,
            _audit_commitment,
        )

        unsigned = {
            "schema_version": MATERIALIZATION_AUDIT_VERSION,
            "outputs": {"calibration_v2": entry},
        }
        signed = dict(unsigned)
        signed["audit_sha256"] = _audit_commitment(unsigned)
        path = tmp_path / "audit.json"
        path.write_text(json.dumps(signed, ensure_ascii=False), encoding="utf-8")
        return path

    def test_a_count_mismatch_is_rejected(self, tmp_path):
        path = write(tmp_path / "calibration.v2.jsonl", [calibration_row()] * 3)
        audit = self._audit(
            tmp_path, file="calibration.v2.jsonl", count=99, sha256=sha256_of(path)
        )
        with pytest.raises(DatasetRoleError, match="件数が audit と合わない"):
            require_role(path, DatasetRole.CALIBRATION, audit=audit)

    def test_a_matching_entry_is_accepted(self, tmp_path):
        path = write(tmp_path / "calibration.v2.jsonl", [calibration_row()] * 3)
        audit = self._audit(
            tmp_path, file="calibration.v2.jsonl", count=3, sha256=sha256_of(path)
        )
        assert require_role(path, DatasetRole.CALIBRATION, audit=audit).record_count == 3

    def test_a_missing_audit_entry_is_rejected(self, tmp_path):
        from kotowake.v2.eval_materialize import (
            MATERIALIZATION_AUDIT_VERSION,
            _audit_commitment,
        )

        path = write(tmp_path / "calibration.v2.jsonl", [calibration_row()])
        unsigned = {
            "schema_version": MATERIALIZATION_AUDIT_VERSION,
            "outputs": {},
        }
        signed = dict(unsigned)
        signed["audit_sha256"] = _audit_commitment(unsigned)
        audit = tmp_path / "audit.json"
        audit.write_text(json.dumps(signed, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(DatasetRoleError, match="audit の outputs に"):
            require_role(path, DatasetRole.CALIBRATION, audit=audit)

    def test_a_content_change_with_the_same_count_is_rejected(self, tmp_path):
        path = write(tmp_path / "calibration.v2.jsonl", [calibration_row()] * 3)
        audit = self._audit(
            tmp_path, file="calibration.v2.jsonl", count=3, sha256=sha256_of(path)
        )
        # 件数は同じまま中身を変える
        write(tmp_path / "calibration.v2.jsonl", [calibration_row("確認する")] * 3)
        with pytest.raises(DatasetRoleError, match="SHA-256"):
            require_role(path, DatasetRole.CALIBRATION, audit=audit)


class TestSamePathIsRejected:
    def test_using_one_file_for_two_roles_is_rejected(self, tmp_path):
        path = write(tmp_path / "same.jsonl", [train_row()])
        with pytest.raises(DatasetRoleError, match="同じパス"):
            require_distinct(path, path)

    def test_distinct_paths_are_accepted(self, tmp_path):
        a = write(tmp_path / "a.jsonl", [train_row()])
        b = write(tmp_path / "b.jsonl", [calibration_row()])
        require_distinct(a, b)


class TestLexiconProvenance:
    """共有の有無では還流を判定できない。訓練元から作れるかで判定する。"""

    def test_a_predicate_absent_from_training_is_caught(self, tmp_path):
        training = write(tmp_path / "train.jsonl", [train_row("確認する")])
        with pytest.raises(DatasetRoleError, match="還流の疑い"):
            assert_lexicon_came_from(["確認する", "点検する"], training)

    def test_a_lexicon_from_training_alone_passes(self, tmp_path):
        training = write(tmp_path / "train.jsonl", [train_row("確認する")])
        assert_lexicon_came_from(["確認する"], training)

    def test_sharing_a_predicate_with_evaluation_is_not_itself_leakage(self, tmp_path):
        # 訓練側にもある述語なら、評価側と重なっていても正常である。
        training = write(tmp_path / "train.jsonl", [train_row("点検する")])
        assert_lexicon_came_from(["点検する"], training)
