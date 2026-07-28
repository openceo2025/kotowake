"""書き出したコーパスの tier が互いに漏れていないことを固定する。

学習セットと評価セットが同じ命題（AST 族）を共有していたら、
評価は学習したものを測っているだけになる。表層が違っても同じである。

このセッションで実際に踏んだ失敗を再発させないためのテスト。
`v2_dev_pool_v2.jsonl` を dev に選んだが、train tier の 2283 件は
その 90 例のパラフレーズであり、族が 72/90 重なっていた。
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "examples" / "v2_corpus_train.jsonl"
DEV = ROOT / "examples" / "v2_corpus_dev.jsonl"
FROZEN = ROOT / "examples" / "v2_eval_phaseA.jsonl"

pytestmark = pytest.mark.skipif(
    not (TRAIN.exists() and DEV.exists()),
    reason="コーパスの書き出しが無い（scripts/corpus_export.py を実行する）",
)


def load(path: Path) -> list[dict]:
    return [
        json.loads(x)
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def families(rows: list[dict]) -> set[str]:
    return {
        (r.get("metadata") or {}).get("ast_family_id", "")
        for r in rows
    } - {""}


def inputs(rows: list[dict]) -> set[str]:
    return {str(r["input"]).strip() for r in rows}


class TestTrainDevIsolation:
    def test_no_shared_families(self):
        train, dev = load(TRAIN), load(DEV)
        shared = families(train) & families(dev)
        assert not shared, f"train と dev が族を共有している: {sorted(shared)[:5]}"

    def test_no_shared_inputs(self):
        train, dev = load(TRAIN), load(DEV)
        shared = inputs(train) & inputs(dev)
        assert not shared, f"train と dev が入力を共有している: {len(shared)} 件"


class TestFrozenIsUntouched:
    """凍結セットは最終測定専用。学習に一片も混ぜない。"""

    def test_no_frozen_inputs_in_train(self):
        frozen_inputs = inputs(load(FROZEN))
        shared = inputs(load(TRAIN)) & frozen_inputs
        assert not shared, f"凍結の入力が train に混入: {len(shared)} 件"

    def test_no_frozen_inputs_in_dev(self):
        frozen_inputs = inputs(load(FROZEN))
        shared = inputs(load(DEV)) & frozen_inputs
        assert not shared, f"凍結の入力が dev に混入: {len(shared)} 件"


class TestExportedRecordsAreUsable:
    def test_train_carries_the_residual(self):
        # このコーパスの価値は、規則層が解けない残差にある。
        rows = load(TRAIN)
        with_delta = sum(
            1 for r in rows if (r.get("metadata") or {}).get("has_delta")
        )
        assert with_delta >= len(rows) * 0.8, (
            f"delta を持つ例が {with_delta}/{len(rows)} しかない"
        )

    def test_train_records_record_their_judge(self):
        for row in load(TRAIN):
            meta = row.get("metadata") or {}
            assert meta.get("judge_model"), "judge が記録されていない"
            assert meta.get("generator_model") != meta.get("judge_model"), (
                "生成器と判定器が同一モデルでは独立した判定にならない"
            )
