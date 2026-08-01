"""書き出したコーパスの tier が互いに漏れていないことを固定する。

学習セットと評価セットが同じ命題（AST 族）を共有していたら、
評価は学習したものを測っているだけになる。表層が違っても同じである。

このセッションで実際に踏んだ失敗を再発させないためのテスト。
`v2_dev_pool_v2.jsonl` を dev に選んだが、train tier の 2283 件は
その 90 例のパラフレーズであり、族が 72/90 重なっていた。
"""

import hashlib
import json
from pathlib import Path

import pytest

from kotowake.v2.corpus.provenance import normalize_text

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "examples" / "v2_corpus_train_v3.jsonl"
DEV = ROOT / "examples" / "v2_corpus_dev_tierfix_v4.jsonl"
FROZEN_SEAL = ROOT / "docs" / "reports" / "v2-eval-phaseA-seal.json"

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
    return {normalize_text(str(r["input"])) for r in rows}


def candidate_ids(rows: list[dict]) -> set[str]:
    return {str(r.get("id") or r.get("example_id") or "") for r in rows} - {""}


def roots(rows: list[dict]) -> set[str]:
    return {
        str((r.get("metadata") or {}).get("root_example_id", "")) for r in rows
    } - {""}


def frozen_input_hashes() -> set[str]:
    seal = json.loads(FROZEN_SEAL.read_text(encoding="utf-8"))
    assert seal["state"] == "consumed"
    return set(seal["boundary"]["normalized_input_sha256"])


def input_hashes(rows: list[dict]) -> set[str]:
    return {
        hashlib.sha256(normalize_text(str(r["input"])).encode("utf-8")).hexdigest()
        for r in rows
    }


class TestTrainDevIsolation:
    def test_no_shared_candidate_ids(self):
        shared = candidate_ids(load(TRAIN)) & candidate_ids(load(DEV))
        assert not shared, f"train と dev が候補IDを共有している: {len(shared)} 件"

    def test_no_shared_families(self):
        train, dev = load(TRAIN), load(DEV)
        shared = families(train) & families(dev)
        assert not shared, f"train と dev が族を共有している: {sorted(shared)[:5]}"

    def test_no_shared_inputs(self):
        train, dev = load(TRAIN), load(DEV)
        shared = inputs(train) & inputs(dev)
        assert not shared, f"train と dev が入力を共有している: {len(shared)} 件"

    def test_no_shared_roots(self):
        shared = roots(load(TRAIN)) & roots(load(DEV))
        assert not shared, f"train と dev がrootを共有している: {len(shared)} 件"


class TestFrozenIsUntouched:
    """消費済み凍結は hash-only 境界で照合し、gold は開かない。"""

    @pytest.mark.skipif(not FROZEN_SEAL.exists(), reason="凍結 seal が無い")
    def test_no_frozen_inputs_in_train(self):
        shared = input_hashes(load(TRAIN)) & frozen_input_hashes()
        assert not shared, f"凍結の入力が train に混入: {len(shared)} 件"

    @pytest.mark.skipif(not FROZEN_SEAL.exists(), reason="凍結 seal が無い")
    def test_no_frozen_inputs_in_dev(self):
        shared = input_hashes(load(DEV)) & frozen_input_hashes()
        assert not shared, f"凍結の入力が dev に混入: {len(shared)} 件"

    @pytest.mark.parametrize("path", [TRAIN, DEV])
    def test_no_frozen_candidate_root_or_family_overlap(self, path: Path):
        boundary = json.loads(FROZEN_SEAL.read_text(encoding="utf-8"))["boundary"]
        data = load(path)
        shared = {
            "candidate_id": candidate_ids(data) & set(boundary["candidate_id"]),
            "root_example_id": roots(data) & set(boundary["root_example_id"]),
            "ast_family_id": families(data) & set(boundary["ast_family_id"]),
        }
        assert not any(shared.values()), {
            key: len(values) for key, values in shared.items() if values
        }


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
