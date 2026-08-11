"""P4-105B/C の受入契約。

評価 gold は読まず、train role-coverage 成果物と入力根拠付き候補の契約だけを
検証する。4行は人手で確認済みだが、derived fields は機械的再計算の対象である。
"""

import json
from pathlib import Path

import pytest

from kotowake.v2.dataset import V2Example, validate_example
from kotowake.v2.dataset_roles import require_policy
from kotowake.v2.eval_policy import resolve
from kotowake.v2.typed_candidates import PARTICLE_ROLES, typed_candidates


ROOT = Path(__file__).resolve().parents[1]
V7 = ROOT / "examples/v2_corpus_train_v7_rolecov.jsonl"


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_v7_rolecov_is_a_new_authenticated_train_artifact():
    policy = resolve("train-active-v7-rolecov")
    evidence = require_policy(policy)
    assert evidence.record_count == 2374
    rows = _rows(V7)
    assert len(rows) == policy.record_count
    reviewed = [row for row in rows if row["id"].startswith("rcq-v1-")]
    assert len(reviewed) == 4
    assert all(row["metadata"]["corpus_tier"] == "train" for row in reviewed)
    assert all(row["metadata"]["review_status"] == "approved" for row in reviewed)
    assert all(row["metadata"]["judge_prompt_version"].startswith("not_applicable") for row in reviewed)
    assert all("未レビュー" not in row["answer"] for row in reviewed)
    assert all(validate_example(V2Example.from_jsonable(row)) == [] for row in reviewed)
    assert all(row["metadata"]["mechanical_checks"]["trace_recomputed"] for row in reviewed)


def test_ni_inventory_is_explicit_and_deterministic():
    assert PARTICLE_ROLES["に"] == (
        "相手", "場所", "時点", "目的", "方向", "対象", "主体"
    )


@pytest.mark.parametrize(
    ("text", "rule", "expected"),
    [
        (
            "端末Kが規格Zに適合した。端末Kは規格Zに適合したか。",
            "事実 F1: 適合(主体=端末K) = 真\n質問 Q1: 適合(主体=端末K) = ?",
            "対象=規格Z",
        ),
        (
            "監査員に装置Kが封印された。装置Kは封印されたか。",
            "事実 F1: 封印(相手=監査員, 対象=装置K) = 真\n質問 Q1: 封印(相手=監査員, 対象=装置K) = ?",
            "主体=監査員",
        ),
        (
            "研究室が資料庫に標本Kを寄託した。研究室は標本Kを寄託したか。",
            "事実 F1: 寄託(主体=研究室, 対象=標本K) = 真\n質問 Q1: 寄託(主体=研究室, 対象=標本K) = ?",
            "相手=資料庫",
        ),
        (
            "処理系が新環境Zに移行した。処理系は新環境Zに移行したか。",
            "事実 F1: 移行(主体=処理系) = 真\n質問 Q1: 移行(主体=処理系) = ?",
            "方向=新環境Z",
        ),
    ],
)
def test_approved_role_seeds_are_reachable_from_input_grounded_candidates(
    text: str, rule: str, expected: str
):
    pool = typed_candidates(text, rule, max_candidates=64, depth=2)
    assert pool[0].operation == "rule"
    assert any(expected in candidate.jir for candidate in pool)
    assert all(candidate.jir.count("真") == rule.count("真") for candidate in pool)
    assert all(candidate.jir.count("?") == rule.count("?") for candidate in pool)
    assert all(candidate.jir.count("もし") == rule.count("もし") for candidate in pool)


def test_shared_compare_adapter_is_gated_to_role_operations():
    pytest.importorskip("torch")
    from kotowake.v2.p4_100 import generate_typed_candidates

    text = "端末Kが規格Zに適合した。端末Kは規格Zに適合したか。"
    rule = "事実 F1: 適合(主体=端末K) = 真\n質問 Q1: 適合(主体=端末K) = ?"
    candidates = generate_typed_candidates("seed", text, rule).candidates
    assert candidates[0].origin == "rule"
    assert any("typed:role_inject" in candidate.origin for candidate in candidates)
    assert all(
        candidate.origin == "rule"
        or all(part in {"role_relabel", "role_inject"} for part in candidate.origin.removeprefix("typed:").split("+"))
        for candidate in candidates
    )
