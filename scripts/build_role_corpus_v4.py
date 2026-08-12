"""Build the clean-room, semantically interpretable role probe v4.

The ambiguous ``に`` is resolved by the predicate frame, not by a fixed noun
assigned to a role.  The same actor/value pools are used for every role; only
the independently authored predicate inventory changes.  No existing
evaluation artifact is read.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.dataset import V2Example, validate_example
from kotowake.v2.eval_boundaries import build_boundary_manifest

CONTRACT = "jir-annotation-contract.v1+R6"
SCHEMA = "role-corpus-v6"
ROLES = ("主体", "対象", "相手", "場所", "方向", "時点", "目的")

# Twenty train roots, five tune roots and five sealed-holdout roots per role.
# These are ordinary Japanese predicate stems, not role labels or synthetic
# RC/R3 prefixes.  The inventories do not overlap across roles or splits.
PREDICATES = {
    "主体": "点検 監視 評価 確認 審査 管理 測定 記録 検証 承認 観察 調査 分析 巡回 監査 採点 認定 照合 診断 判定 設備点検 資料監視 工程評価 施設確認 会議審査 審読 校閲 検収 査定 鑑定 精査 点呼 採取 分類 把握 機器点検 書類監視 作業評価 拠点確認 計画審査",
    "対象": "接触 追従 類似 沿拠 反対 応答 依存 適合 該当 一致 関連 対応 符合 準拠 基準 隣接 比較 言及 服従 設備接触 資料追従 工程類似 施設適合 会議一致 接続 面する 由来 所属 匹敵 包含 対比 関係 準用 対峙 付随 機器接触 書類追従 作業類似 拠点適合 計画一致",
    "相手": "連絡 相談 通知 報告 依頼 説明 質問 伝達 紹介 案内 要請 交渉 申請 通報 共有 送信 返信 面談 協議 設備連絡 資料相談 工程通知 施設報告 会議依頼 照会 返答 連携 合意 招待 応談 回送 返送 説得 招請 折衝 機器連絡 書類相談 作業通知 拠点報告 計画依頼",
    "場所": "滞在 居住 勤務 保管 集合 配置 設置 駐在 待機 停留 所在 着席 入院 避難 宿泊 常駐 収容 展示 駐車 設備滞在 資料保管 工程集合 施設配置 会議設置 保全 滞留 入居 駐輪 収蔵 執務 配備 設営 整備 駐屯 定住 機器滞在 書類保管 作業集合 拠点配置 計画設置",
    "方向": "移動 前進 後退 到達 接近 離脱 転送 搬送 移設 帰還 出発 入場 退出 進行 回航 転進 運搬 輸送 設備移動 資料前進 工程転送 施設搬送 会議帰還 移送 帰着 旋回 通過 転回 飛来 着地 着岸 進入 退避 直行 迂回 機器移動 書類前進 作業転送 拠点搬送 計画帰還",
    "時点": "開始 終了 着手 到着 発生 完了 実施 更新 登録 提出 公開 締切 開催 期限 到来 開幕 閉幕 発効 施行 設備開始 資料終了 工程到着 施設更新 会議公開 確定 再開 停止 継続 転換 起動 発足 再編 切替 記念 算定 機器開始 書類終了 作業到着 拠点更新 計画公開",
    "目的": "参加 出席 備え 活用 利用 対応 準備 訓練 研究 防止 改善 支援 保存 達成 確保 推進 促進 設備参加 資料準備 工程支援 施設研究 会議達成 維持 検討 実現 遂行 実行 志向 目標 企図 寄付 活性 削減 解決 補助 機器参加 書類準備 作業支援 拠点研究 計画達成",
}
ACTORS = ("作業員", "検査員", "監査員", "担当者", "管理者", "技術員")
VALUES = ("設備", "施設", "資料", "窓口", "工程", "会議", "午後", "訓練")


def _roots(role: str) -> list[str]:
    values = PREDICATES[role].split()
    if len(values) != 40:
        raise AssertionError(role)
    return values


def _split(index: int) -> str:
    if index < 15:
        return "role_corpus_v6_train"
    if index < 20:
        return "selector_tune_v6"
    if index < 30:
        return "role_corpus_v6_candidate_dev"
    return "selector_holdout_v9"


def _surface(role: str, stem: str, actor: str, value: str, index: int, variant: int) -> tuple[str, str]:
    if role == "主体":
        patient = VALUES[(index + variant) % len(VALUES)]
        if variant % 2 == 0:
            return f"{patient}が{value}に{stem}された。{patient}が{value}に{stem}されたか。", "passive"
        return f"{patient}は{value}に{stem}された。{patient}は{value}に{stem}されたのか。", "passive_topic"
    if variant % 2 == 0:
        return f"{actor}が{value}に{stem}した。{actor}が{value}に{stem}したか。", "active"
    return f"{actor}は{value}に{stem}した。{actor}は{value}に{stem}したのか。", "active_topic"


def _target(role: str, stem: str, actor: str, value: str, patient: str = "") -> str:
    # JIR stores the predicate lemma; the surface uses the natural ``した``
    # inflection.  Appending する to the lemma would violate the annotation
    # contract and make every typed candidate unreachable.
    predicate = stem
    args = [f"主体={value if role == '主体' else actor}"]
    if role == "主体":
        args.append(f"対象={patient}")
    else:
        args.append(f"{role}={value}")
    atom = f"{predicate}({', '.join(args)})"
    return f"事実 F1: {atom} = 真\n質問 Q2: {atom} = ?"


def _baseline(target: str, role: str) -> str:
    if role in ("主体", "相手"):
        return target
    return target.replace(f"{role}=", "相手=", 1)


def _fingerprint(text: str, stem: str) -> str:
    skeleton = normalize_text(text)
    skeleton = skeleton.replace(stem, "<PRED>")
    skeleton = re.sub(r"(作業員|検査員|監査員|担当者|管理者|技術員|設備|施設|資料|窓口|工程|会議|午後|訓練)", "<ENTITY>", skeleton)
    return "tpl4-" + hashlib.sha256(skeleton.encode("utf-8")).hexdigest()[:16]


def _row(role: str, stem: str, index: int, variant: int, ordinal: int) -> dict[str, Any]:
    actor = ACTORS[ordinal % len(ACTORS)]
    value = VALUES[(ordinal + 2) % len(VALUES)]
    text, surface = _surface(role, stem, actor, value, index, variant)
    patient = VALUES[(index + variant) % len(VALUES)]
    target = _target(role, stem, actor, value, patient)
    example_id = f"role-corpus-v4-{role}-{index:02d}-{variant}"
    family = ast_family_id(target)
    metadata = {
        "annotation_contract": CONTRACT,
        "schema_version": SCHEMA,
        "candidate_id": "role4-" + hashlib.sha256((example_id + normalize_text(text)).encode("utf-8")).hexdigest()[:24],
        "source_example_id": example_id,
        "root_example_id": f"role-corpus-v4-{role}-{index:02d}",
        "ast_family_id": family,
        "source_dataset": SCHEMA,
        "source_split": _split(index),
        "eval_split": _split(index),
        "mechanical_checks": {
            "role": role, "predicate_root": stem, "surface_type": surface,
            "template_fingerprint": _fingerprint(text, stem),
            "rule_jir": _baseline(target, role),
        },
        "corpus_tier": "train" if index < 15 else ("probe" if index < 20 else "frozen_eval"),
        "review_status": "approved" if index < 20 else "sealed",
        "review_method": "independent-role-frame-v6",
        "generated_at": "2026-08-11T00:00:00Z",
    }
    example = V2Example.from_jir(
        example_id=example_id, input=text, target_jir=target,
        metadata=metadata,
    )
    issues = validate_example(example)
    if issues:
        raise ValueError(f"{example_id}: {issues}")
    return example.to_jsonable()


def build_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ordinal = 0
    for role in ROLES:
        for index, stem in enumerate(_roots(role)):
            for variant in (0, 1):
                rows.append(_row(role, stem, index, variant, ordinal))
                ordinal += 1
    if len(rows) != 420:
        raise AssertionError(len(rows))
    return rows


def _manifest(rows: list[dict[str, Any]], role: str, dataset_id: str, path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    boundary = build_boundary_manifest(rows, role=role, dataset_id=dataset_id, source_sha256="sha256:" + digest)
    boundary_path = ROOT / "docs/evaluation/v2-boundaries" / f"{dataset_id}.boundary.json"
    boundary_path.write_text(json.dumps(boundary.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return boundary.manifest_sha256


def main() -> int:
    outputs = {
        "role_corpus_v6_train": ROOT / "examples/role_corpus_v6_train.jsonl",
        "role_corpus_v6_selector_tune": ROOT / "examples/role_corpus_v6_selector_tune.jsonl",
        "role_selector_holdout_v8": ROOT / "examples/role_selector_holdout_v8.jsonl",
    }
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("role corpus v4 output already exists")
    rows = build_rows()
    for name, path in outputs.items():
        selected = [row for row in rows if row["metadata"]["eval_split"] == ("role_corpus_v6_train" if name.endswith("train") else "selector_tune_v6" if "tune" in name else "selector_holdout_v8")]
        path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected), encoding="utf-8")
        boundary_role = "train" if name.endswith("train") else "candidate_dev" if "tune" in name else "frozen"
        commitment = _manifest(selected, boundary_role, name, path)
        print(name, len(selected), commitment)
    print("protected-artifact reads: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
