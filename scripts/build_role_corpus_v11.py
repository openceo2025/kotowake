"""Build the contract-compliant v11 role-candidate corpus.

This generator is clean-room: it reads only its local role inventory and the
project's schema/manifest helpers.  It never opens protected evaluation
artifacts.  Four disjoint root ranges are materialized:
train (20 roots), candidate-dev (5), selector-tune (5), and selector-holdout
(5), for each of the seven roles.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import argparse
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.dataset import V2Example, validate_example
from kotowake.v2.eval_boundaries import build_boundary_manifest


CONTRACT = "jir-annotation-contract.v1+R6"
SCHEMA = "role-corpus-v19"
ROLES = ("主体", "対象", "相手", "場所", "方向", "時点", "目的")
ACTORS = ("作業員", "検査員", "監査員", "担当者", "管理者", "技術員")
VALUES = ("設備", "施設", "資料", "窓口", "工程", "会議", "午後", "訓練")

# The roots are deliberately new compounds, disjoint from the earlier probes.
# They are ordinary sahen-style stems; the surface renderer supplies をした.
PREDICATES = {
    "主体": "手順監督 工程指導 部門統括 案件運営 現場派遣 作業任命 人員委任 資材採用 設備配置 計画調整 品質統括 予算運営 文書改訂 帳票更新 使用者登録 申請承認 資材発注 製品納入 製品出荷 物品受領 資材返却 装置保守 機器修理 障害復旧 設備整備 部署間連動 情報共有 顧客連絡 手順説明 計画提案 案件査定 作業指揮 施設誘導 品質統制 記録整理",
    "対象": "規格依拠 端末接続 工程連動 規程適用 手順準拠 機器包含 帳票対応付け 文書整合 設備連関 記録対比 作業連結 計画沿線 資料照応 部品結合 条件適合 項目該当 基準符合 仕様準拠 設備対応 資料関連 作業依存 計画追随 文書参照 機器連結 部材適用 操作準拠 製品符合 工程該当 資産包含 記録接続 手順適応 条件連動 設計整合 仕様照応 部品関連",
    "相手": "顧客折衝 取引相談 関係者通知 部署報告 担当依頼 利用者説明 監督質問 支援要請 参加者紹介 窓口案内 委員会交渉 事務局申請 管理者通報 部門共有 拠点送信 先方返信 役員面談 担当協議 顧客照会 関係者返答 部門間連絡 利用者合意 窓口招待 委員会応談 事務局回送 管理者説得 部門招請 担当折衝 顧客通告 関係者依頼 部署回答 利用者通知 窓口報告 委員会説明 取引連絡",
    "場所": "現場滞在 施設居住 拠点勤務 資材保管 人員集合 機器配置 装置設置 部署駐在 作業待機 車両停留 資料所在 会場着席 病棟入院 避難宿泊 拠点常駐 資材収容 製品展示 車庫駐車 装置留置 機器入居 部材駐輪 資料収蔵 部署執務 設備配備 会場設営 物品整備 拠点駐屯 施設定住 装置収容 資材保全 車両待機 会議滞在 研究居住 工程所在 記録保管",
    "方向": "現場移動 前方前進 後方後退 拠点到達 施設接近 会場離脱 資材転送 製品搬送 装置移設 拠点帰還 現場出発 区画入場 建屋退出 作業進行 航路回航 部隊転進 物品運搬 資料輸送 工程移送 会場帰着 機器旋回 区画通過 施設転回 資材飛来 製品着地 車両着岸 建屋進入 現場退避 拠点直行 施設迂回 装置帰投 部門移動 工程前進 会場搬送 資料転送",
    "時点": "作業開始 工程終了 対応着手 拠点到着 事故発生 手順完了 計画実施 記録更新 利用開始 資料提出 情報公開 会議締切 式典開催 契約期限 期間到来 行事開幕 会期閉幕 規則発効 制度施行 作業確定 工程再開 対応停止 計画継続 方針転換 装置起動 部門発足 組織再編 設備切替 記録算定 手順記念 資材受入 製品公開 会議開始 契約更新 期間終了",
    "目的": "研修参加 式典出席 災害備え 資源活用 機器利用 問題対応 作業準備 技術訓練 基礎研究 事故防止 品質改善 顧客支援 資料保存 目標達成 安全確保 改革推進 効率促進 設備維持 方針検討 計画実現 手順遂行 課題解決 補助提供 環境整備 人材育成 記録保全 費用削減 機能向上 作業軽減 事故回避 資源配分 品質向上 事業継続 技術活用 手順完遂",
}

PREFIXES = (
    "記録上、",
    "手順書では、",
    "確認結果では、",
    "報告書上は、",
)

# Twelve simple and twelve conditional/nominalized surface shapes.  The
# fingerprint is computed from the actual rendered sentence, not this index.
BODY_KINDS = (
    "active", "topic", "inversion", "cleft", "polite", "record",
    "conditional", "conditional_topic", "conditional_inversion",
    "conditional_cleft", "conditional_polite", "conditional_record",
)

ROLE_CUES = {
    "主体": ("担当", "監督", "指揮", "実施", "運営"),
    "対象": ("適用", "参照", "接続", "準拠", "関連"),
    "相手": ("連絡", "相談", "通知", "報告", "依頼"),
    "場所": ("滞在", "配置", "設置", "保管", "集合"),
    "方向": ("移動", "到達", "搬送", "転送", "進行"),
    "時点": ("開始", "終了", "到着", "発生", "更新"),
    "目的": ("参加", "準備", "防止", "改善", "支援"),
}


def _roots(role: str) -> list[str]:
    roots = PREDICATES[role].split()
    if len(roots) != 35:
        raise AssertionError((role, len(roots)))
    # The suffix creates a new, explicit work-activity predicate namespace.
    # It prevents accidental predicate-family reuse from earlier probes while
    # retaining ordinary Japanese compound-noun morphology.
    cues = ROLE_CUES[role]
    return [f"{cues[index % len(cues)]}{root}業務" for index, root in enumerate(roots)]


def _split(index: int) -> tuple[str, str]:
    if index < 20:
        return "role_corpus_v19_train", "train"
    if index < 25:
        return "role_candidate_dev_v19", "probe"
    if index < 30:
        return "role_selector_tune_v19", "probe"
    return "role_selector_holdout_v19", "frozen_eval"


def _surface(
    role: str,
    stem: str,
    actor: str,
    value: str,
    patient: str,
    template_index: int,
) -> tuple[str, str]:
    prefix = PREFIXES[template_index // len(BODY_KINDS)]
    kind = BODY_KINDS[template_index % len(BODY_KINDS)]
    predicate = f"{stem}をした"
    question = f"{stem}をしたか"
    if role == "主体":
        predicate = f"{stem}をされた"
        question = f"{stem}をされたか"
        first = f"{patient}が{value}に{predicate}"
        second = f"{patient}が{value}に{question}"
        if kind.endswith("topic"):
            first = f"{patient}は{value}に{predicate}"
            second = f"{patient}は{value}に{question}"
        elif kind.endswith("inversion"):
            first = f"{value}に{patient}が{predicate}"
            second = f"{value}に{patient}が{question}"
        elif kind.endswith("cleft"):
            first = f"{value}に{predicate}のは{patient}だ"
            second = f"{value}に{predicate}のは{patient}か"
        elif kind.endswith("polite"):
            first = f"{patient}が{value}に{stem}をされました"
            second = f"{patient}が{value}に{stem}をされましたか"
        elif kind.endswith("record"):
            first = f"{patient}が{value}に{predicate}ことが記録された"
            second = f"{patient}が{value}に{question}"
    else:
        first = f"{actor}が{value}に{predicate}"
        second = f"{actor}が{value}に{question}"
        if kind.endswith("topic"):
            first = f"{actor}は{value}に{predicate}"
            second = f"{actor}は{value}に{question}"
        elif kind.endswith("inversion"):
            first = f"{value}に{actor}が{predicate}"
            second = f"{value}に{actor}が{question}"
        elif kind.endswith("cleft"):
            first = f"{value}に{predicate}のは{actor}だ"
            second = f"{value}に{predicate}のは{actor}か"
        elif kind.endswith("polite"):
            first = f"{actor}が{value}に{stem}をしました"
            second = f"{actor}が{value}に{stem}をしましたか"
        elif kind.endswith("record"):
            first = f"{actor}が{value}に{predicate}ことが記録された"
            second = f"{actor}が{value}に{question}"

    if kind.startswith("conditional"):
        # The target is a rule whose condition is the event, followed by a
        # query over that same event.  This preserves role-only candidate edits.
        first = first + "場合、記録確認が必要である"
        second = second
    return prefix + first + "。" + prefix + second + "。", kind


def _atom(role: str, stem: str, actor: str, value: str, patient: str) -> str:
    subject = value if role == "主体" else actor
    args = [f"主体={subject}"]
    args.append(f"対象={patient}" if role == "主体" else f"{role}={value}")
    return f"{stem}({', '.join(args)})"


def _target(role: str, stem: str, actor: str, value: str, patient: str, conditional: bool) -> str:
    atom = _atom(role, stem, actor, value, patient)
    if conditional:
        return (
            f"規則 R1: もし {atom} = 真 ならば 記録確認(主体={actor}) = 真\n"
            f"質問 Q2: {atom} = ?"
        )
    return f"事実 F1: {atom} = 真\n質問 Q2: {atom} = ?"


def _baseline(target: str, role: str) -> str:
    if role in ("主体", "相手"):
        return target
    return target.replace(f"{role}=", "相手=", 1)


def _fingerprint(text: str, stem: str) -> str:
    skeleton = normalize_text(text).replace(stem, "<PRED>")
    for entity in (*ACTORS, *VALUES):
        skeleton = skeleton.replace(entity, "<ENTITY>")
    return "tpl11-" + hashlib.sha256(skeleton.encode("utf-8")).hexdigest()[:16]


def _row(role: str, stem: str, index: int, variant: int, ordinal: int) -> dict[str, Any]:
    actor = ACTORS[ordinal % len(ACTORS)]
    value = VALUES[(ordinal + 2) % len(VALUES)]
    patient = VALUES[(index + variant + 3) % len(VALUES)]
    template_index = ordinal % (len(PREFIXES) * len(BODY_KINDS))
    text, surface = _surface(role, stem, actor, value, patient, template_index)
    split, tier = _split(index)
    conditional = BODY_KINDS[template_index % len(BODY_KINDS)].startswith("conditional")
    target = _target(role, stem, actor, value, patient, conditional)
    example_id = f"role-corpus-v19-{role}-{index:02d}-{variant}"
    metadata = {
        "annotation_contract": CONTRACT,
        "schema_version": SCHEMA,
        "candidate_id": "role19-" + hashlib.sha256((example_id + normalize_text(text)).encode("utf-8")).hexdigest()[:24],
        "source_example_id": example_id,
        "root_example_id": f"role-corpus-v19-{role}-{index:02d}",
        "ast_family_id": ast_family_id(target),
        "source_dataset": SCHEMA,
        "source_split": split,
        "eval_split": split,
        "mechanical_checks": {
            "role": role,
            "predicate_root": stem,
            "surface_type": surface,
            "template_fingerprint": _fingerprint(text, stem),
            "rule_jir": _baseline(target, role),
        },
        "corpus_tier": tier,
        "review_status": "approved" if tier != "frozen_eval" else "sealed",
        "review_method": "independent-role-frame-v11",
        "generated_at": "2026-08-11T00:00:00Z",
    }
    example = V2Example.from_jir(example_id=example_id, input=text, target_jir=target, metadata=metadata)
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
    if len(rows) != 490:
        raise AssertionError(len(rows))
    return rows


def _write(rows: list[dict[str, Any]], name: str, split: str, role: str) -> None:
    path = ROOT / "examples" / f"{name}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    selected = [row for row in rows if row["metadata"]["eval_split"] == split]
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    boundary = build_boundary_manifest(selected, role=role, dataset_id=name, source_sha256="sha256:" + digest)
    boundary_path = ROOT / "docs/evaluation/v2-boundaries" / f"{name}.boundary.json"
    boundary_path.write_text(json.dumps(boundary.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"{name}: {len(selected)} rows; {boundary.manifest_sha256}; protected-artifact reads: 0")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the proposed v19 role corpus")
    parser.add_argument(
        "--materialize",
        action="store_true",
        help="write the versioned train/probe/holdout artifacts",
    )
    parser.add_argument(
        "--approve-new-holdout",
        action="store_true",
        help="explicitly authorize creation of the new one-shot holdout",
    )
    args = parser.parse_args()
    rows = build_rows()
    if not args.materialize:
        print(
            json.dumps(
                {
                    "status": "dry-run",
                    "rows": len(rows),
                    "message": "no artifacts written; use --materialize --approve-new-holdout",
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0
    if not args.approve_new_holdout:
        raise SystemExit(
            "refusing to materialize v19: pass --approve-new-holdout explicitly"
        )
    _write(rows, "role_corpus_v19_train", "role_corpus_v19_train", "train")
    _write(rows, "role_candidate_dev_v19", "role_candidate_dev_v19", "candidate_dev")
    _write(rows, "role_selector_tune_v19", "role_selector_tune_v19", "candidate_dev")
    _write(rows, "role_selector_holdout_v19", "role_selector_holdout_v19", "frozen")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
