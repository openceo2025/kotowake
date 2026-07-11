"""Build a dev pool for rule/prompt iteration — separate from the frozen test set.

Follows docs/eval-set-phaseA-spec.md schema.  Uses entity names, predicates, and
domains that DO NOT appear in the frozen test set (examples/v2_eval_phaseA.jsonl).

Thick on:
  - paraphrase (different ways to say the same logical content)
  - L2 (exceptions / priorities)
  - L5 (closed world / only / domain closure)

All examples validated through V2Example.from_jir (parse→AST→infer→trace) before
being committed.

Usage:
  python3 scripts/build_dev_pool.py
  # → examples/v2_dev_pool.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kotowake.v2.dataset import V2Example

OUTPUT = Path("examples/v2_dev_pool.jsonl")

# ══════════════════════════════════════════════════════════════════════════════
# Entity name pool — deliberately different from frozen test's names
# (test uses 佐藤/鈴木/高橋/田中/渡辺/伊藤/山本/中村/小林/加藤/吉田/山口/松本/井上/木村/林/斉藤/清水/森/池田/etc.)
# ══════════════════════════════════════════════════════════════════════════════

_NAMES = [
    "大田", "石川", "小野", "藤田", "岡本", "長谷川", "山崎", "横山", "杉本",
    "前田", "原田", "宮本", "内田", "藤原", "村上", "中島", "大野", "片山",
    "武田", "安田", "上野", "今井", "坂本", "大島", "野村", "平田", "柴田",
    "酒井", "篠原", "酒井", "大谷",
]

_DEPARTMENTS = ["総務部", "経理部", "営業部", "開発部", "法務部", "広報部"]
_PRODUCTS = ["製品X", "部品Z", "システムW", "モジュールQ", "ユニットP"]
_DOCUMENTS = ["稟議書", "見積仕様書", "検収書", "作業日報", "品質記録", "安全管理表"]
_ROOMS = ["会議室B", "研修室", "応接室C", "大会議室", "相談室"]
_SERVICES = ["クラウドストレージ", "VPNサービス", "認証基盤", "監視ツール", "バックアップ"]

# Predicates deliberately different from frozen test
_CONDITIONS = [
    "承認済", "検証完了", "予算確保", "人員配置済", "リスク評価済",
    "セキュリティ審査済", "動作確認済", "法務確認済",
]


def _validate(name: str, jir: str) -> dict:
    """Validate example through the deterministic pipeline."""
    try:
        V2Example.from_jir(example_id=name, input="", target_jir=jir)
        return {"ok": True, "error": ""}
    except Exception as e:
        return {"ok": False, "error": str(e)[:200]}


def _write(examples: list[dict], path: Path) -> tuple[int, int]:
    """Write and validate examples. Returns (written, failed)."""
    written = 0
    failed = 0
    with path.open("w", encoding="utf-8") as f:
        for i, ex in enumerate(examples, 1):
            # Auto-generate JIR-derived fields via V2Example
            try:
                v2 = V2Example.from_jir(
                    example_id=ex["id"],
                    input=ex["input"],
                    target_jir=ex["target_jir"],
                    metadata=ex["metadata"],
                )
            except Exception as e:
                print(f"  SKIP {ex['id']}: JIR validation failed: {e}")
                failed += 1
                continue
            record = {
                "id": v2.example_id,
                "input": v2.input,
                "target_jir": v2.target_jir,
                "metadata": v2.metadata,
                "logic_result": v2.logic_result.to_jsonable() if v2.logic_result else {},
                "answer": v2.answer,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    return written, failed


# ══════════════════════════════════════════════════════════════════════════════
# Generators by level
# ══════════════════════════════════════════════════════════════════════════════

def _l0_simple_facts():
    """L0 easy: simple facts, questions, negation, modality."""
    examples = []
    tid = 0

    for name in _NAMES[:8]:
        for doc in _DOCUMENTS[:4]:
            tid += 1
            examples.append({
                "id": f"dev-l0-e-{tid:03d}",
                "input": f"{name}が{doc}を作成した。{name}は{doc}を作成したか？",
                "target_jir": (
                    f"事実 F1: 作成する(主体={name}, 対象={doc}) = 真\n"
                    f"質問 Q1: 作成する(主体={name}, 対象={doc}) = ?"
                ),
                "metadata": {"capability": "L0", "operator": "FACT/QUERY",
                             "register": "formal", "hardness": "easy",
                             "residual_type": "none", "source": "dev_pool"},
            })

    # Negation
    for name in _NAMES[8:16]:
        for doc in _DOCUMENTS[2:5]:
            tid += 1
            examples.append({
                "id": f"dev-l0-e-{tid:03d}",
                "input": f"{name}は{doc}を確認していない。{name}は{doc}を確認したか？",
                "target_jir": (
                    f"事実 F1: 確認する(主体={name}, 対象={doc}) = 偽\n"
                    f"質問 Q1: 確認する(主体={name}, 対象={doc}) = ?"
                ),
                "metadata": {"capability": "L0", "operator": "FACT/QUERY",
                             "register": "formal", "hardness": "easy",
                             "residual_type": "none", "source": "dev_pool"},
            })

    # Modality (should / can)
    for name in _NAMES[:4]:
        for doc in _DOCUMENTS[:2]:
            tid += 1
            examples.append({
                "id": f"dev-l0-e-{tid:03d}",
                "input": f"{name}は{doc}を提出すべきだ。{name}は{doc}を提出すべきか？",
                "target_jir": (
                    f"事実 F1: 提出する(主体={name}, 対象={doc}, 義務) = 真\n"
                    f"質問 Q1: 提出する(主体={name}, 対象={doc}, 義務) = ?"
                ),
                "metadata": {"capability": "L0", "operator": "FACT/QUERY",
                             "register": "formal", "hardness": "easy",
                             "residual_type": "none", "source": "dev_pool"},
            })

    return examples


def _l0_register_variants():
    """L0 residual: register variation (casual, honorific, etc.)."""
    examples = []
    tid = 100

    # Casual / abbreviated
    examples.append({
        "id": f"dev-l0-r-{tid:03d}",
        "input": "大田、品質記録確認済。大田は品質記録を確認したか？",
        "target_jir": (
            "事実 F1: 確認する(主体=大田, 対象=品質記録) = 真\n"
            "質問 Q1: 確認する(主体=大田, 対象=品質記録) = ?"
        ),
        "metadata": {"capability": "L0", "operator": "FACT/QUERY",
                     "register": "colloquial", "hardness": "residual",
                     "residual_type": "register", "source": "dev_pool"},
    })
    tid += 1

    # Politeness / keigo
    examples.append({
        "id": f"dev-l0-r-{tid:03d}",
        "input": "石川様が稟議書をご確認なさいました。石川様は稟議書をご確認なさいましたか？",
        "target_jir": (
            "事実 F1: 確認する(主体=石川, 対象=稟議書) = 真\n"
            "質問 Q1: 確認する(主体=石川, 対象=稟議書) = ?"
        ),
        "metadata": {"capability": "L0", "operator": "FACT/QUERY",
                     "register": "honorific", "hardness": "residual",
                     "residual_type": "register", "source": "dev_pool"},
    })
    tid += 1

    # Uncertainty (とは限らない)
    for name in ["藤田", "岡本"]:
        examples.append({
            "id": f"dev-l0-r-{tid:03d}",
            "input": f"{name}が稟議書を承認するとは限らない。",
            "target_jir": f"事実 F1: 承認する(主体={name}, 対象=稟議書) = 不明",
            "metadata": {"capability": "L0", "operator": "FACT",
                         "register": "formal", "hardness": "residual",
                         "residual_type": "none", "source": "dev_pool"},
        })
        tid += 1

    # Presumed (に違いない / だろう)
    for name in ["長谷川", "山崎"]:
        examples.append({
            "id": f"dev-l0-r-{tid:03d}",
            "input": f"{name}は既に検収書を作成したに違いない。",
            "target_jir": f"事実 F1: 作成する(主体={name}, 対象=検収書) = 推定真",
            "metadata": {"capability": "L0", "operator": "FACT",
                         "register": "formal", "hardness": "residual",
                         "residual_type": "none", "source": "dev_pool"},
        })
        tid += 1

    return examples


def _l0_paraphrase():
    """L0 residual: paraphrase — same logical content, different wording.

    THIS IS THE WEAKEST AREA (LLM 5.7%).  We need many variants.
    """
    examples = []
    tid = 200

    templates = [
        # (input, target_jir)
        ("{name}は{obj}の確認を終えた。{name}は{obj}を確認したか？",
         "事実 F1: 確認する(主体={name}, 対象={obj}) = 真\n質問 Q1: 確認する(主体={name}, 対象={obj}) = ?"),
        ("{name}による{obj}の確認が完了した。{name}は{obj}を確認したか？",
         "事実 F1: 確認する(主体={name}, 対象={obj}) = 真\n質問 Q1: 確認する(主体={name}, 対象={obj}) = ?"),
        ("{obj}は{name}が確認済みだ。{name}は{obj}を確認したか？",
         "事実 F1: 確認する(主体={name}, 対象={obj}) = 真\n質問 Q1: 確認する(主体={name}, 対象={obj}) = ?"),
        ("{name}は{obj}に目を通した。{name}は{obj}を確認したか？",
         "事実 F1: 確認する(主体={name}, 対象={obj}) = 真\n質問 Q1: 確認する(主体={name}, 対象={obj}) = ?"),
        ("{name}が{obj}をチェックした。{name}は{obj}を確認したか？",
         "事実 F1: 確認する(主体={name}, 対象={obj}) = 真\n質問 Q1: 確認する(主体={name}, 対象={obj}) = ?"),
        ("{obj}について{name}の確認が取れた。{name}は{obj}を確認したか？",
         "事実 F1: 確認する(主体={name}, 対象={obj}) = 真\n質問 Q1: 確認する(主体={name}, 対象={obj}) = ?"),
        # Predicate variants
        ("{name}が{obj}を作成済みである。{name}は{obj}を作成したか？",
         "事実 F1: 作成する(主体={name}, 対象={obj}) = 真\n質問 Q1: 作成する(主体={name}, 対象={obj}) = ?"),
        ("{name}は{obj}の作成を完了した。{name}は{obj}を作成したか？",
         "事実 F1: 作成する(主体={name}, 対象={obj}) = 真\n質問 Q1: 作成する(主体={name}, 対象={obj}) = ?"),
        ("{name}により{obj}が作成された。{name}は{obj}を作成したか？",
         "事実 F1: 作成する(主体={name}, 対象={obj}) = 真\n質問 Q1: 作成する(主体={name}, 対象={obj}) = ?"),
    ]

    names = ["横山", "杉本", "前田", "原田", "宮本"]
    objects = ["稟議書", "品質記録", "安全管理表"]

    for i, (tmpl, jir_tmpl) in enumerate(templates):
        for name in names:
            for obj in objects:
                tid += 1
                examples.append({
                    "id": f"dev-l0-p-{tid:03d}",
                    "input": tmpl.format(name=name, obj=obj),
                    "target_jir": jir_tmpl.format(name=name, obj=obj),
                    "metadata": {"capability": "L0", "operator": "FACT/QUERY",
                                 "register": "formal", "hardness": "residual",
                                 "residual_type": "paraphrase", "source": "dev_pool"},
                })

    return examples


def _l1_conditionals():
    """L1: conditional rules with facts and questions."""
    examples = []
    tid = 0

    patterns = [
        ("{cond}であれば{prod}の製造を開始できる。{cond}である。{prod}の製造は開始できるか？",
         "規則 R1: もし {cond}() = 真 ならば 製造開始(対象={prod}) = 真",
         "{cond}() = 真", "製造開始(対象={prod}) = ?"),
        ("{cond}がなければ{prod}を出荷できる。今回は{cond}がない。{prod}を出荷できるか？",
         "規則 R1: もし {cond}() = 偽 ならば 出荷(対象={prod}, 可能) = 真",
         "{cond}() = 偽", "出荷(対象={prod}, 可能) = ?"),
        ("{cond}の場合は{service}を利用可能。今は{cond}だ。{service}を利用できるか？",
         "規則 R1: もし {cond}() = 真 ならば 利用可能(対象={service}) = 真",
         "{cond}() = 真", "利用可能(対象={service}) = ?"),
        ("{cond}が確認できれば{service}を提供する。{cond}が確認できた。{service}は提供されるか？",
         "規則 R1: もし {cond}() = 真 ならば 提供(対象={service}) = 真",
         "{cond}() = 真", "提供(対象={service}) = ?"),
    ]

    for i, (inp_tmpl, rule_jir, fact_jir, query_jir) in enumerate(patterns):
        for j, cond in enumerate(_CONDITIONS[:4]):
            prod = _PRODUCTS[j % len(_PRODUCTS)]
            svc = _SERVICES[j % len(_SERVICES)]
            tid += 1
            inp = inp_tmpl.format(cond=cond, prod=prod, service=svc)
            jir = (
                f"{rule_jir.format(cond=cond, prod=prod, service=svc)}\n"
                f"事実 F1: {fact_jir.format(cond=cond, prod=prod, service=svc)}\n"
                f"質問 Q1: {query_jir.format(cond=cond, prod=prod, service=svc)}"
            )
            examples.append({
                "id": f"dev-l1-e-{tid:03d}",
                "input": inp,
                "target_jir": jir,
                "metadata": {"capability": "L1", "operator": "RULE/FACT/QUERY",
                             "register": "formal", "hardness": "easy",
                             "residual_type": "none", "source": "dev_pool"},
            })

    # L1 with missing premise (insufficient premise)
    for j, cond in enumerate(_CONDITIONS[4:6]):
        prod = _PRODUCTS[j]
        tid += 1
        examples.append({
            "id": f"dev-l1-e-{tid:03d}",
            "input": f"{cond}であれば{prod}の製造を開始できる。{prod}の製造は開始できるか？",
            "target_jir": (
                f"規則 R1: もし {cond}() = 真 ならば 製造開始(対象={prod}) = 真\n"
                f"質問 Q1: 製造開始(対象={prod}) = ?"
            ),
            "metadata": {"capability": "L1", "operator": "RULE/QUERY",
                         "register": "formal", "hardness": "easy",
                         "residual_type": "none", "source": "dev_pool"},
        })

    return examples


def _l2_exceptions():
    """L2: exception rules + priority — THICK ALLOCATION (weak area).

    These use predicates deliberately different from the frozen test set.
    """
    examples = []
    tid = 0

    # Basic exception pattern
    scenarios = [
        {
            "input": (
                "セキュリティ審査済であればクラウドストレージを利用できる。"
                "ただし海外拠点からのアクセスは利用不可。"
                "セキュリティ審査済であり、海外拠点からアクセスする。"
                "クラウドストレージを利用できるか？"
            ),
            "jir": (
                "規則 R1: もし セキュリティ審査済() = 真 ならば 利用(対象=クラウドストレージ, 可能) = 真\n"
                "例外 R2: もし 海外アクセス() = 真 ならば 利用(対象=クラウドストレージ, 可能) = 偽\n"
                "事実 F1: セキュリティ審査済() = 真\n"
                "事実 F2: 海外アクセス() = 真\n"
                "質問 Q1: 利用(対象=クラウドストレージ, 可能) = ?"
            ),
            "meta": {"capability": "L2", "operator": "RULE/EXCEPTION/FACT/QUERY",
                     "register": "formal", "hardness": "easy",
                     "residual_type": "none", "source": "dev_pool"},
        },
        {
            "input": (
                "予算確保済ならVPNサービスを契約可能。"
                "ただし緊急時は例外としてセキュリティ審査済のみで契約可能。"
                "予算確保済であり、緊急時である。セキュリティ審査済だ。"
                "VPNサービスを契約可能か？"
            ),
            "jir": (
                "規則 R1: もし 予算確保済() = 真 ならば 契約(対象=VPNサービス, 可能) = 真\n"
                "例外 R2: もし 緊急時() = 真 かつ セキュリティ審査済() = 真 ならば 契約(対象=VPNサービス, 可能) = 真\n"
                "事実 F1: 予算確保済() = 真\n"
                "事実 F2: 緊急時() = 真\n"
                "事実 F3: セキュリティ審査済() = 真\n"
                "質問 Q1: 契約(対象=VPNサービス, 可能) = ?"
            ),
            "meta": {"capability": "L2", "operator": "RULE/EXCEPTION/FACT/QUERY",
                     "register": "formal", "hardness": "residual",
                     "residual_type": "multiclause", "source": "dev_pool"},
        },
        {
            "input": (
                "動作確認済であればシステムWを本番適用できる。"
                "ただしバックアップ未取得の場合は本番適用不可。"
                "動作確認済であり、バックアップは取得済だ。"
                "システムWを本番適用できるか？"
            ),
            "jir": (
                "規則 R1: もし 動作確認済() = 真 ならば 本番適用(対象=システムW, 可能) = 真\n"
                "例外 R2: もし バックアップ取得済() = 偽 ならば 本番適用(対象=システムW, 可能) = 偽\n"
                "事実 F1: 動作確認済() = 真\n"
                "事実 F2: バックアップ取得済() = 真\n"
                "質問 Q1: 本番適用(対象=システムW, 可能) = ?"
            ),
            "meta": {"capability": "L2", "operator": "RULE/EXCEPTION/FACT/QUERY",
                     "register": "formal", "hardness": "easy",
                     "residual_type": "none", "source": "dev_pool"},
        },
        {
            "input": (
                "人員配置済ならプロジェクトを開始する。"
                "ただし法務確認が未了の場合は不可。優先: R2 > R1。"
                "人員配置済であり、法務確認は未了。"
                "プロジェクトを開始するか？"
            ),
            "jir": (
                "規則 R1: もし 人員配置済() = 真 ならば 開始(対象=プロジェクト) = 真\n"
                "例外 R2: もし 法務確認済() = 偽 ならば 開始(対象=プロジェクト) = 偽\n"
                "優先: R2 > R1\n"
                "事実 F1: 人員配置済() = 真\n"
                "事実 F2: 法務確認済() = 偽\n"
                "質問 Q1: 開始(対象=プロジェクト) = ?"
            ),
            "meta": {"capability": "L2", "operator": "RULE/EXCEPTION/PRIORITY/FACT/QUERY",
                     "register": "formal", "hardness": "residual",
                     "residual_type": "none", "source": "dev_pool"},
        },
    ]

    for i, s in enumerate(scenarios):
        tid += 1
        examples.append({
            "id": f"dev-l2-e-{tid:03d}",
            "input": s["input"],
            "target_jir": s["jir"],
            "metadata": s["meta"],
        })

    # More L2 variants — exception paraphrases
    l2_extra = [
        {
            "input": (
                "リスク評価済であれば認証基盤を導入する。"
                "ただ、予算不足の場合は導入を見送る。"
                "リスク評価済であり、予算は確保されている。"
                "認証基盤を導入するか？"
            ),
            "jir": (
                "規則 R1: もし リスク評価済() = 真 ならば 導入(対象=認証基盤) = 真\n"
                "例外 R2: もし 予算確保済() = 偽 ならば 導入(対象=認証基盤) = 偽\n"
                "事実 F1: リスク評価済() = 真\n"
                "事実 F2: 予算確保済() = 真\n"
                "質問 Q1: 導入(対象=認証基盤) = ?"
            ),
            "meta": {"capability": "L2", "operator": "RULE/EXCEPTION/FACT/QUERY",
                     "register": "formal", "hardness": "residual",
                     "residual_type": "paraphrase", "source": "dev_pool"},
        },
        {
            "input": (
                "検証完了ならモジュールQをデプロイ可。"
                "一方で、依存モジュールが未更新ならデプロイ不可。"
                "検証完了。依存モジュールも更新済。"
                "モジュールQをデプロイできるか？"
            ),
            "jir": (
                "規則 R1: もし 検証完了() = 真 ならば デプロイ(対象=モジュールQ, 可能) = 真\n"
                "例外 R2: もし 依存更新済() = 偽 ならば デプロイ(対象=モジュールQ, 可能) = 偽\n"
                "事実 F1: 検証完了() = 真\n"
                "事実 F2: 依存更新済() = 真\n"
                "質問 Q1: デプロイ(対象=モジュールQ, 可能) = ?"
            ),
            "meta": {"capability": "L2", "operator": "RULE/EXCEPTION/FACT/QUERY",
                     "register": "plain", "hardness": "residual",
                     "residual_type": "paraphrase", "source": "dev_pool"},
        },
    ]
    for i, s in enumerate(l2_extra):
        tid += 1
        examples.append({
            "id": f"dev-l2-e-{tid:03d}",
            "input": s["input"],
            "target_jir": s["jir"],
            "metadata": s["meta"],
        })

    return examples


def _l5_closed_world():
    """L5: closed world / only / domain closure — THICK ALLOCATION (weak area)."""
    examples = []
    tid = 0

    scenarios = [
        {
            "input": "利用可能な部屋は会議室Bと研修室のみ。相談室は利用可能か？",
            "jir": (
                "事実 D1: 利用可能部屋(主体=会議室B) = 真\n"
                "事実 D2: 利用可能部屋(主体=研修室) = 真\n"
                "閉世界 C1: 利用可能(主体=?X) in 利用可能部屋\n"
                "質問 Q1: 利用可能(主体=相談室) = ?"
            ),
            "meta": {"capability": "L5", "operator": "FACT/CLOSED_WORLD/QUERY",
                     "register": "formal", "hardness": "easy",
                     "residual_type": "none", "source": "dev_pool"},
        },
        {
            "input": "有効なトークンはTK01とTK02だけだ。TK03は有効か？",
            "jir": (
                "事実 D1: 有効トークン(主体=TK01) = 真\n"
                "事実 D2: 有効トークン(主体=TK02) = 真\n"
                "閉世界 C1: 有効(主体=?X) in 有効トークン\n"
                "質問 Q1: 有効(主体=TK03) = ?"
            ),
            "meta": {"capability": "L5", "operator": "FACT/CLOSED_WORLD/QUERY",
                     "register": "plain", "hardness": "easy",
                     "residual_type": "none", "source": "dev_pool"},
        },
        {
            "input": "営業部に所属するのは大田と石川に限る。小野は営業部所属か？",
            "jir": (
                "事実 D1: 営業部所属(主体=大田) = 真\n"
                "事実 D2: 営業部所属(主体=石川) = 真\n"
                "閉世界 C1: 所属(主体=?X, 対象=営業部) in 営業部所属\n"
                "質問 Q1: 所属(主体=小野, 対象=営業部) = ?"
            ),
            "meta": {"capability": "L5", "operator": "FACT/CLOSED_WORLD/QUERY",
                     "register": "formal", "hardness": "residual",
                     "residual_type": "paraphrase", "source": "dev_pool"},
        },
        {
            "input": "登録済サービスはクラウドストレージと監視ツールのみ。バックアップは登録済か？",
            "jir": (
                "事実 D1: 登録済(主体=クラウドストレージ) = 真\n"
                "事実 D2: 登録済(主体=監視ツール) = 真\n"
                "閉世界 C1: 登録済(主体=?X) in 登録済\n"
                "質問 Q1: 登録済(主体=バックアップ) = ?"
            ),
            "meta": {"capability": "L5", "operator": "FACT/CLOSED_WORLD/QUERY",
                     "register": "formal", "hardness": "residual",
                     "residual_type": "none", "source": "dev_pool"},
        },
        {
            "input": "このプロジェクトの担当は藤田、岡本、長谷川の3名だけ。山崎は担当か？",
            "jir": (
                "事実 D1: 担当者(主体=藤田) = 真\n"
                "事実 D2: 担当者(主体=岡本) = 真\n"
                "事実 D3: 担当者(主体=長谷川) = 真\n"
                "閉世界 C1: 担当(主体=?X, 対象=プロジェクト) in 担当者\n"
                "質問 Q1: 担当(主体=山崎, 対象=プロジェクト) = ?"
            ),
            "meta": {"capability": "L5", "operator": "FACT/CLOSED_WORLD/QUERY",
                     "register": "plain", "hardness": "residual",
                     "residual_type": "paraphrase", "source": "dev_pool"},
        },
        {
            "input": "システムWのアクセス権があるのは開発部と法務部の2部署。広報部はアクセス権があるか？",
            "jir": (
                "事実 D1: アクセス権(主体=開発部) = 真\n"
                "事実 D2: アクセス権(主体=法務部) = 真\n"
                "閉世界 C1: アクセス権(主体=?X) in アクセス権\n"
                "質問 Q1: アクセス権(主体=広報部) = ?"
            ),
            "meta": {"capability": "L5", "operator": "FACT/CLOSED_WORLD/QUERY",
                     "register": "formal", "hardness": "residual",
                     "residual_type": "none", "source": "dev_pool"},
        },
    ]

    for i, s in enumerate(scenarios):
        tid += 1
        examples.append({
            "id": f"dev-l5-e-{tid:03d}",
            "input": s["input"],
            "target_jir": s["jir"],
            "metadata": s["meta"],
        })

    return examples


def _l3_l4_l6():
    """L3 (variable rules), L4 (quantifiers), L6 (constraints)."""
    examples = []
    tid = 0

    # L3: Variable rules
    l3 = [
        {
            "input": "総務部員は全員、勤怠報告を提出する義務がある。大田は総務部員である。大田は勤怠報告を提出する義務があるか？",
            "jir": (
                "規則 R1: もし 総務部員(主体=?X) = 真 ならば 提出(主体=?X, 対象=勤怠報告, 義務) = 真\n"
                "事実 F1: 総務部員(主体=大田) = 真\n"
                "質問 Q1: 提出(主体=大田, 対象=勤怠報告, 義務) = ?"
            ),
        },
        {
            "input": "開発部所属の社員は全員VPNサービスを利用できる。石川は開発部所属だ。石川はVPNサービスを利用できるか？",
            "jir": (
                "規則 R1: もし 開発部所属(主体=?X) = 真 ならば 利用(主体=?X, 対象=VPNサービス, 可能) = 真\n"
                "事実 F1: 開発部所属(主体=石川) = 真\n"
                "質問 Q1: 利用(主体=石川, 対象=VPNサービス, 可能) = ?"
            ),
        },
    ]
    for i, s in enumerate(l3):
        tid += 1
        examples.append({
            "id": f"dev-l3-e-{tid:03d}",
            "input": s["input"], "target_jir": s["jir"],
            "metadata": {"capability": "L3", "operator": "RULE/FACT/QUERY",
                         "register": "formal", "hardness": "easy",
                         "residual_type": "none", "source": "dev_pool"},
        })

    # L4: Quantifiers
    l4 = [
        {
            "input": "営業部員は小野、藤田、岡本の3名。小野は営業目標を達成した。藤田も達成、岡本も達成した。営業部員全員が営業目標を達成したか？",
            "jir": (
                "事実 D1: 営業部員(主体=小野) = 真\n"
                "事実 D2: 営業部員(主体=藤田) = 真\n"
                "事実 D3: 営業部員(主体=岡本) = 真\n"
                "事実 F1: 達成(主体=小野, 対象=営業目標) = 真\n"
                "事実 F2: 達成(主体=藤田, 対象=営業目標) = 真\n"
                "事実 F3: 達成(主体=岡本, 対象=営業目標) = 真\n"
                "量化 Q1: 全称 ?X in 営業部員: 達成(主体=?X, 対象=営業目標) = 真"
            ),
        },
        {
            "input": "管理職は長谷川と山崎の2名。長谷川は安全講習を修了した。山崎は未修了。管理職のうち誰か安全講習を修了したか？",
            "jir": (
                "事実 D1: 管理職(主体=長谷川) = 真\n"
                "事実 D2: 管理職(主体=山崎) = 真\n"
                "事実 F1: 修了(主体=長谷川, 対象=安全講習) = 真\n"
                "事実 F2: 修了(主体=山崎, 対象=安全講習) = 偽\n"
                "量化 Q1: 存在 ?X in 管理職: 修了(主体=?X, 対象=安全講習) = 真"
            ),
        },
    ]
    for i, s in enumerate(l4):
        tid += 1
        examples.append({
            "id": f"dev-l4-e-{tid:03d}",
            "input": s["input"], "target_jir": s["jir"],
            "metadata": {"capability": "L4", "operator": "FACT/QUANTIFIER",
                         "register": "formal", "hardness": "easy",
                         "residual_type": "none", "source": "dev_pool"},
        })

    # L6: Constraints
    l6 = [
        {
            "input": "見積額は120、予算額は200である。見積額は予算額以下か？",
            "jir": (
                "事実 F1: 見積額(値=120) = 真\n"
                "事実 F2: 予算額(値=200) = 真\n"
                "質問 Q1: 以下(左=120, 右=200) = ?"
            ),
        },
        {
            "input": "申請日は2026年4月15日、受理日は2026年4月30日である。受理日は申請日以後か？",
            "jir": (
                "事実 F1: 申請日(値=2026-04-15) = 真\n"
                "事実 F2: 受理日(値=2026-04-30) = 真\n"
                "質問 Q1: 以後(左=2026-04-30, 右=2026-04-15) = ?"
            ),
        },
        {
            "input": "最低必要人数は5人だ。申込者は大田、石川、小野、藤田、岡本、長谷川の6名。申込者数は最低必要人数以上か？",
            "jir": (
                "事実 F1: 最低数(値=5) = 真\n"
                "事実 F2: 申込数(値=6) = 真\n"
                "質問 Q1: 以上(左=6, 右=5) = ?"
            ),
        },
    ]
    for i, s in enumerate(l6):
        tid += 1
        examples.append({
            "id": f"dev-l6-e-{tid:03d}",
            "input": s["input"], "target_jir": s["jir"],
            "metadata": {"capability": "L6", "operator": "FACT/CONSTRAINT/QUERY",
                         "register": "formal", "hardness": "easy",
                         "residual_type": "none", "source": "dev_pool"},
        })

    return examples


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> int:
    all_examples = (
        _l0_simple_facts()
        + _l0_register_variants()
        + _l0_paraphrase()
        + _l1_conditionals()
        + _l2_exceptions()
        + _l5_closed_world()
        + _l3_l4_l6()
    )

    print(f"Generated {len(all_examples)} dev pool candidates")

    # Validate no overlap with frozen test inputs
    from kotowake.v2.dataset import load_jsonl
    test_examples = load_jsonl("examples/v2_eval_phaseA.jsonl")
    test_inputs = {e.input for e in test_examples}
    test_ids = {e.example_id for e in test_examples}

    overlap_input = [e for e in all_examples if e["input"] in test_inputs]
    overlap_id = [e for e in all_examples if e["id"] in test_ids]

    if overlap_input:
        print(f"ERROR: {len(overlap_input)} inputs overlap with frozen test!")
        for e in overlap_input:
            print(f"  {e['id']}: {e['input'][:80]}")
        return 1
    if overlap_id:
        print(f"ERROR: {len(overlap_id)} IDs overlap with frozen test!")
        return 1

    print("Overlap check: PASS (no input or ID overlap with frozen test)")

    written, failed = _write(all_examples, OUTPUT)
    print(f"Written: {written}, Failed validation: {failed}")
    print(f"→ {OUTPUT}")

    # Stats
    by_cap = {}
    for e in all_examples:
        cap = e["metadata"]["capability"]
        by_cap[cap] = by_cap.get(cap, 0) + 1
    print("\nBy capability:")
    for cap in sorted(by_cap):
        print(f"  {cap}: {by_cap[cap]}")

    by_res = {}
    for e in all_examples:
        rt = e["metadata"]["residual_type"]
        by_res[rt] = by_res.get(rt, 0) + 1
    print("\nBy residual type:")
    for rt in sorted(by_res):
        print(f"  {rt}: {by_res[rt]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
