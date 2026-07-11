"""Build a difficulty-balanced dev pool (v2).

Key requirements:
  - L0 ≤ 40%, L2/L5 ≥ 15% each
  - Natural, non-template language
  - Paraphrase, zero-pronoun, register variation
  - All examples validated through V2Example.from_jir

Usage:
  python3 scripts/build_dev_pool_v2.py
  # → examples/v2_dev_pool_v2.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kotowake.v2.dataset import V2Example, load_jsonl

OUTPUT = Path("examples/v2_dev_pool_v2.jsonl")

# Entity pools — deliberately different from frozen test
NAMES = [
    "大田", "石川", "小野", "藤田", "岡本", "長谷川", "山崎", "横山", "杉本",
    "前田", "原田", "宮本", "内田", "藤原", "村上", "中島",
]
PRODUCTS = ["製品X", "部品Z", "システムW", "モジュールQ", "ユニットP", "基盤Y"]
DOCUMENTS = ["稟議書", "見積仕様書", "検収書", "作業日報", "品質記録", "安全管理表"]
SERVICES = ["クラウドストレージ", "VPNサービス", "認証基盤", "監視ツール", "バックアップ"]
ROOMS = ["会議室B", "研修室", "応接室C", "大会議室", "相談室"]
DEPT = ["総務部", "経理部", "営業部", "開発部", "法務部", "広報部"]
CONDITIONS = [
    "承認済", "検証完了", "予算確保", "人員配置済", "リスク評価済",
    "セキュリティ審査済", "動作確認済", "法務確認済",
]


def _make_example(eid, input_text, target_jir, capability, operator, hardness, residual_type, register="formal"):
    """Create a validated example dict, or return None if JIR validation fails."""
    try:
        V2Example.from_jir(example_id=eid, input=input_text, target_jir=target_jir)
    except Exception as e:
        print(f"  SKIP {eid}: {e}")
        return None
    return {
        "id": eid,
        "input": input_text,
        "target_jir": target_jir,
        "metadata": {
            "capability": capability, "operator": operator,
            "register": register, "hardness": hardness,
            "residual_type": residual_type, "source": "dev_pool_v2",
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# L0 — 35% of pool. Mix of easy facts and residual (register, ni_ambiguity, etc.)
# ══════════════════════════════════════════════════════════════════════════════

def _l0():
    ex = []
    tid = 0

    # Easy facts with various particles
    patterns = [
        ("{name}が{doc}を作成した。{name}は{doc}を作成したか？",
         "事実 F1: 作成する(主体={name}, 対象={doc}) = 真\n質問 Q1: 作成する(主体={name}, 対象={doc}) = ?",
         "none", "formal"),
        ("{name}が{name2}に{doc}を送付した。{name}は{name2}に{doc}を送付したか？",
         "事実 F1: 送付する(主体={name}, 相手={name2}, 対象={doc}) = 真\n質問 Q1: 送付する(主体={name}, 相手={name2}, 対象={doc}) = ?",
         "none", "formal"),
        ("{name}は{room}で{doc}を確認した。{name}は{doc}を確認したか？",
         "事実 F1: 確認する(主体={name}, 対象={doc}, 場所={room}) = 真\n質問 Q1: 確認する(主体={name}, 対象={doc}) = ?",
         "none", "formal"),
    ]

    # Reduced to 2 iterations to lower L0 share
    for i, (tmpl, jir_tmpl, rtype, reg) in enumerate(patterns):
        for j in range(2):
            name = NAMES[j % len(NAMES)]
            name2 = NAMES[(j + 3) % len(NAMES)]
            doc = DOCUMENTS[j % len(DOCUMENTS)]
            room = ROOMS[j % len(ROOMS)]
            tid += 1
            inp = tmpl.format(name=name, name2=name2, doc=doc, room=room)
            jir = jir_tmpl.format(name=name, name2=name2, doc=doc, room=room)
            e = _make_example(f"dv2-l0-e-{tid:03d}", inp, jir, "L0", "FACT/QUERY", "easy", rtype, reg)
            if e:
                ex.append(e)

    # Negation variants
    neg_patterns = [
        ("{name}は{doc}を確認していない。{name}は{doc}を確認したか？",
         "事実 F1: 確認する(主体={name}, 対象={doc}) = 偽\n質問 Q1: 確認する(主体={name}, 対象={doc}) = ?",
         "none"),
        ("{name}はまだ{doc}を提出していない。{name}は{doc}を提出したか？",
         "事実 F1: 提出する(主体={name}, 対象={doc}) = 偽\n質問 Q1: 提出する(主体={name}, 対象={doc}) = ?",
         "paraphrase"),
    ]
    for i, (tmpl, jir_tmpl, rtype) in enumerate(neg_patterns):
        for j in range(5):
            name = NAMES[(j + 6) % len(NAMES)]
            doc = DOCUMENTS[(j + 1) % len(DOCUMENTS)]
            tid += 1
            e = _make_example(f"dv2-l0-e-{tid:03d}", tmpl.format(name=name, doc=doc),
                              jir_tmpl.format(name=name, doc=doc),
                              "L0", "FACT/QUERY", "easy", rtype, "formal")
            if e:
                ex.append(e)

    # Register: casual/abbreviated
    for j in range(4):
        name = NAMES[j]
        doc = DOCUMENTS[j]
        tid += 1
        e = _make_example(f"dv2-l0-r-{tid:03d}",
                          f"{name}、{doc}確認済。{name}は{doc}を確認したか？",
                          f"事実 F1: 確認する(主体={name}, 対象={doc}) = 真\n質問 Q1: 確認する(主体={name}, 対象={doc}) = ?",
                          "L0", "FACT/QUERY", "residual", "register", "colloquial")
        if e:
            ex.append(e)

    # Register: keigo
    for j in range(3):
        name = NAMES[j + 4]
        doc = DOCUMENTS[j + 2]
        tid += 1
        e = _make_example(f"dv2-l0-r-{tid:03d}",
                          f"{name}様が{doc}をご確認なさいました。{name}様は{doc}をご確認なさいましたか？",
                          f"事実 F1: 確認する(主体={name}, 対象={doc}) = 真\n質問 Q1: 確認する(主体={name}, 対象={doc}) = ?",
                          "L0", "FACT/QUERY", "residual", "register", "honorific")
        if e:
            ex.append(e)

    # Uncertainty / presumption
    for j in range(4):
        name = NAMES[j + 8]
        doc = DOCUMENTS[j % len(DOCUMENTS)]
        tid += 1
        e = _make_example(f"dv2-l0-r-{tid:03d}",
                          f"{name}が{doc}を承認するとは限らない。",
                          f"事実 F1: 承認する(主体={name}, 対象={doc}) = 不明",
                          "L0", "FACT", "residual", "none", "formal")
        if e:
            ex.append(e)

    for j in range(3):
        name = NAMES[j]
        doc = DOCUMENTS[(j + 3) % len(DOCUMENTS)]
        tid += 1
        e = _make_example(f"dv2-l0-r-{tid:03d}",
                          f"{name}はおそらく{doc}を作成しただろう。{name}は{doc}を作成したか？",
                          f"事実 F1: 作成する(主体={name}, 対象={doc}) = 推定真\n質問 Q1: 作成する(主体={name}, 対象={doc}) = ?",
                          "L0", "FACT/QUERY", "residual", "none", "formal")
        if e:
            ex.append(e)

    # Modality: should/can/must
    for j in range(4):
        name = NAMES[j + 2]
        doc = DOCUMENTS[j]
        tid += 1
        e = _make_example(f"dv2-l0-r-{tid:03d}",
                          f"{name}は{doc}を提出すべきだ。{name}は{doc}を提出すべきか？",
                          f"事実 F1: 提出する(主体={name}, 対象={doc}, 義務) = 真\n質問 Q1: 提出する(主体={name}, 対象={doc}, 義務) = ?",
                          "L0", "FACT/QUERY", "residual", "none", "formal")
        if e:
            ex.append(e)

    return ex


# ══════════════════════════════════════════════════════════════════════════════
# L1 — Conditional rules (~10%)
# ══════════════════════════════════════════════════════════════════════════════

def _l1():
    ex = []
    tid = 0

    # Various conditional forms (modality IS INSIDE the atom parens, not comma-separated)
    cond_forms = [
        ("{cond}であれば{act}できる。", "真", "可能"),
        ("{cond}の場合は{act}すること。", "真", None),
        ("{cond}がなければ{act}不可。", "偽", None),
        ("{cond}が確認でき次第{act}する。", "真", None),
    ]

    actions = [
        ("{prod}の製造を開始", "製造開始(対象={prod}{mod})", "製造開始(対象={prod})"),
        ("{svc}の提供を開始", "提供開始(対象={svc}{mod})", "提供開始(対象={svc})"),
        ("{prod}を出荷", "出荷(対象={prod}{mod})", "出荷(対象={prod})"),
    ]

    for i, (ctmpl, cval, cmod) in enumerate(cond_forms):
        for j, (act_tmpl, act_jir_mod, act_jir_plain) in enumerate(actions):
            cond = CONDITIONS[(i + j) % len(CONDITIONS)]
            prod = PRODUCTS[j % len(PRODUCTS)]
            svc = SERVICES[j % len(SERVICES)]
            tid += 1
            name = NAMES[(i * 3 + j) % len(NAMES)]
            act_text = act_tmpl.format(prod=prod, svc=svc)
            inp = f"{ctmpl.format(cond=cond, act=act_text)}今回は{cond}である。{act_text}か？"
            mod_inner = f", {cmod}" if cmod else ""
            act_jir = act_jir_mod.format(prod=prod, svc=svc, mod=mod_inner) if cmod else act_jir_plain.format(prod=prod, svc=svc)
            jir = (
                f"規則 R1: もし {cond}() = {cval} ならば {act_jir} = 真\n"
                f"事実 F1: {cond}() = {cval}\n"
                f"質問 Q1: {act_jir} = ?"
            )
            e = _make_example(f"dv2-l1-e-{tid:03d}", inp, jir, "L1", "RULE/FACT/QUERY", "easy", "none", "formal")
            if e:
                ex.append(e)

    # L1 with missing premise
    for j in range(4):
        cond = CONDITIONS[j + 4]
        prod = PRODUCTS[j]
        tid += 1
        inp = f"{cond}であれば{prod}の製造を開始できる。{prod}の製造を開始できるか？"
        jir = f"規則 R1: もし {cond}() = 真 ならば 製造開始(対象={prod}, 可能) = 真\n質問 Q1: 製造開始(対象={prod}, 可能) = ?"
        e = _make_example(f"dv2-l1-e-{tid:03d}", inp, jir, "L1", "RULE/QUERY", "easy", "none", "formal")
        if e:
            ex.append(e)

    return ex


# ══════════════════════════════════════════════════════════════════════════════
# L2 — Exception/priority rules (~20% — THICK ALLOCATION)
# ══════════════════════════════════════════════════════════════════════════════

def _l2():
    ex = []
    tid = 0

    scenarios = [
        # Basic: rule + exception, both conditions satisfied → exception wins
        {
            "input": "セキュリティ審査済であればクラウドストレージを利用可能。ただし海外拠点からのアクセスは不可。審査済かつ海外からアクセスする。利用可能か？",
            "jir": (
                "規則 R1: もし セキュリティ審査済() = 真 ならば 利用(対象=クラウドストレージ, 可能) = 真\n"
                "例外 R2: もし 海外アクセス() = 真 ならば 利用(対象=クラウドストレージ, 可能) = 偽\n"
                "事実 F1: セキュリティ審査済() = 真\n"
                "事実 F2: 海外アクセス() = 真\n"
                "質問 Q1: 利用(対象=クラウドストレージ, 可能) = ?"
            ),
            "rtype": "none",
        },
        # Exception NOT triggered → base rule applies
        {
            "input": "予算確保済ならVPNサービスを契約可能。ただし緊急時を除く。予算確保済、緊急時ではない。VPNサービスを契約可能か？",
            "jir": (
                "規則 R1: もし 予算確保済() = 真 ならば 契約(対象=VPNサービス, 可能) = 真\n"
                "例外 R2: もし 緊急時() = 真 ならば 契約(対象=VPNサービス, 可能) = 偽\n"
                "事実 F1: 予算確保済() = 真\n"
                "事実 F2: 緊急時() = 偽\n"
                "質問 Q1: 契約(対象=VPNサービス, 可能) = ?"
            ),
            "rtype": "none",
        },
        # Exception with explicit priority
        {
            "input": "人員配置済ならプロジェクト開始。ただし法務未了の場合は不可。優先: R2 > R1。人員配置済かつ法務は未了。プロジェクト開始か？",
            "jir": (
                "規則 R1: もし 人員配置済() = 真 ならば 開始(対象=プロジェクト) = 真\n"
                "例外 R2: もし 法務確認済() = 偽 ならば 開始(対象=プロジェクト) = 偽\n"
                "優先: R2 > R1\n"
                "事実 F1: 人員配置済() = 真\n"
                "事実 F2: 法務確認済() = 偽\n"
                "質問 Q1: 開始(対象=プロジェクト) = ?"
            ),
            "rtype": "none",
        },
        # Multiple exceptions
        {
            "input": "動作確認済ならデプロイ可。ただしバックアップ未取得の場合は不可。また依存モジュール未更新の場合も不可。動作確認済かつバックアップ取得済だが依存モジュールは未更新。デプロイ可か？",
            "jir": (
                "規則 R1: もし 動作確認済() = 真 ならば デプロイ(可能) = 真\n"
                "例外 R2: もし バックアップ取得済() = 偽 ならば デプロイ(可能) = 偽\n"
                "例外 R3: もし 依存更新済() = 偽 ならば デプロイ(可能) = 偽\n"
                "事実 F1: 動作確認済() = 真\n"
                "事実 F2: バックアップ取得済() = 真\n"
                "事実 F3: 依存更新済() = 偽\n"
                "質問 Q1: デプロイ(可能) = ?"
            ),
            "rtype": "multiclause",
        },
        # Paraphrase: ただ/一方で as exception markers
        {
            "input": "リスク評価済であれば認証基盤を導入する。ただ予算不足の場合は見送る。リスク評価済かつ予算も確保済。導入するか？",
            "jir": (
                "規則 R1: もし リスク評価済() = 真 ならば 導入(対象=認証基盤) = 真\n"
                "例外 R2: もし 予算確保済() = 偽 ならば 導入(対象=認証基盤) = 偽\n"
                "事実 F1: リスク評価済() = 真\n"
                "事実 F2: 予算確保済() = 真\n"
                "質問 Q1: 導入(対象=認証基盤) = ?"
            ),
            "rtype": "paraphrase",
        },
        {
            "input": "検証完了ならモジュールQをデプロイ可。一方で依存モジュール未更新なら不可。検証完了し依存も更新済。デプロイ可か？",
            "jir": (
                "規則 R1: もし 検証完了() = 真 ならば デプロイ(対象=モジュールQ, 可能) = 真\n"
                "例外 R2: もし 依存更新済() = 偽 ならば デプロイ(対象=モジュールQ, 可能) = 偽\n"
                "事実 F1: 検証完了() = 真\n"
                "事実 F2: 依存更新済() = 真\n"
                "質問 Q1: デプロイ(対象=モジュールQ, 可能) = ?"
            ),
            "rtype": "paraphrase",
        },
    ]

    for i, s in enumerate(scenarios):
        tid += 1
        e = _make_example(f"dv2-l2-e-{tid:03d}", s["input"], s["jir"],
                          "L2", "RULE/EXCEPTION/FACT/QUERY",
                          "residual" if s["rtype"] != "none" else "easy",
                          s["rtype"], "formal")
        if e:
            ex.append(e)

    # Additional L2 scenarios for volume
    extra = [
        {
            "input": "すべての社員はVPNサービスを使える。ただし契約社員は除く。大田は契約社員だ。大田はVPNサービスを使えるか？",
            "jir": (
                "規則 R1: もし 社員(主体=?X) = 真 ならば 利用(主体=?X, 対象=VPNサービス, 可能) = 真\n"
                "例外 R2: もし 契約社員(主体=?X) = 真 ならば 利用(主体=?X, 対象=VPNサービス, 可能) = 偽\n"
                "事実 F1: 契約社員(主体=大田) = 真\n"
                "質問 Q1: 利用(主体=大田, 対象=VPNサービス, 可能) = ?"
            ),
            "rtype": "none",
        },
        {
            "input": "緊急時であれば全員がシステムWにアクセスできる。ただし通常時は開発部員のみアクセス可。現在緊急時ではない。石川は総務部員だ。石川はシステムWにアクセスできるか？",
            "jir": (
                "規則 R1: もし 緊急時() = 真 ならば アクセス(主体=?X, 対象=システムW, 可能) = 真\n"
                "例外 R2: もし 緊急時() = 偽 かつ 開発部員(主体=?X) = 偽 ならば アクセス(主体=?X, 対象=システムW, 可能) = 偽\n"
                "事実 F1: 緊急時() = 偽\n"
                "事実 F2: 開発部員(主体=石川) = 偽\n"
                "質問 Q1: アクセス(主体=石川, 対象=システムW, 可能) = ?"
            ),
            "rtype": "multiclause",
        },
        {
            "input": "機密文書は管理職のみ閲覧できる。ただし監査人は例外として閲覧可。藤田は管理職ではなく監査人だ。藤田は機密文書を閲覧できるか？",
            "jir": (
                "規則 R1: もし 管理職(主体=?X) = 真 ならば 閲覧(主体=?X, 対象=機密文書, 可能) = 真\n"
                "例外 R2: もし 監査人(主体=?X) = 真 ならば 閲覧(主体=?X, 対象=機密文書, 可能) = 真\n"
                "事実 F1: 管理職(主体=藤田) = 偽\n"
                "事実 F2: 監査人(主体=藤田) = 真\n"
                "質問 Q1: 閲覧(主体=藤田, 対象=機密文書, 可能) = ?"
            ),
            "rtype": "none",
        },
        {
            "input": "残業は原則禁止。ただし上司の事前承認がある場合は認める。岡本は上司の事前承認を得ている。岡本の残業は認められるか？",
            "jir": (
                "規則 R1: もし 残業(主体=?X) = 真 ならば 認可(主体=?X) = 偽\n"
                "例外 R2: もし 事前承認あり(主体=?X) = 真 ならば 認可(主体=?X) = 真\n"
                "事実 F1: 事前承認あり(主体=岡本) = 真\n"
                "質問 Q1: 認可(主体=岡本) = ?"
            ),
            "rtype": "paraphrase",
        },
        {
            "input": "通常は有給休暇の取得は申請から3日前まで。ただし体調不良の場合は当日申請でも認める。山崎が体調不良で当日申請した。有給休暇は認められるか？",
            "jir": (
                "規則 R1: もし 前日まで申請(主体=?X) = 偽 ならば 有給休暇認可(主体=?X) = 偽\n"
                "例外 R2: もし 体調不良(主体=?X) = 真 ならば 有給休暇認可(主体=?X) = 真\n"
                "事実 F1: 体調不良(主体=山崎) = 真\n"
                "質問 Q1: 有給休暇認可(主体=山崎) = ?"
            ),
            "rtype": "paraphrase",
        },
        {
            "input": "社内システムには営業時間内のみ接続可。ただし当直者は時間外も接続できる。原田は当直者だ。原田は時間外に社内システムに接続できるか？",
            "jir": (
                "規則 R1: もし 営業時間内() = 偽 ならば 接続(主体=?X, 対象=社内システム, 可能) = 偽\n"
                "例外 R2: もし 当直者(主体=?X) = 真 ならば 接続(主体=?X, 対象=社内システム, 可能) = 真\n"
                "事実 F1: 当直者(主体=原田) = 真\n"
                "質問 Q1: 接続(主体=原田, 対象=社内システム, 可能) = ?"
            ),
            "rtype": "none",
        },
        {
            "input": "ファイルサーバへの書き込みは管理者のみ可。ただしバックアップ処理は例外として書き込み可。現在実行中なのはバックアップ処理だ。ファイルサーバへの書き込みは許可されるか？",
            "jir": (
                "規則 R1: もし 管理者(主体=?X) = 偽 ならば 書込(主体=?X, 対象=ファイルサーバ, 可能) = 偽\n"
                "例外 R2: もし バックアップ処理() = 真 ならば 書込(主体=システム, 対象=ファイルサーバ, 可能) = 真\n"
                "事実 F1: バックアップ処理() = 真\n"
                "質問 Q1: 書込(主体=システム, 対象=ファイルサーバ, 可能) = ?"
            ),
            "rtype": "none",
        },
        {
            "input": "開発環境へのデプロイは全開発者に許可。ただし本番環境はリリース管理者のみ可。宮本はリリース管理者ではない。宮本は本番環境にデプロイできるか？",
            "jir": (
                "規則 R1: もし リリース管理者(主体=?X) = 偽 ならば デプロイ(主体=?X, 対象=本番環境, 可能) = 偽\n"
                "事実 F1: リリース管理者(主体=宮本) = 偽\n"
                "質問 Q1: デプロイ(主体=宮本, 対象=本番環境, 可能) = ?"
            ),
            "rtype": "none",
        },
    ]
    for i, s in enumerate(extra):
        tid += 1
        e = _make_example(f"dv2-l2-e-{tid:03d}", s["input"], s["jir"],
                          "L2", "RULE/EXCEPTION/FACT/QUERY",
                          "residual" if s["rtype"] != "none" else "easy",
                          s["rtype"], "formal")
        if e:
            ex.append(e)

    return ex


# ══════════════════════════════════════════════════════════════════════════════
# L3 — Variable rules (~10%)
# ══════════════════════════════════════════════════════════════════════════════

def _l3():
    ex = []
    tid = 0

    scenarios = [
        {
            "input": "総務部員は全員、勤怠報告を提出する義務がある。大田は総務部員だ。大田は勤怠報告を提出する義務があるか？",
            "jir": (
                "規則 R1: もし 総務部員(主体=?X) = 真 ならば 提出(主体=?X, 対象=勤怠報告, 義務) = 真\n"
                "事実 F1: 総務部員(主体=大田) = 真\n"
                "質問 Q1: 提出(主体=大田, 対象=勤怠報告, 義務) = ?"
            ),
        },
        {
            "input": "開発部所属の社員は全員VPNサービスを使える。石川は開発部所属である。石川はVPNサービスを使えるか？",
            "jir": (
                "規則 R1: もし 開発部所属(主体=?X) = 真 ならば 利用(主体=?X, 対象=VPNサービス, 可能) = 真\n"
                "事実 F1: 開発部所属(主体=石川) = 真\n"
                "質問 Q1: 利用(主体=石川, 対象=VPNサービス, 可能) = ?"
            ),
        },
        {
            "input": "承認権限を持つ者は全員、稟議書を承認できる。小野は承認権限を持つ。小野は稟議書を承認できるか？",
            "jir": (
                "規則 R1: もし 承認権限あり(主体=?X) = 真 ならば 承認(主体=?X, 対象=稟議書, 可能) = 真\n"
                "事実 F1: 承認権限あり(主体=小野) = 真\n"
                "質問 Q1: 承認(主体=小野, 対象=稟議書, 可能) = ?"
            ),
        },
        {
            "input": "営業部の社員はすべて営業目標の達成が求められる。藤田は営業部だ。藤田に営業目標の達成が求められるか？",
            "jir": (
                "規則 R1: もし 営業部員(主体=?X) = 真 ならば 達成(主体=?X, 対象=営業目標, 義務) = 真\n"
                "事実 F1: 営業部員(主体=藤田) = 真\n"
                "質問 Q1: 達成(主体=藤田, 対象=営業目標, 義務) = ?"
            ),
        },
    ]

    for i, s in enumerate(scenarios):
        tid += 1
        e = _make_example(f"dv2-l3-e-{tid:03d}", s["input"], s["jir"],
                          "L3", "RULE/FACT/QUERY", "easy", "none", "formal")
        if e:
            ex.append(e)

    return ex


# ══════════════════════════════════════════════════════════════════════════════
# L4 — Quantifiers (~8%)
# ══════════════════════════════════════════════════════════════════════════════

def _l4():
    ex = []
    tid = 0

    scenarios = [
        {
            "input": "営業部員は小野、藤田、岡本の3名。小野は営業目標を達成。藤田も達成、岡本も達成した。営業部員全員が営業目標を達成したか？",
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
            "input": "管理職は長谷川と山崎の2名。長谷川は安全講習を修了。山崎は未修了。管理職のうち誰か安全講習を修了したか？",
            "jir": (
                "事実 D1: 管理職(主体=長谷川) = 真\n"
                "事実 D2: 管理職(主体=山崎) = 真\n"
                "事実 F1: 修了(主体=長谷川, 対象=安全講習) = 真\n"
                "事実 F2: 修了(主体=山崎, 対象=安全講習) = 偽\n"
                "量化 Q1: 存在 ?X in 管理職: 修了(主体=?X, 対象=安全講習) = 真"
            ),
        },
        {
            "input": "今月の当番は横山、杉本、前田の3人。横山は掃除当番を実施した。杉本も実施。前田は未実施。当番のうち掃除当番を実施しなかった者はいるか？",
            "jir": (
                "事実 D1: 当番(主体=横山) = 真\n"
                "事実 D2: 当番(主体=杉本) = 真\n"
                "事実 D3: 当番(主体=前田) = 真\n"
                "事実 F1: 実施(主体=横山, 対象=掃除当番) = 真\n"
                "事実 F2: 実施(主体=杉本, 対象=掃除当番) = 真\n"
                "事実 F3: 実施(主体=前田, 対象=掃除当番) = 偽\n"
                "量化 Q1: 存在 ?X in 当番: 実施(主体=?X, 対象=掃除当番) = 偽"
            ),
        },
        {
            "input": "プロジェクトメンバーは原田、宮本、内田の3名。このうち原田はレビュー完了。宮本も完了。内田は未完了。プロジェクトメンバー全員がレビュー完了したか？",
            "jir": (
                "事実 D1: メンバー(主体=原田) = 真\n"
                "事実 D2: メンバー(主体=宮本) = 真\n"
                "事実 D3: メンバー(主体=内田) = 真\n"
                "事実 F1: レビュー完了(主体=原田) = 真\n"
                "事実 F2: レビュー完了(主体=宮本) = 真\n"
                "事実 F3: レビュー完了(主体=内田) = 偽\n"
                "量化 Q1: 全称 ?X in メンバー: レビュー完了(主体=?X) = 真"
            ),
        },
    ]

    for i, s in enumerate(scenarios):
        tid += 1
        e = _make_example(f"dv2-l4-e-{tid:03d}", s["input"], s["jir"],
                          "L4", "FACT/QUANTIFIER",
                          "residual" if i >= 2 else "easy",
                          "none" if i < 2 else "paraphrase", "formal")
        if e:
            ex.append(e)

    return ex


# ══════════════════════════════════════════════════════════════════════════════
# L5 — Closed world (~20% — THICK ALLOCATION)
# ══════════════════════════════════════════════════════════════════════════════

def _l5():
    ex = []
    tid = 0

    scenarios = [
        # Basic: two items, domain predicate
        {
            "input": "利用可能な部屋は会議室Bと研修室のみだ。相談室は利用可能か？",
            "jir": (
                "事実 D1: 利用可能部屋(主体=会議室B) = 真\n"
                "事実 D2: 利用可能部屋(主体=研修室) = 真\n"
                "閉世界 C1: 利用可能(主体=?X) in 利用可能部屋\n"
                "質問 Q1: 利用可能(主体=相談室) = ?"
            ),
            "rtype": "none",
        },
        {
            "input": "有効トークンはTK01とTK02だけだ。TK03は有効か？",
            "jir": (
                "事実 D1: 有効トークン(主体=TK01) = 真\n"
                "事実 D2: 有効トークン(主体=TK02) = 真\n"
                "閉世界 C1: 有効(主体=?X) in 有効トークン\n"
                "質問 Q1: 有効(主体=TK03) = ?"
            ),
            "rtype": "none",
        },
        # Only/限定 pattern
        {
            "input": "営業部に所属するのは大田と石川に限る。小野は営業部所属か？",
            "jir": (
                "事実 D1: 営業部所属(主体=大田) = 真\n"
                "事実 D2: 営業部所属(主体=石川) = 真\n"
                "閉世界 C1: 所属(主体=?X, 対象=営業部) in 営業部所属\n"
                "質問 Q1: 所属(主体=小野, 対象=営業部) = ?"
            ),
            "rtype": "paraphrase",
        },
        # Domain with three items
        {
            "input": "このプロジェクトの担当は藤田、岡本、長谷川の3名だけ。山崎は担当か？",
            "jir": (
                "事実 D1: 担当者(主体=藤田) = 真\n"
                "事実 D2: 担当者(主体=岡本) = 真\n"
                "事実 D3: 担当者(主体=長谷川) = 真\n"
                "閉世界 C1: 担当(主体=?X, 対象=プロジェクト) in 担当者\n"
                "質問 Q1: 担当(主体=山崎, 対象=プロジェクト) = ?"
            ),
            "rtype": "paraphrase",
        },
        # 以外に〜ない pattern
        {
            "input": "システムWのアクセス権を持つのは開発部と法務部以外にない。広報部はアクセス権があるか？",
            "jir": (
                "事実 D1: アクセス権あり(主体=開発部) = 真\n"
                "事実 D2: アクセス権あり(主体=法務部) = 真\n"
                "閉世界 C1: アクセス権あり(主体=?X) in アクセス権あり\n"
                "質問 Q1: アクセス権あり(主体=広報部) = ?"
            ),
            "rtype": "paraphrase",
        },
        # のみ + domain with modifier
        {
            "input": "登録済のサービスはクラウドストレージと監視ツールのみ。バックアップは登録済か？",
            "jir": (
                "事実 D1: 登録済(主体=クラウドストレージ) = 真\n"
                "事実 D2: 登録済(主体=監視ツール) = 真\n"
                "閉世界 C1: 登録済(主体=?X) in 登録済\n"
                "質問 Q1: 登録済(主体=バックアップ) = ?"
            ),
            "rtype": "none",
        },
        # 〜は〜に限られる pattern
        {
            "input": "管理職に就けるのは部長経験者に限られる。横山は部長経験者だ。杉本は部長経験者ではない。杉本は管理職に就けるか？",
            "jir": (
                "事実 D1: 管理職資格者(主体=横山) = 真\n"
                "閉世界 C1: 管理職就任(主体=?X, 可能) in 管理職資格者\n"
                "質問 Q1: 管理職就任(主体=杉本, 可能) = ?"
            ),
            "rtype": "paraphrase",
        },
        # だけ + fact with closed world on facts
        {
            "input": "会議室Bを使えるのは総務部員だけだ。石川は総務部員。小野は開発部員。小野は会議室Bを使えるか？",
            "jir": (
                "事実 D1: 総務部員(主体=石川) = 真\n"
                "閉世界 C1: 利用可(主体=?X, 対象=会議室B) in 総務部員\n"
                "質問 Q1: 利用可(主体=小野, 対象=会議室B) = ?"
            ),
            "rtype": "none",
        },
    ]

    for i, s in enumerate(scenarios):
        tid += 1
        e = _make_example(f"dv2-l5-e-{tid:03d}", s["input"], s["jir"],
                          "L5", "FACT/CLOSED_WORLD/QUERY",
                          "residual" if s["rtype"] != "none" else "easy",
                          s["rtype"], "formal")
        if e:
            ex.append(e)

    # Additional L5 scenarios for volume
    extra = [
        {
            "input": "執務室に入れるのは総務部員のみである。内田は開発部員だ。内田は執務室に入れるか？",
            "jir": (
                "事実 D1: 総務部員(主体=内田) = 偽\n"
                "閉世界 C1: 入室可(主体=?X, 対象=執務室) in 総務部員\n"
                "質問 Q1: 入室可(主体=内田, 対象=執務室) = ?"
            ),
            "rtype": "none",
        },
        {
            "input": "認定講師は中島と村上だけ。藤原は認定講師か？",
            "jir": (
                "事実 D1: 認定講師(主体=中島) = 真\n"
                "事実 D2: 認定講師(主体=村上) = 真\n"
                "閉世界 C1: 認定講師(主体=?X) in 認定講師\n"
                "質問 Q1: 認定講師(主体=藤原) = ?"
            ),
            "rtype": "none",
        },
        {
            "input": "部品Zのサプライヤは大田電機と石川工業に限られる。杉本商事は部品Zのサプライヤか？",
            "jir": (
                "事実 D1: サプライヤ(主体=大田電機, 対象=部品Z) = 真\n"
                "事実 D2: サプライヤ(主体=石川工業, 対象=部品Z) = 真\n"
                "閉世界 C1: サプライヤ(主体=?X, 対象=部品Z) in サプライヤ\n"
                "質問 Q1: サプライヤ(主体=杉本商事, 対象=部品Z) = ?"
            ),
            "rtype": "paraphrase",
        },
        {
            "input": "特権コマンドを実行できるのはシステム管理者役のみ。前田は一般ユーザー役だ。前田は特権コマンドを実行できるか？",
            "jir": (
                "事実 D1: システム管理者(主体=前田) = 偽\n"
                "閉世界 C1: 特権実行(主体=?X, 可能) in システム管理者\n"
                "質問 Q1: 特権実行(主体=前田, 可能) = ?"
            ),
            "rtype": "none",
        },
        {
            "input": "データベースの読み取り権限があるのは営業部と経理部の2部署のみだ。開発部はデータベースの読み取り権限があるか？",
            "jir": (
                "事実 D1: 読取権限あり(主体=営業部) = 真\n"
                "事実 D2: 読取権限あり(主体=経理部) = 真\n"
                "閉世界 C1: 読取権限あり(主体=?X) in 読取権限あり\n"
                "質問 Q1: 読取権限あり(主体=開発部) = ?"
            ),
            "rtype": "none",
        },
        {
            "input": "認証基盤の管理者は横山ひとりだけだ。杉本は認証基盤の管理者か？",
            "jir": (
                "事実 D1: 認証基盤管理者(主体=横山) = 真\n"
                "閉世界 C1: 認証基盤管理者(主体=?X) in 認証基盤管理者\n"
                "質問 Q1: 認証基盤管理者(主体=杉本) = ?"
            ),
            "rtype": "paraphrase",
        },
    ]
    for i, s in enumerate(extra):
        tid += 1
        e = _make_example(f"dv2-l5-e-{tid:03d}", s["input"], s["jir"],
                          "L5", "FACT/CLOSED_WORLD/QUERY",
                          "residual" if s["rtype"] != "none" else "easy",
                          s["rtype"], "formal")
        if e:
            ex.append(e)

    return ex


# ══════════════════════════════════════════════════════════════════════════════
# L6 — Constraints (~7%)
# ══════════════════════════════════════════════════════════════════════════════

def _l6():
    ex = []
    tid = 0

    scenarios = [
        {
            "input": "見積額は120、予算額は200だ。見積額は予算額以下か？",
            "jir": "事実 F1: 見積額(値=120) = 真\n事実 F2: 予算額(値=200) = 真\n質問 Q1: 以下(左=120, 右=200) = ?",
        },
        {
            "input": "申請日は2026年4月15日、受理日は2026年4月30日である。受理日は申請日以後か？",
            "jir": "事実 F1: 申請日(値=2026-04-15) = 真\n事実 F2: 受理日(値=2026-04-30) = 真\n質問 Q1: 以後(左=2026-04-30, 右=2026-04-15) = ?",
        },
        {
            "input": "最低必要人数は5人。申込者は大田、石川、小野、藤田、岡本、長谷川の6名。申込者数は最低必要人数以上か？",
            "jir": "事実 F1: 最低数(値=5) = 真\n事実 F2: 申込数(値=6) = 真\n質問 Q1: 以上(左=6, 右=5) = ?",
        },
        {
            "input": "納期は2026年8月15日、実際の完了日は2026年8月28日である。完了日は納期以前か？",
            "jir": "事実 F1: 納期(値=2026-08-15) = 真\n事実 F2: 完了日(値=2026-08-28) = 真\n質問 Q1: 以前(左=2026-08-28, 右=2026-08-15) = ?",
        },
    ]

    for i, s in enumerate(scenarios):
        tid += 1
        e = _make_example(f"dv2-l6-e-{tid:03d}", s["input"], s["jir"],
                          "L6", "FACT/CONSTRAINT/QUERY", "easy", "none", "formal")
        if e:
            ex.append(e)

    return ex


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> int:
    all_examples = _l0() + _l1() + _l2() + _l3() + _l4() + _l5() + _l6()

    print(f"Generated {len(all_examples)} examples")

    # Validate levels
    by_cap = {}
    for e in all_examples:
        cap = e["metadata"]["capability"]
        by_cap[cap] = by_cap.get(cap, 0) + 1

    total = len(all_examples)
    print("\nLevel distribution:")
    l0_pct = by_cap.get("L0", 0) / total * 100
    l2_pct = by_cap.get("L2", 0) / total * 100
    l5_pct = by_cap.get("L5", 0) / total * 100
    for cap in sorted(by_cap):
        pct = by_cap[cap] / total * 100
        print(f"  {cap}: {by_cap[cap]} ({pct:.1f}%)")

    # Check requirements
    ok = True
    if l0_pct > 40:
        print(f"  WARNING: L0 = {l0_pct:.1f}% exceeds 40% target")
    if l2_pct < 15:
        print(f"  WARNING: L2 = {l2_pct:.1f}% below 15% target")
    if l5_pct < 15:
        print(f"  WARNING: L5 = {l5_pct:.1f}% below 15% target")

    by_rtype = {}
    for e in all_examples:
        rt = e["metadata"]["residual_type"]
        by_rtype[rt] = by_rtype.get(rt, 0) + 1
    print("\nResidual type distribution:")
    for rt in sorted(by_rtype):
        print(f"  {rt}: {by_rtype[rt]}")

    # Validate no overlap with frozen test
    frozen = load_jsonl("examples/v2_eval_phaseA.jsonl")
    frozen_inputs = {e.input for e in frozen}
    frozen_ids = {e.example_id for e in frozen}
    overlap_inp = [e for e in all_examples if e["input"] in frozen_inputs]
    overlap_id = [e for e in all_examples if e["id"] in frozen_ids]
    if overlap_inp:
        print(f"ERROR: {len(overlap_inp)} inputs overlap with frozen test!")
        return 1
    if overlap_id:
        print(f"ERROR: {len(overlap_id)} IDs overlap with frozen test!")
        return 1
    print("\nFrozen test overlap check: PASS")

    # Validate all JIR
    failed = 0
    for e in all_examples:
        try:
            V2Example.from_jir(example_id=e["id"], input=e["input"], target_jir=e["target_jir"])
        except Exception as ex:
            print(f"  FAIL {e['id']}: {ex}")
            failed += 1
    if failed:
        print(f"\n{failed} JIR validation failures — fix before writing")
        return 1

    print(f"JIR validation: ALL {len(all_examples)} PASSED")

    # Write
    with OUTPUT.open("w", encoding="utf-8") as f:
        for e in all_examples:
            v2 = V2Example.from_jir(example_id=e["id"], input=e["input"], target_jir=e["target_jir"], metadata=e["metadata"])
            record = {
                "id": v2.example_id, "input": v2.input, "target_jir": v2.target_jir,
                "metadata": v2.metadata,
            }
            if v2.logic_result:
                record["logic_result"] = v2.logic_result.to_jsonable()
            if v2.answer:
                record["answer"] = v2.answer
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nWritten {len(all_examples)} → {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
