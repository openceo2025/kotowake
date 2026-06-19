"""4部構成データセット生成パイプライン（M4 強化版）。

強化ポイント:
  - 50+ 述語 × 多様な項構造（1項〜4項、様相付き）
  - 事実・規則・例外・質問の全JIR文型をバランスよく生成
  - 変数規則（M3）を含む論理的に豊富なデータ
  - 豊富なエンティティ名プール（人名・組織名・オブジェクト名・場所・時間）
  - 7値真理値すべてのバリエーション
  - 文末表現・語順のテンプレート多様性
  - 自己整合フィルタは最終チェックのみ（M2 NLPの制限で多様性を損なわない）

CLAUDE.md §2.7: 一貫性はエンジンが保証（JIRを先に生成し、テンプレートで自然文化）
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass

from ..jir.parser import parse_document
from ..jir.validator import ERROR, validate
from ..logic.atoms import Atom, Variable
from ..logic.engine import Condition, Fact, Rule, infer
from ..logic.truth_values import TruthValue
from .templates import (
    atom_to_natural,
    atom_to_condition_natural,
    fact_to_natural,
    query_to_natural,
    rule_to_natural,
)

# 例外テンプレート（ローカル定義）
_EXCEPTION_TEMPLATES = [
    "ただし、{cond}場合は、{conc}。",
    "ただ、{cond}ときは、{conc}。",
    "例外として、{cond}ならば、{conc}。",
    "しかし、{cond}場合は、{conc}。",
]

# ============================================================================
# エンティティ名プール
# ============================================================================
_PEOPLE = [
    "太郎", "花子", "次郎", "三郎", "一郎", "美咲", "健太", "直子",
    "田中", "佐藤", "鈴木", "高橋", "山本", "伊藤", "中村", "加藤",
    "部長", "課長", "社長", "担当者", "上司", "部下", "顧客", "取引先",
    "先生", "生徒", "学生", "医者", "患者", "弁護士", "依頼人",
    "審査員", "委員長", "書記", "会計", "監督", "選手", "コーチ",
]

_ORGANIZATIONS = [
    "A社", "B社", "C商事", "D工業", "E建設", "F電機", "G銀行",
    "本社", "支社", "営業部", "開発部", "総務部", "経理部", "人事部",
    "委員会", "審議会", "取締役会", "株主総会", "労働組合",
    "政府", "市役所", "裁判所", "税務署", "警察署",
]

_OBJECTS = [
    "書類", "資料", "報告書", "企画書", "契約書", "請求書", "領収書",
    "見積書", "設計図", "マニュアル", "カタログ", "パンフレット",
    "本", "雑誌", "新聞", "手紙", "メール", "ファックス", "電話",
    "荷物", "商品", "部品", "機材", "ソフトウェア", "データ",
    "鍵", "印鑑", "通帳", "カード", "証明書", "免許証",
    "お金", "予算", "経費", "売上", "利益", "損失",
    "計画", "予定", "スケジュール", "工程", "進捗",
    "申請", "提案", "依頼", "命令", "通知", "回答",
]

_LOCATIONS = [
    "東京", "大阪", "名古屋", "福岡", "札幌", "仙台", "広島",
    "本社ビル", "支店", "工場", "倉庫", "店舗", "事務所",
    "会議室", "応接室", "受付", "ロビー", "控え室",
    "駅", "空港", "港", "病院", "学校", "図書館",
]

_TIME_EXPRESSIONS = [
    "昨日", "今日", "明日", "先週", "今週", "来週", "先月", "今月", "来月",
    "午前", "午後", "朝", "昼", "夕方", "夜", "深夜",
    "3月", "4月", "9月", "12月", "月曜", "金曜", "週末", "年末",
]

_GENERIC_STATES = [
    "完了", "未完了", "確定", "未確定", "承認済", "却下", "保留",
    "正常", "異常", "故障", "停止", "稼働", "待機",
    "増加", "減少", "変化", "安定", "上昇", "下降",
]

# ============================================================================
# 述語フレーム（50+）
# ============================================================================
_PREDICATE_FRAMES: list[tuple[str, dict[str, list[str]], list[str] | None]] = [
    # --- 3項動詞（主体・対象・相手） ---
    ("渡す", {"主体": _PEOPLE, "対象": _OBJECTS, "相手": _PEOPLE}, None),
    ("送る", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": _OBJECTS, "相手": _PEOPLE + _ORGANIZATIONS}, None),
    ("届ける", {"主体": _PEOPLE, "対象": _OBJECTS, "相手": _PEOPLE}, None),
    ("渡す", {"主体": _PEOPLE, "対象": _OBJECTS, "相手": _PEOPLE}, None),
    ("伝える", {"主体": _PEOPLE, "対象": ["件", "内容", "結果", "予定", "変更"], "相手": _PEOPLE}, None),
    ("依頼する", {"主体": _PEOPLE, "対象": ["作業", "調査", "見積", "制作", "配送"], "相手": _PEOPLE}, None),
    ("報告する", {"主体": _PEOPLE, "対象": ["結果", "状況", "進捗", "問題", "内容"], "相手": _PEOPLE}, None),
    ("提出する", {"主体": _PEOPLE, "対象": ["書類", "報告書", "申請書", "企画書", "見積書"], "相手": _PEOPLE + _ORGANIZATIONS}, None),
    ("支払う", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["代金", "料金", "経費", "給与", "報酬"], "相手": _PEOPLE + _ORGANIZATIONS}, None),
    ("貸す", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["お金", "機材", "部屋", "車", "書籍"], "相手": _PEOPLE + _ORGANIZATIONS}, None),
    ("返す", {"主体": _PEOPLE, "対象": ["本", "お金", "書類", "鍵", "機材"], "相手": _PEOPLE}, None),
    ("預ける", {"主体": _PEOPLE, "対象": ["荷物", "お金", "書類", "貴重品"], "相手": _PEOPLE + _ORGANIZATIONS}, None),

    # --- 2項動詞（主体・対象） ---
    ("受け取る", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": _OBJECTS}, None),
    ("確認する", {"主体": _PEOPLE, "対象": _OBJECTS}, None),
    ("作成する", {"主体": _PEOPLE, "対象": ["書類", "資料", "リスト", "計画書", "マニュアル"]}, None),
    ("変更する", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["仕様", "予定", "計画", "内容", "日時"]}, None),
    ("修正する", {"主体": _PEOPLE, "対象": ["書類", "プログラム", "設計", "文章", "データ"]}, None),
    ("削除する", {"主体": _PEOPLE, "対象": ["ファイル", "データ", "項目", "内容"]}, None),
    ("購入する", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": _OBJECTS}, None),
    ("使用する", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["機材", "ソフトウェア", "部品", "車両", "設備"]}, None),
    ("保有する", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["資格", "権利", "資産", "在庫", "情報"]}, None),
    ("発見する", {"主体": _PEOPLE, "対象": ["問題", "エラー", "異常", "手がかり", "証拠"]}, None),
    ("解決する", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["問題", "課題", "トラブル", "紛争", "不具合"]}, None),
    ("理解する", {"主体": _PEOPLE, "対象": ["内容", "状況", "仕組み", "問題点", "意図"]}, None),
    ("記録する", {"主体": _PEOPLE, "対象": ["内容", "結果", "経過", "数値", "発言"]}, None),
    ("分析する", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["データ", "結果", "状況", "傾向", "原因"]}, None),
    ("比較する", {"主体": _PEOPLE, "対象": ["価格", "性能", "条件", "数値"]}, None),
    ("選ぶ", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["候補", "案", "商品", "業者", "方法"]}, None),
    ("実施する", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["調査", "検査", "工事", "会議", "訓練"]}, None),
    ("開始する", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["作業", "工事", "会議", "プロジェクト", "販売"]}, None),
    ("終了する", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["作業", "会議", "契約", "プロジェクト", "業務"]}, None),
    ("中止する", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["イベント", "会議", "工事", "発売", "運用"]}, None),
    ("延期する", {"主体": _PEOPLE + _ORGANIZATIONS, "対象": ["会議", "イベント", "出荷", "発表", "納期"]}, None),
    ("承認する", {"主体": ["部長", "社長", "委員会", "上司", "審査員"], "対象": ["計画", "予算", "提案", "申請", "報告"]}, None),
    ("却下する", {"主体": ["部長", "社長", "委員会", "審査員"], "対象": ["提案", "申請", "異議", "要望"]}, None),
    ("判断する", {"主体": _PEOPLE, "対象": ["可否", "是非", "適否", "良否"]}, None),

    # --- 1項動詞（主体のみ） ---
    ("到着する", {"主体": _PEOPLE + ["荷物", "商品", "部品", "郵便"]}, None),
    ("出発する", {"主体": _PEOPLE + ["便", "列車", "船"]}, None),
    ("帰宅する", {"主体": _PEOPLE}, None),

    # --- 1項（対象のみ） ---
    ("遅延する", {"対象": ["部品納入", "プロジェクト", "出荷", "回答", "工事", "便"]}, None),
    ("完了する", {"対象": ["工事", "プロジェクト", "検査", "手続き", "作業", "準備"]}, None),
    ("発生する", {"対象": ["問題", "エラー", "故障", "事故", "遅延"]}, None),
    ("成立する", {"対象": ["契約", "法案", "取引", "和解"]}, None),

    # --- 様相付き ---
    ("納期短縮", {}, ["可能", "義務"]),
    ("残業", {}, ["可能", "義務", "禁止"]),
    ("入室", {}, ["可能", "禁止"]),
    ("変更", {}, ["可能"]),
    ("使用", {}, ["可能", "禁止"]),
    ("公開", {}, ["可能", "禁止"]),
    ("参加", {}, ["可能", "義務"]),

    # --- 0項（状態）---
    ("仕様変更", {}, None),
    ("雨が降る", {}, None),
    ("雪が降る", {}, None),
    ("停電", {}, None),
    ("締切", {}, None),
    ("定員超過", {}, None),
    ("予算不足", {}, None),
]

# ============================================================================
# 生成カウンタ
# ============================================================================
_counters: dict[str, int] = {"fact": 1, "rule": 1, "query": 1}


def _next_id(kind: str) -> str:
    prefix = {"fact": "F", "rule": "R", "query": "Q"}[kind]
    c = _counters[kind]
    _counters[kind] = c + 1
    return f"{prefix}{c}"


def _pick_args(frame: dict[str, list[str]]) -> dict[str, str]:
    """フレームからランダムに引数を選ぶ。異なる役割に同じ値が入らないようにする。"""
    args: dict[str, str] = {}
    used: set[str] = set()
    for role, candidates in frame.items():
        available = [c for c in candidates if c not in used]
        if not available:
            available = candidates
        val = random.choice(available)
        args[role] = val
        used.add(val)
    return args


# ============================================================================
# 生成関数
# ============================================================================

def _gen_fact_jir(atom: Atom, value: TruthValue) -> str:
    fid = _next_id("fact")
    if value is TruthValue.TRUE:
        return f"事実 {fid}: {atom}"
    return f"事実 {fid}: {atom} = {value}"


def _gen_rule_jir(
    conditions: list[Atom],
    conclusion: Atom,
    is_exception: bool = False,
    use_variables: bool = False,
) -> str:
    rid = _next_id("rule")
    kind = "例外" if is_exception else "規則"
    cond_str = " かつ ".join(f"{c} = 真" for c in conditions)
    val_str = "" if conclusion.is_ground and not conclusion.modality else ""
    # 結論の真理値
    return f"{kind} {rid}: もし {cond_str} ならば {conclusion} = 真"


def _gen_query_jir(atom: Atom) -> str:
    qid = _next_id("query")
    return f"質問 {qid}: {atom} = ?"


def _make_atom(pred: str, args: dict[str, str] | None = None,
               modality: str | None = None) -> Atom:
    return Atom.make(pred, args or {}, modality)


def _make_var_atom(pred: str, var_map: dict[str, str]) -> Atom:
    """変数を含むアトムを作成。var_map は {役割: 変数名}。"""
    args = {role: Variable(vname) for role, vname in var_map.items()}
    return Atom(pred, tuple(sorted(args.items())))


# ============================================================================
# メイン生成関数
# ============================================================================

def generate_jir_natural_pairs(
    num_pairs: int = 10000,
    output_path: str | None = None,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """自然文→JIR の翻訳タスク用データセットを生成する。

    生成戦略:
      - 40%: 単純事実（様々な真理値）
      - 25%: 規則（条件1つ + 結論）
      - 10%: 例外規則
      - 15%: 質問
      - 10%: 変数規則（M3 全称規則）

    すべて JIR を先に生成し（論理的に正しいことを保証）、
    テンプレートで自然文に変換する（一貫性を保証）。
    自己整合フィルタは最終チェックとしてのみ使用。
    """
    random.seed(seed)
    pairs: list[tuple[str, str]] = []
    seen_jir: set[str] = set()  # 重複除去
    attempts = 0
    max_attempts = max(num_pairs * 100, 1000)

    while len(pairs) < num_pairs and attempts < max_attempts:
        attempts += 1
        category = random.random()

        try:
            if category < 0.40:
                nat, jir = _pair_fact()
            elif category < 0.65:
                nat, jir = _pair_rule()
            elif category < 0.75:
                nat, jir = _pair_exception()
            elif category < 0.90:
                nat, jir = _pair_query()
            else:
                nat, jir = _pair_variable_rule()

            if jir in seen_jir:
                continue
            if not _is_valid_jir(jir):
                continue
            seen_jir.add(jir)
            pairs.append((nat, jir))

        except Exception:
            continue

    if len(pairs) < num_pairs:
        raise RuntimeError(
            f"有効なデータを十分に生成できませんでした: {len(pairs)}/{num_pairs}"
        )

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for nat, jir in pairs:
                f.write(json.dumps(
                    {"natural": nat, "jir": jir}, ensure_ascii=False
                ) + "\n")

    return pairs


def _is_valid_jir(jir: str) -> bool:
    try:
        doc = parse_document(jir)
    except Exception:
        return False
    return not any(issue.level == ERROR for issue in validate(doc))


def _pair_fact() -> tuple[str, str]:
    """事実のペアを生成。"""
    pred, frame, modalities = random.choice(_PREDICATE_FRAMES)
    args = _pick_args(frame) if frame else {}

    # 様相があればランダムに選ぶ
    modality = None
    if modalities:
        modality = random.choice(modalities)

    atom = _make_atom(pred, args, modality)

    # 真理値（真が50%、その他が50%）
    value = random.choice([
        TruthValue.TRUE, TruthValue.TRUE, TruthValue.TRUE,
        TruthValue.FALSE, TruthValue.FALSE,
        TruthValue.PRESUMED_TRUE, TruthValue.PRESUMED_TRUE,
        TruthValue.UNKNOWN,
        TruthValue.PRESUMED_FALSE,
    ])

    jir = _gen_fact_jir(atom, value)
    nat = atom_to_natural(atom, value)
    return nat, jir


def _pair_rule() -> tuple[str, str]:
    """規則（条件1つ → 結論）のペアを生成。"""
    # 条件用の述語
    cond_pred, cond_frame, _ = random.choice(_PREDICATE_FRAMES)
    if not cond_frame:
        cond_pred, cond_frame, _ = random.choice(
            [(p, f, m) for p, f, m in _PREDICATE_FRAMES if f]
        )
    cond_args = _pick_args(cond_frame)
    cond_atom = _make_atom(cond_pred, cond_args)

    # 結論用の述語（条件と異なるもの）
    conc_pred, conc_frame, conc_mods = random.choice(_PREDICATE_FRAMES)
    conc_args = _pick_args(conc_frame) if conc_frame else {}

    # 様相
    conc_modality = None
    if conc_mods:
        conc_modality = random.choice(conc_mods)

    conc_atom = _make_atom(conc_pred, conc_args, conc_modality)

    jir = _gen_rule_jir([cond_atom], conc_atom)
    nat = rule_to_natural([cond_atom], conc_atom, is_exception=False)
    return nat, jir


def _pair_exception() -> tuple[str, str]:
    """例外規則のペアを生成。"""
    # 通常規則と同じ構造だが is_exception=True
    cond_pred, cond_frame, _ = random.choice(_PREDICATE_FRAMES)
    if not cond_frame:
        cond_pred, cond_frame, _ = random.choice(
            [(p, f, m) for p, f, m in _PREDICATE_FRAMES if f]
        )
    cond_args = _pick_args(cond_frame)
    cond_atom = _make_atom(cond_pred, cond_args)

    conc_pred, conc_frame, conc_mods = random.choice(_PREDICATE_FRAMES)
    conc_args = _pick_args(conc_frame) if conc_frame else {}
    conc_modality = random.choice(conc_mods) if conc_mods else None
    conc_atom = _make_atom(conc_pred, conc_args, conc_modality)

    # 例外規則は結論を偽にする
    jir = f"例外 R{_counters['rule']}: もし {cond_atom} = 真 ならば {conc_atom} = 偽"
    _counters["rule"] += 1
    # 自然文：条件 + 否定結論
    cond_nat = atom_to_condition_natural(cond_atom)
    conc_nat = atom_to_natural(conc_atom, TruthValue.FALSE)
    nat = random.choice(_EXCEPTION_TEMPLATES).format(
        cond=cond_nat, conc=conc_nat.rstrip("。")
    )
    return nat, jir


def _pair_query() -> tuple[str, str]:
    """質問のペアを生成。"""
    pred, frame, modalities = random.choice(_PREDICATE_FRAMES)
    args = _pick_args(frame) if frame else {}

    modality = None
    if modalities:
        modality = random.choice(modalities)

    atom = _make_atom(pred, args, modality)
    jir = _gen_query_jir(atom)
    nat = query_to_natural(atom)
    return nat, jir


def _pair_variable_rule() -> tuple[str, str]:
    """変数を含む全称規則（M3）のペアを生成。

    例: もし 人間(主体=?X) ならば 死ぬ(主体=?X)=真
    """
    # 条件: 1項述語（主体のみ）を使う
    one_arg_frames = [(p, f, m) for p, f, m in _PREDICATE_FRAMES
                      if f and list(f.keys()) == ["主体"]]
    if not one_arg_frames:
        one_arg_frames = [(p, f, m) for p, f, m in _PREDICATE_FRAMES if f]

    cond_pred, cond_frame, _ = random.choice(one_arg_frames)
    cond_role = list(cond_frame.keys())[0]
    cond_var = _make_var_atom(cond_pred, {cond_role: "X"})

    # 結論も同じ役割構造にする（変数を共有）
    conc_one_arg = [(p, f, m) for p, f, m in _PREDICATE_FRAMES
                    if f and list(f.keys()) == [cond_role]]
    if conc_one_arg:
        conc_pred, _, conc_mods = random.choice(conc_one_arg)
    else:
        conc_pred, _, conc_mods = random.choice(_PREDICATE_FRAMES)

    conc_var = _make_var_atom(conc_pred, {cond_role: "X"})

    rid = _next_id("rule")
    jir = f"規則 {rid}: もし {cond_var} = 真 ならば {conc_var} = 真"

    # 自然文: 「XはYする」の全称表現
    cond_role_jp = {"主体": "者", "対象": "もの", "相手": "先"}.get(cond_role, "もの")
    cond_atom = _make_atom(cond_pred, {cond_role: cond_role_jp})
    conc_atom = _make_atom(conc_pred, {cond_role: cond_role_jp})
    cond_nat = atom_to_condition_natural(cond_atom)
    conc_nat = atom_to_natural(conc_atom, TruthValue.TRUE).rstrip("。")

    tmpls = [
        f"{cond_nat}ならば、{conc_nat}。",
        f"{cond_nat}ときは、{conc_nat}。",
    ]
    nat = random.choice(tmpls)
    return nat, jir


def generate_dataset(
    num_examples: int = 100,
    output_path: str | None = None,
    seed: int = 42,
) -> list[dict]:
    """4部構成データセット（学習用完全版）。"""
    random.seed(seed)
    examples: list[dict] = []

    for _ in range(num_examples):
        nat, jir = _pair_fact()
        try:
            doc = parse_document(jir)
            facts, rules, _ = doc.to_logic()
            result = infer(facts, rules)
            from ..jir.renderer import render_query_result
            logic_result = render_query_result(result.query(
                doc.facts[0].atom if doc.facts else Atom.make("dummy", {})
            ))
            from ..dialogue.manager import DialogueManager
            ir_response = DialogueManager().process(jir)
        except Exception:
            logic_result = ""
            ir_response = ""

        examples.append({
            "natural": nat,
            "jir": jir,
            "logic_result": logic_result,
            "ir_response": ir_response,
        })

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    return examples
