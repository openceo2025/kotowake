"""訓練プールの命題を厚くする（合成データ、課金なし）。

    python3 scripts/thicken_corpus.py --output data/corpus/thickened.jsonl

## なぜ必要か

隔離プールの機械チェック合格分 3011 件は、AST 族が 177 しかない
（train split は 125）。**命題としては 125 種類しかない**ということで、
AGENTS.md が警告する「テンプレート同族」の状態にある。

## 何を厚くするのか

測定された残差の実体は**述語の同義**である（凍結の 32.2%）。

```text
在庫が尽きたとき   -> 在庫切れ()    尽きる → 切れ
寄付が集まった場合 -> 寄付集約()    集まる → 集約
```

規則層は `尽きる(主体=在庫)` までは出せる。参加者も構造も合っていて、
呼び名だけが違う。したがって厚くすべきは**動詞とサ変名詞の対の多様性**で
あって、同じ命題の言い回しの数ではない。

## 正直に書いておくこと

これは CLAUDE.md §2.7 段階1 の合成データである。自然さでは実文に劣る。
**生成器は私（claude-opus-5）なので、私はこのデータを judge できない**
（`gates.decide_tier` が generator ≠ judge を要求する）。別の judge が要る。

評価セットは私が作らない。訓練データの偏りは独立な評価で検出できるが、
評価データの偏りは検出できない。前者は測れるリスク、後者は無効化である。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.corpus.gates import decide_tier, run_mechanical_checks
from kotowake.v2.corpus.provenance import (
    CandidateRecord,
    CorpusTier,
    ReviewStatus,
    ast_family_id,
    candidate_id,
)

GENERATOR = "claude-opus-5"
PROMPT_VERSION = "thicken-v1"

# ── 動詞 → サ変名詞 の対 ───────────────────────────────────────────────
# 残差の実体。規則層は左を出し、gold は右を要求する。
# 一語ずつ手で挙げたものであり、網羅ではない。
PREDICATE_PAIRS: list[tuple[str, str, str, str]] = [
    # (主語, 動詞の連用/た形, gold の複合状態名詞, 動詞の辞書形)
    ("在庫", "尽きた", "在庫切れ", "尽きる"),
    ("寄付", "集まった", "寄付集約", "集まる"),
    ("許認可", "下りた", "許認可取得", "下りる"),
    ("原本", "揃った", "原本充足", "揃う"),
    ("水位", "上がった", "水位上昇", "上がる"),
    ("金利", "上がった", "金利上昇", "上がる"),
    ("需要", "減った", "需要減少", "減る"),
    ("騒音", "基準を超えた", "騒音超過", "超える"),
    ("菌数", "規定を下回った", "菌数適合", "下回る"),
    ("翻訳", "上がった", "翻訳完了", "上がる"),
    ("展示", "終わった", "展示終了", "終わる"),
    ("署名", "揃った", "署名充足", "揃う"),
    ("試運転", "済んだ", "試運転完了", "済む"),
    ("採点", "終わった", "採点完了", "終わる"),
    ("会費", "納められた", "会費納付", "納める"),
    ("身分証", "示された", "身分証提示", "示す"),
    ("研修", "終わった", "研修修了", "終わる"),
    ("測定", "済んだ", "測定完了", "済む"),
    ("入金", "確かめられた", "入金確認", "確かめる"),
    ("荷物", "着いた", "荷物到着", "着く"),
    ("苦情", "寄せられた", "苦情受付", "寄せる"),
    ("霜", "降りた", "霜発生", "降りる"),
    ("停電", "起きた", "停電発生", "起きる"),
    ("欠品", "生じた", "欠品発生", "生じる"),
    ("価格", "下がった", "価格低下", "下がる"),
    ("残高", "増えた", "残高増加", "増える"),
    ("期限", "過ぎた", "期限超過", "過ぎる"),
    ("定員", "埋まった", "定員充足", "埋まる"),
    ("書類", "出された", "書類提出", "出す"),
    ("免許", "取得された", "免許保有", "取得する"),
    ("検査", "通った", "検査合格", "通る"),
    ("債務", "返された", "債務弁済", "返す"),
    ("空席", "出た", "空席発生", "出る"),
    ("温度", "下がった", "温度低下", "下がる"),
    ("湿度", "上がった", "湿度上昇", "上がる"),
    ("回線", "切れた", "回線断", "切れる"),
    ("部品", "遅れた", "部品遅延", "遅れる"),
    ("鍵", "返された", "鍵返却", "返す"),
    ("議決", "経られた", "議決成立", "経る"),
    ("在庫", "確保された", "在庫確保", "確保する"),
    ("処方", "確かめられた", "処方確認", "確かめる"),
    ("重複投薬", "見つかった", "重複投薬発見", "見つかる"),
    ("与信", "限度を超えた", "与信超過", "超える"),
    ("数量", "食い違った", "数量相違", "食い違う"),
    ("予約", "入った", "予約受付", "入る"),
    ("定員", "超えた", "定員超過", "超える"),
    ("虚偽", "書かれた", "虚偽記載", "書く"),
    ("瑕疵", "分かった", "瑕疵判明", "分かる"),
    ("健康診断", "終わっていない", "健康診断未了", "終わる"),
    ("測定値", "基準に収まった", "基準内", "収まる"),
    ("警報", "出された", "警報発令", "出す"),
    ("納品", "終わった", "納品完了", "終わる"),
    ("汚損", "見つかった", "汚損発見", "見つかる"),
    ("蔵書", "戻された", "蔵書返却", "戻す"),
    ("助成要件", "満たされた", "助成要件充足", "満たす"),
    ("他制度", "重なった", "制度重複", "重なる"),
    ("委任状", "示された", "委任状提示", "示す"),
    ("利益", "相反した", "利益相反", "相反する"),
]

# ── 帰結（規則の結論）────────────────────────────────────────────────
CONSEQUENCES: list[tuple[str, str]] = [
    ("代替品を案内する", "案内する(対象=代替品)"),
    ("奨学金を増額する", "増額する(対象=奨学金)"),
    ("着工できる", "着工(可能)"),
    ("受理する", "受理する()"),
    ("堰を開放する", "開放する(対象=堰)"),
    ("借換を検討する", "検討する(対象=借換)"),
    ("減産に踏み切る", "踏み切る(方向=減産)"),
    ("操業を停止する", "停止する(対象=操業)"),
    ("出荷を認める", "認める(対象=出荷)"),
    ("組版に回す", "回す(方向=組版)"),
    ("什器を返却する", "返却する(対象=什器)"),
    ("効力が生じる", "生じる(主体=効力)"),
    ("引き渡す", "引き渡す()"),
    ("結果を公開する", "公開する(対象=結果)"),
    ("施設を利用できる", "利用(対象=施設, 可能)"),
    ("入館できる", "入館(可能)"),
    ("実務に就ける", "就く(相手=実務, 可能)"),
    ("報告する", "報告する()"),
    ("発送手続に移る", "移る(方向=発送手続)"),
    ("受取証を交付する", "交付する(対象=受取証)"),
]

# ── 条件の言い回し（標識は打ち止め済みの在庫から）─────────────────────
CONDITION_FORMS = ["ときは", "場合は", "なら", "たら"]

# ── パラフレーズの persona ─────────────────────────────────────────────
# 言い換えは表層だけを変える。否定・様相・数量・固有名は触らない。
PERSONAS: dict[str, tuple[str, str]] = {
    "keigo": ("ときは", "際には"),
    "colloquial": ("ときは", "ときって"),
    "business_casual": ("ときは", "場合には"),
    "split_join": ("ときは", "とき、"),
}


def _condition_atom(gold_noun: str) -> str:
    return f"{gold_noun}()"


def _attach_condition(inflected: str, form: str) -> str:
    """条件標識を活用形に正しく付ける。

    「たら」は た形の上に重ねられない（「揃ったたら」は非文）。
    た形の た を落としてから付ける（揃った -> 揃っ + たら）。
    た形でないものには「たら」を使わない。
    """
    if form != "たら":
        return inflected + form
    if inflected.endswith("た"):
        return inflected[:-1] + "たら"
    return inflected + "ときは"


def build_examples() -> list[tuple[str, str, str, str]]:
    """(原文, 言い換え, gold_jir, persona) を組み立てる。"""
    out: list[tuple[str, str, str, str]] = []
    personas = list(PERSONAS.items())
    for index, (subject, inflected, gold_noun, _lemma) in enumerate(PREDICATE_PAIRS):
        consequence_text, consequence_atom = CONSEQUENCES[index % len(CONSEQUENCES)]
        form = CONDITION_FORMS[index % len(CONDITION_FORMS)]

        original = f"{subject}が{_attach_condition(inflected, form)}{consequence_text}。"
        gold = (
            f"規則 R1: もし {_condition_atom(gold_noun)} = 真 "
            f"ならば {consequence_atom} = 真"
        )

        persona_name, (needle, replacement) = personas[index % len(personas)]
        paraphrase = original.replace(needle, replacement)
        if paraphrase == original:
            # その言い回しを含まない文は、丁寧体への言い換えで差をつける
            paraphrase = original.replace("。", "ということです。")
            persona_name = "keigo"
        out.append((original, paraphrase, gold, persona_name))
    return out


def make_record(
    original: str, paraphrase: str, gold: str, persona: str, index: int
) -> CandidateRecord:
    checks = run_mechanical_checks(original, paraphrase, gold)
    now = datetime.now(timezone.utc).isoformat()
    record = CandidateRecord(
        candidate_id="",
        ast_family_id=ast_family_id(gold),
        source_example_id=f"thicken-{index:04d}",
        root_example_id=f"thicken-{index:04d}",
        source_dataset="scripts/thicken_corpus.py",
        source_split="train",
        original=original,
        paraphrase=paraphrase,
        gold_jir=gold,
        persona=persona,
        candidate_index=0,
        generator_model=GENERATOR,
        generator_prompt_version=PROMPT_VERSION,
        judge_model="",
        judge_prompt_version="",
        judge_verdict="",
        judge_confidence=0.0,
        judge_reason="",
        mechanical_checks=checks,
        review_status=ReviewStatus.NONE,
        review_method="",
        review_notes="",
        corpus_tier=CorpusTier.QUARANTINE,
        generated_at=now,
    )
    return replace(
        record,
        candidate_id=candidate_id(
            source_example_id=record.source_example_id,
            original=record.original,
            paraphrase=record.paraphrase,
            persona=record.persona,
            generator_model=record.generator_model,
            generator_prompt_version=record.generator_prompt_version,
            candidate_index=record.candidate_index,
        ),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Thicken the training pool (synthetic)")
    ap.add_argument("--output", default="data/corpus/thickened.jsonl")
    args = ap.parse_args()

    rows = build_examples()
    records = [
        make_record(o, p, g, persona, i) for i, (o, p, g, persona) in enumerate(rows)
    ]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_jsonable(), ensure_ascii=False) + "\n")

    families = {r.ast_family_id for r in records}
    passed = sum(1 for r in records if r.mechanical_checks.ok)
    tiers = {}
    for record in records:
        tier = decide_tier(record).tier.value
        tiers[tier] = tiers.get(tier, 0) + 1

    print(f"生成            : {len(records)} 件")
    print(f"AST 族          : {len(families)}")
    print(f"機械チェック合格: {passed}")
    print(f"tier            : {tiers}")
    print(f"書き出し先      : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
