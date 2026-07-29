"""訓練プールの命題を厚くする（合成データ、課金なし）。

    python3 scripts/thicken_corpus.py --output data/corpus/thickened.jsonl

## なぜ必要か

隔離プールの機械チェック合格分は AST 族が 177 しかない（train split は 145）。
**命題としては 145 種類しかない**ということで、AGENTS.md が警告する
「テンプレート同族」の状態にある。

## 何を厚くするのか

測定された残差の実体は**述語の同義**である。

```text
在庫が尽きたとき   -> 在庫切れ()    尽きる → 切れ
寄付が集まった場合 -> 寄付集約()    集まる → 集約
```

規則層は `尽きる(主体=在庫)` までは出せる。参加者も構造も合っていて、
呼び名だけが違う。したがって厚くすべきは**動詞とサ変名詞の対の多様性**で
あって、同じ命題の言い回しの数ではない。

## v2 — 独立 judge に落とされて作り直した

初版の 58 件を gpt-5 に judge してもらい、7 件が落ちた。
その 7 件と、全件を読み直して見つかった問題を構造で潰してある。

```text
落ちた理由                      v2 での対処
--------------------------------------------------------------
「議決が経られた」が非文        助詞を データに持たせた。
「定員が超えた」が非文          他動詞に「が」を付けられない
就く(相手=実務) の役割違い      役割もデータに持たせ、既定に頼らない
基準内() が項を落としている     gold のアトムを丸ごと書く
免許取得(出来事)→免許保有(状態) 事象と状態を取り違えない対を選んだ
```

judge が指摘しなかったが、全件を読んで見つけた問題も直した。

```text
条件と結論が index % で無関係に  領域ごとに束ね、領域内でだけ組む
  組まれていた                    （「霜が降りたら奨学金を増額する」を作らない）
言い換えが「ということです」を    persona ごとに文全体を作り替える
  付けるだけだった
```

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
from dataclasses import dataclass, replace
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
PROMPT_VERSION = "thicken-v2"


@dataclass(frozen=True)
class Condition:
    """規則の条件節。

    `particle` を持つのが v1 との違いである。「が」を決め打ちにしていた
    ために「議決が経られた」「定員が超えた」という非文が出た。
    他動詞に「が」は付かない。**文法をデータに持たせて、
    組み立て側が間違えられないようにする。**

    `gold_atom` はアトムを丸ごと書く。名詞化のときに項を落とすと
    「測定値が基準に収まった」が `基準内()` になり、何が基準内なのかが
    消える。
    """

    subject: str
    particle: str      # が / を
    inflected: str     # 動詞のた形
    gold_atom: str
    lemma: str

    def clause(self, form: str) -> str:
        """条件節の表層を組む。"""
        return f"{self.subject}{self.particle}{_attach_condition(self.inflected, form)}"


@dataclass(frozen=True)
class Consequence:
    text: str
    atom: str


@dataclass(frozen=True)
class Domain:
    """同じ場面**かつ同じ極性**に属する条件と結論の束。

    v1 は条件と結論を `index % len(CONSEQUENCES)` で組んでいたため、
    「霜が降りた場合は奨学金を増額する」のような文を作っていた。

    領域で束ねるだけでは足りなかった。分野を揃えても
    「荷物が着いた場合は代替品を案内する」（着荷したのに代替品？）が出る。
    **不足・異常を告げる条件と、充足・完了を告げる条件は別の束にする。**
    束の中では総当たりで組んでよい、という粒度まで割ってある。
    """

    name: str
    conditions: tuple[Condition, ...]
    consequences: tuple[Consequence, ...]


DOMAINS: tuple[Domain, ...] = (
    Domain(
        "在庫不足",
        (
            Condition("在庫", "が", "尽きた", "在庫切れ()", "尽きる"),
            Condition("欠品", "が", "生じた", "欠品発生()", "生じる"),
            Condition("数量", "が", "食い違った", "数量相違()", "食い違う"),
        ),
        (
            Consequence("代替品を案内する", "案内する(対象=代替品)"),
            Consequence("発注を起こす", "起こす(対象=発注)"),
            Consequence("出荷を止める", "止める(対象=出荷)"),
        ),
    ),
    Domain(
        "入荷完了",
        (
            Condition("在庫", "が", "確保された", "在庫確保()", "確保する"),
            Condition("荷物", "が", "着いた", "荷物到着()", "着く"),
        ),
        (
            Consequence("出荷を認める", "認める(対象=出荷)"),
            Consequence("受取証を交付する", "交付する(対象=受取証)"),
        ),
    ),
    Domain(
        "書類充足",
        (
            Condition("原本", "が", "揃った", "原本充足()", "揃う"),
            Condition("署名", "が", "揃った", "署名充足()", "揃う"),
            Condition("委任状", "が", "示された", "委任状提示()", "示す"),
            Condition("身分証", "が", "示された", "身分証提示()", "示す"),
        ),
        (
            Consequence("受理する", "受理する()"),
            Consequence("手続を進める", "進める(対象=手続)"),
        ),
    ),
    Domain(
        "許認可・議決",
        (
            Condition("許認可", "が", "下りた", "許認可取得()", "下りる"),
            # v1 の「議決が経られた」は非文、直した「議決を経た → 議決成立」は
            # 判定が割れた（1 巡目は却下、2 巡目は通過）。経ることと成立する
            # ことは同じでないという 1 巡目の指摘の方が正しいので、
            # 通ったからといって残さない。「議案が通る → 可決」は写して良い。
            Condition("議案", "が", "通った", "議案可決()", "通る"),
        ),
        (
            Consequence("着工できる", "着工(可能)"),
            Consequence("効力が生じる", "生じる(主体=効力)"),
        ),
    ),
    # 堰は水位に対する処置である。湿度や騒音では開けない。
    Domain(
        "水位の上昇",
        (
            Condition("水位", "が", "上がった", "水位上昇()", "上がる"),
            Condition("警報", "が", "出された", "警報発令()", "出す"),
        ),
        (
            Consequence("堰を開放する", "開放する(対象=堰)"),
            Consequence("避難を呼びかける", "呼びかける(対象=避難)"),
        ),
    ),
    Domain(
        "騒音の超過",
        (
            Condition("騒音", "が", "基準を超えた", "騒音超過()", "超える"),
            Condition("振動", "が", "基準を超えた", "振動超過()", "超える"),
        ),
        (
            Consequence("操業を停止する", "停止する(対象=操業)"),
            Consequence("防音を施す", "施す(対象=防音)"),
        ),
    ),
    # 換気は湿度に対する処置である。騒音では換気しない。
    Domain(
        "湿度の上昇",
        (
            Condition("湿度", "が", "上がった", "湿度上昇()", "上がる"),
            Condition("結露", "が", "生じた", "結露発生()", "生じる"),
        ),
        (
            Consequence("換気を強める", "強める(対象=換気)"),
            Consequence("除湿を行う", "行う(対象=除湿)"),
        ),
    ),
    Domain(
        "計測の適合",
        (
            # 「菌数が規定を下回った」を 菌数適合 にしていたが、
            # 「下回った」は事実の記述であって「適合」は評価である。
            # 本文に無い判断を gold に足していた（gpt-5 の指摘）。
            # 「満たす」なら適合そのものを言っているので写して良い。
            Condition("水質", "が", "基準を満たした", "水質適合()", "満たす"),
            # 項を落とさない。v1 の 基準内() は何が基準内かを消していた。
            Condition("測定値", "が", "基準に収まった", "基準内(対象=測定値)", "収まる"),
            Condition("温度", "が", "下がった", "温度低下()", "下がる"),
        ),
        (
            Consequence("出荷を認める", "認める(対象=出荷)"),
            Consequence("結果を公開する", "公開する(対象=結果)"),
        ),
    ),
    # 実務に就けるのは研修を終えた者である。会費や助成要件では就けない。
    Domain(
        "研修の修了",
        (
            Condition("研修", "が", "終わった", "研修修了()", "終わる"),
            Condition("試験", "が", "通った", "試験合格()", "通る"),
        ),
        (
            # v1 は 就く(相手=実務)。実務は人ではないので 相手 は誤り。
            Consequence("実務に就ける", "就く(方向=実務, 可能)"),
            Consequence("修了証を交付する", "交付する(対象=修了証)"),
        ),
    ),
    Domain(
        "会員資格",
        (
            Condition("会費", "が", "納められた", "会費納付()", "納める"),
            Condition("助成要件", "が", "満たされた", "助成要件充足()", "満たす"),
        ),
        (
            Consequence("施設を利用できる", "利用(対象=施設, 可能)"),
            Consequence("入館できる", "入館(可能)"),
        ),
    ),
    Domain(
        "受講資格の欠落",
        (
            Condition("健康診断", "が", "終わっていない", "健康診断未了()", "終わる"),
            Condition("期限", "が", "過ぎた", "期限超過()", "過ぎる"),
        ),
        (
            Consequence("受付を締め切る", "締め切る(対象=受付)"),
            Consequence("入館を断る", "断る(対象=入館)"),
        ),
    ),
    Domain(
        "資金の増加",
        (
            Condition("残高", "が", "増えた", "残高増加()", "増える"),
            Condition("債務", "が", "返された", "債務弁済()", "返す"),
            Condition("入金", "が", "確かめられた", "入金確認()", "確かめる"),
        ),
        (
            Consequence("発送手続に移る", "移る(方向=発送手続)"),
            Consequence("引き渡す", "引き渡す()"),
        ),
    ),
    Domain(
        "与信の悪化",
        (
            Condition("金利", "が", "上がった", "金利上昇()", "上がる"),
            # 「与信が限度を超えた」。主語と目的語が両方ある。
            Condition("与信", "が", "限度を超えた", "与信超過()", "超える"),
        ),
        (
            Consequence("借換を検討する", "検討する(対象=借換)"),
            Consequence("取引を止める", "止める(対象=取引)"),
        ),
    ),
    Domain(
        "需給の縮小",
        (
            Condition("需要", "が", "減った", "需要減少()", "減る"),
            Condition("価格", "が", "下がった", "価格低下()", "下がる"),
        ),
        (
            Consequence("減産に踏み切る", "踏み切る(方向=減産)"),
            Consequence("在庫を圧縮する", "圧縮する(対象=在庫)"),
        ),
    ),
    Domain(
        "設備の障害",
        (
            Condition("部品", "が", "遅れた", "部品遅延()", "遅れる"),
            Condition("停電", "が", "起きた", "停電発生()", "起きる"),
            Condition("回線", "が", "切れた", "回線断()", "切れる"),
        ),
        (
            Consequence("操業を停止する", "停止する(対象=操業)"),
            Consequence("復旧を優先する", "優先する(対象=復旧)"),
        ),
    ),
    Domain(
        "工程の完了",
        (
            Condition("翻訳", "が", "上がった", "翻訳完了()", "上がる"),
            Condition("採点", "が", "終わった", "採点完了()", "終わる"),
            Condition("検査", "が", "通った", "検査合格()", "通る"),
        ),
        (
            Consequence("組版に回す", "回す(方向=組版)"),
            Consequence("結果を公開する", "公開する(対象=結果)"),
        ),
    ),
    Domain(
        "納品の完了",
        (
            Condition("納品", "が", "終わった", "納品完了()", "終わる"),
            Condition("試運転", "が", "済んだ", "試運転完了()", "済む"),
        ),
        (
            Consequence("引き渡す", "引き渡す()"),
            Consequence("受取証を交付する", "交付する(対象=受取証)"),
        ),
    ),
    Domain(
        "返却",
        (
            Condition("展示", "が", "終わった", "展示終了()", "終わる"),
            Condition("蔵書", "が", "戻された", "蔵書返却()", "戻す"),
            Condition("鍵", "が", "返された", "鍵返却()", "返す"),
        ),
        (
            Consequence("什器を返却する", "返却する(対象=什器)"),
            Consequence("貸出を締め切る", "締め切る(対象=貸出)"),
        ),
    ),
    Domain(
        "座席の空き",
        (
            Condition("空席", "が", "出た", "空席発生()", "出る"),
            Condition("予約", "が", "入った", "予約受付()", "入る"),
        ),
        (
            Consequence("入館できる", "入館(可能)"),
            Consequence("案内を再開する", "再開する(対象=案内)"),
        ),
    ),
    Domain(
        "座席の逼迫",
        (
            Condition("定員", "が", "埋まった", "定員充足()", "埋まる"),
            # 「定員を超えた」。v1 の「定員が超えた」は非文だった。
            Condition("定員", "を", "超えた", "定員超過()", "超える"),
        ),
        (
            Consequence("受付を締め切る", "締め切る(対象=受付)"),
            Consequence("入館を断る", "断る(対象=入館)"),
        ),
    ),
    Domain(
        "不具合の判明",
        (
            Condition("苦情", "が", "寄せられた", "苦情受付()", "寄せる"),
            Condition("瑕疵", "が", "分かった", "瑕疵判明()", "分かる"),
            Condition("汚損", "が", "見つかった", "汚損発見()", "見つかる"),
        ),
        (
            Consequence("代替品を案内する", "案内する(対象=代替品)"),
            Consequence("出荷を止める", "止める(対象=出荷)"),
        ),
    ),
    Domain(
        "不正の判明",
        (
            Condition("虚偽", "が", "書かれた", "虚偽記載()", "書く"),
            Condition("利益", "が", "相反した", "利益相反()", "相反する"),
        ),
        (
            Consequence("報告する", "報告する()"),
            Consequence("取引を止める", "止める(対象=取引)"),
        ),
    ),
    # 重複投薬は取引の話ではない。処方の話なので束を分ける。
    Domain(
        "処方の異常",
        (
            Condition("重複投薬", "が", "見つかった", "重複投薬発見()", "見つかる"),
            Condition("用量", "が", "上限を超えた", "用量超過()", "超える"),
        ),
        (
            Consequence("疑義照会を行う", "行う(対象=疑義照会)"),
            Consequence("調剤を止める", "止める(対象=調剤)"),
        ),
    ),
    Domain(
        "処方の確認",
        (
            Condition("処方", "が", "確かめられた", "処方確認()", "確かめる"),
        ),
        (
            Consequence("引き渡す", "引き渡す()"),
            Consequence("手続を進める", "進める(対象=手続)"),
        ),
    ),
)

CONDITION_FORMS = ("ときは", "場合は", "なら", "たら")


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


# ── 言い換え ───────────────────────────────────────────────────────────
# v1 は「ときは」を置換し、無ければ「ということです」を付けるだけだった。
# 言い換えとして機能していなかったので、文全体を作り直す形にした。
#
# 変えてよいのは表層だけである。否定・様相・数量・固有名は触らない。


def _keigo(clause: str, consequence: str) -> str:
    return f"{clause}、{consequence}こととなっております。"


def _colloquial(clause: str, consequence: str) -> str:
    return f"{clause}{consequence}んだよね。"


def _business(clause: str, consequence: str) -> str:
    return f"{clause}、{consequence}形になります。"


def _split_join(clause: str, consequence: str) -> str:
    """条件を独立文に立ててから結論を続ける。

    「〜場合。」で切ると非文になる（「欠品が生じた場合。」は文でない）。
    「場合」を落として述語で止め、次の文で受け直す。
    """
    stem = clause[: -len("場合")] if clause.endswith("場合") else clause
    return f"{stem}とする。その場合は{consequence}。"


# この生成器に scramble は置かない。
#
# 「代替品を案内するのは、在庫が尽きた場合である」を語順違いのつもりで
# 入れたところ、独立 judge（gpt-5）に 23/23 全件落とされた。理由が正しい。
#
# この形は分裂文であり、焦点化された条件を**必要条件**として主張する。
# 原文「在庫が尽きたら代替品を案内する」は**十分条件**の規則である。
# 同じ命題ではない。
#
# CLAUDE.md §2.2 は語順の自由を「健全なデータ拡張」と書いているが、
# それは項の語順（「太郎が花子に本を渡した」/「花子に太郎が本を渡した」）
# の話である。**条件文の条件と結論は入れ替えられない。**
#
# 禁じるのは条件節と帰結節の反転だけであって、項の並べ替え一般ではない。
# 汎用生成器（v2/corpus/factory.py）では scramble を残し、
# 助詞で役割を保持した項の並べ替えに限る指示へ書き換えてある。
#
# ここで置かないのは、この生成器が作る文が
# 「条件節 + 帰結節」しか持たず、並べ替えられる項が条件節の中に
# ほとんど無いからである。安全に並べ替える余地が無い。
#
# 機械チェックは通ってしまう。内容語は全部残っており、変わったのは
# 構造だけだからである。だから独立 judge が要る。


PERSONAS = (
    ("keigo", _keigo),
    ("colloquial", _colloquial),
    ("business_casual", _business),
    ("split_join", _split_join),
)


def build_examples() -> list[tuple[str, str, str, str]]:
    """(原文, 言い換え, gold_jir, persona) を組み立てる。

    領域の中でだけ条件と結論を組む。領域をまたぐと
    「霜が降りたら奨学金を増額する」のような文になる。
    """
    out: list[tuple[str, str, str, str]] = []
    index = 0
    for domain in DOMAINS:
        for condition in domain.conditions:
            for consequence in domain.consequences:
                form = CONDITION_FORMS[index % len(CONDITION_FORMS)]
                clause = condition.clause(form)
                original = f"{clause}{consequence.text}。"
                gold = (
                    f"規則 R1: もし {condition.gold_atom} = 真 "
                    f"ならば {consequence.atom} = 真"
                )

                # 言い換えは条件節を「た形 + 場合」に揃えてから作る。
                # 標識ごとの活用差を言い換え側で作り分ける必要が無くなる。
                base = condition.clause("場合")
                persona_name, transform = PERSONAS[index % len(PERSONAS)]
                paraphrase = transform(base, consequence.text)

                out.append((original, paraphrase, gold, persona_name))
                index += 1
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


def self_check(records: list[CandidateRecord]) -> list[str]:
    """出す前に自分の生成物を検査する。

    v1 は非文を 2 件出し、独立 judge に指摘されるまで気付かなかった。
    生成器が自分で捕まえられるものは自分で捕まえる。
    """
    problems: list[str] = []
    for record in records:
        if not record.mechanical_checks.ok:
            problems.append(
                f"{record.candidate_id}: 機械チェック不合格 "
                f"{record.mechanical_checks.failures}"
            )
        if record.paraphrase == record.original:
            problems.append(f"{record.candidate_id}: 言い換えが原文と同一")
        # gold のアトムが空引数のとき、条件節に主語があるなら項を落としている
        if "()" in record.gold_jir and "測定値" in record.original:
            problems.append(f"{record.candidate_id}: 名詞化で項が落ちている疑い")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description="Thicken the training pool (synthetic)")
    ap.add_argument("--output", default="data/corpus/thickened.jsonl")
    args = ap.parse_args()

    rows = build_examples()
    records = [
        make_record(o, p, g, persona, i) for i, (o, p, g, persona) in enumerate(rows)
    ]

    problems = self_check(records)
    if problems:
        print("自己検査で問題が見つかりました。書き出しません:", file=sys.stderr)
        for problem in problems[:20]:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_jsonable(), ensure_ascii=False) + "\n")

    families = {r.ast_family_id for r in records}
    tiers: dict[str, int] = {}
    personas: dict[str, int] = {}
    for record in records:
        tier = decide_tier(record).tier.value
        tiers[tier] = tiers.get(tier, 0) + 1
        personas[record.persona] = personas.get(record.persona, 0) + 1

    print(f"生成            : {len(records)} 件")
    print(f"AST 族          : {len(families)}")
    print(f"領域            : {len(DOMAINS)}")
    print(f"persona         : {personas}")
    print(f"tier            : {tiers}")
    print(f"書き出し先      : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
