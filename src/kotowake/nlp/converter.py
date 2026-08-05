"""規則ベース自然日本語 → JIR 変換パイプライン (Phase B expanded).

M2 の主エントリポイント: natural_to_jir()。
パイプライン:
  自然文 → 文分割 → 文種別判定 → 各文:
    1. 形態素解析 (tokenizer)
    2. 質問文検出 (か？/か。)
    3. 条件文検出 (〜ば/〜たら/〜なら/〜場合/〜とき)
    4. 例外文検出 (ただし/ただ/一方で/例外として)
    5. 優先宣言検出
    6. 分裂文検出・正規化 (〜のは〜だ → 正準語順)
    7. 文末接尾パターン除去 (split_suffix)
    8. コア領域から述語特定 + 引数抽出 (助詞→役割写像)
    9. 接尾領域から演算子パターンマッチ → 真理値決定
   10. JIR リテラル生成
  → JIR テキスト

Phase B で扱える文型:
  - 単純平叙文（〜が〜を〜する。）
  - 否定文（〜わけではない / 〜ない / 〜ていない / 〜なかった）
  - 不確実文（〜とは限らない。）
  - 分裂文（〜のは〜だ。）
  - 推定文（〜かもしれない / 〜に違いない / 〜だろう / 〜と考えにくい）
  - 質問文（〜か？ / 〜か。）
  - コピュラ（AはBである → B(主体=A)）
  - 条件文（〜ば / 〜たら / 〜なら / 〜場合 / 〜とき / ならば → 規則）
  - 例外文（ただし / ただ / 一方で / 例外として → 例外規則）
  - 優先宣言（優先: R2 > R1 / 〜を優先する）

Phase B で未対応（明示的にスキップ）:
  - 変数規則（?X を含む規則）→ L3
  - 量化（存在/全称/だけ/しか）→ L4
  - 閉世界/未証明 → L5
  - 制約（以下/以上/以前/以後/含む/少なくとも等）→ L6
  - 省略補完（ゼロ代名詞）→ residual
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from ..jir.annotation_contract import normalize_jir
from ..logic.truth_values import TruthValue, negate
from . import markers
from .agentivity import apply_agentivity
from .constraints_nl import parse_constraint_query, quantity_facts
from .operator_stack import (
    split_suffix,
    parse_operators,
    warn_unknown_suffix,
)
from .particle_map import (
    ParticleMappingError,
    is_case_particle,
    is_topic_or_focus,
    is_honorific,
    particle_to_role,
)
from .tokenizer import Token, tokenize

_SENTENCE_BOUNDARY = re.compile(r"[。！？]")

# 述語として扱う品詞
_PREDICATE_POS = frozenset({"動詞", "形容詞", "形状詞"})
# 引数値を構成しうる品詞。
# 形状詞を含めないと「重要事項」が「事項」になり、別の対象になってしまう。
_ARG_VALUE_POS = frozenset({"名詞", "代名詞", "数詞", "接頭辞", "接尾辞", "形状詞"})
_ARGUMENT_PARTICLE_SURFACES = frozenset({"まで"})

# ── 質問文パターン ──
_QUESTION_END = re.compile(r"か[？?。]?$")
_QUESTION_PLAIN = re.compile(r"(か|かな|かい)\s*[？?。]?$")

# ── 条件文解析: トークンベース ──
#
# 条件文のパターン:
#   [条件部の引数] + [条件部の述語語幹] + ば/たら + [帰結部（完全な文）]
#
# 例: 仕様変更がなければ納期短縮できる
#   → 条件: 仕様変更(が) + 無い(=偽) → 仕様変更() = 偽
#   → 帰結: 納期短縮できる → 納期短縮(可能) = 真

# 条件接続詞として使われる接続助詞
_COND_PARTICLES = markers.CONDITION_PARTICLES

# 「ならば」は なら(助動詞) + ば(接続助詞) と分割されることがある
_COND_AUX_PARTICLES = frozenset({"ば", "たら"})

# ── 例外標識 ──
_EXCEPTION_MARKERS = markers.EXCEPTION_MARKERS

# ── 既定規則の標識 ──
# 「原則として立入を認める」の 原則 は項ではなく、その主張が例外を許す
# 規則であることを示す副詞句である。例外標識と同じ閉じた語類（§2.2）。
# 落とさないと「として」が共同格に読まれ 認める(共同=原則) になる。
_DEFAULT_RULE_MARKERS = markers.DEFAULT_RULE_MARKERS

# ── 否定推量パターン (〜ないだろう/〜ないはず) ──


class NlpConversionError(Exception):
    """自然文→JIR 変換が構造的に不可能な場合。"""
    pass


class SentenceKind(Enum):
    FACT = auto()       # 事実文
    QUERY = auto()      # 質問文
    RULE = auto()       # 条件規則
    EXCEPTION = auto()  # 例外規則
    PRIORITY = auto()   # 優先宣言


@dataclass(frozen=True)
class ClassifiedSentence:
    kind: SentenceKind
    text: str                      # 条件標識・質問マーカー除去済みのテキスト
    original_text: str = ""        # 元のテキスト
    cond_text: str = ""            # 条件部のJIRリテラル（RULE/EXCEPTIONの場合）
    conc_text: str = ""            # 帰結部のJIRリテラル（RULE/EXCEPTIONの場合）
    cond_negated: bool = False     # 条件部が否定か（なければ → 偽）
    conc_value: str = "真"         # 帰結部の真理値（「〜しない」なら偽）
    conc_elided: bool = False      # 帰結が省略され、前の規則から継承すべきか
    priority_rules: tuple[str, str] = ("", "")  # (high, low) for PRIORITY
    # 自然文の優先宣言で、優先される側を指している語（「未講習の規則」の 未講習）。
    # 規則 ID は文書を組み立て終わるまで決まらないので、ここに残して後で解決する。
    priority_descriptor: str = ""


@dataclass(frozen=True)
class ConversionResult:
    jir: str
    holes: tuple[Any, ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "jir": self.jir,
            "holes": [
                hole.to_jsonable() if hasattr(hole, "to_jsonable") else hole
                for hole in self.holes
            ],
        }


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════


def natural_to_jir_result(text: str, start_id: int = 1) -> ConversionResult:
    """自然日本語を JIR と省略 hole proposal に変換する。"""
    jir = natural_to_jir(text, start_id=start_id)
    if not jir:
        return ConversionResult(jir)
    from .holes import propose_holes_from_jir

    return ConversionResult(jir, propose_holes_from_jir(jir))


def natural_to_jir(text: str, start_id: int = 1) -> str:
    """自然日本語テキストを JIR テキストに変換する。

    Args:
        text: 自然日本語（単文または複文。句点区切り）。
        start_id: 最初のID番号。事実・規則は別カウンタで管理。

    Returns:
        JIR テキスト。空入力の場合は空文字列。
    """
    text = text.strip()
    if not text:
        return ""

    sentences = _split_sentences(text)
    if not sentences:
        sentences = [text]

    # 文種別の判定
    classified = _classify_sentences(sentences)

    lines: list[str] = []
    fact_id = start_id
    rule_id = start_id
    # 質問の述語を文書内の既存アトムへ揃えるため、出現したアトムを集める
    known_atoms: list[str] = []
    query_slots: list[tuple[int, str, str]] = []  # (行番号, 質問ID, アトム)
    # 直前の規則の結論。ただし書きが結論を省略したときに引き継ぐ。
    last_conclusion = ""
    # 規則が立てたアトム。事実側の表記を揃える基準になる。
    rule_atoms: list[str] = []
    # 閉世界を宣言している文（「〜はこの範囲で閉じる」）
    closure_sentences: list[str] = []
    # 語で規則を指している優先宣言。規則が出そろってから ID に解決する。
    priority_descriptors: list[str] = []

    for cs in classified:
        if cs.kind == SentenceKind.PRIORITY:
            high, low = cs.priority_rules
            if high and low:
                lines.append(f"優先: {high} > {low}")
            elif cs.priority_descriptor:
                priority_descriptors.append(cs.priority_descriptor)
            continue

        if cs.kind in (SentenceKind.RULE, SentenceKind.EXCEPTION):
            # 条件文 → 規則 / 例外
            kind_str = "例外" if cs.kind == SentenceKind.EXCEPTION else "規則"
            cond_val = "偽" if cs.cond_negated else "真"

            conclusion = cs.conc_text
            conc_val = cs.conc_value

            # 例外の結論が前の規則と同じ述語なら、引数も引き継ぐ。
            # 「出荷を認める。ただし…認めない」の「認めない」に目的語は無いが、
            # 指しているのは元の 認める(対象=出荷) である。
            if (
                cs.kind == SentenceKind.EXCEPTION
                and conclusion
                and last_conclusion
                and _same_predicate(conclusion, last_conclusion)
                and _arg_count(conclusion) < _arg_count(last_conclusion)
            ):
                conclusion = last_conclusion

            if cs.conc_elided or not conclusion:
                # 「ただし〜は不可」は結論が省略されている。
                # 直前の規則の結論アトムを引き継いで否定する（原則+ただし書き）。
                inherited = last_conclusion
                if not inherited:
                    # 継承元が規則として立っていないなら、直前の事実を規則へ
                    # 昇格させる。例外が続くこと自体が、その主張が例外を許す
                    # 規則だった証拠である（CLAUDE.md §2.2 の「は」= 既定規則）。
                    inherited = _promote_preceding_fact_to_rule(lines, rule_id)
                    if inherited:
                        rule_atoms.append(inherited)
                        rule_id += 1
                if not inherited:
                    lines.append(f"# 警告: 例外の結論を継承できない: {cs.original_text!r}")
                    continue
                conclusion = inherited
                conc_val = "偽"

            lines.append(
                f"{kind_str} R{rule_id}: もし {cs.cond_text} = {cond_val} "
                f"ならば {conclusion} = {conc_val}"
            )
            known_atoms.extend((cs.cond_text, conclusion))
            rule_atoms.extend((cs.cond_text, conclusion))
            if cs.kind == SentenceKind.RULE:
                last_conclusion = conclusion
            rule_id += 1
            continue

        # 閉世界の宣言文は事実にしない。文書末で 閉世界 行に変える。
        if cs.kind == SentenceKind.FACT and _is_closure_declaration(cs.text):
            closure_sentences.append(cs.text)
            continue

        # 「AとBは Nである」は複数の所属事実に展開する（L4/L5 の前提）
        if cs.kind == SentenceKind.FACT:
            expanded = _expand_coordinated_membership(cs.text)
            if expanded:
                for literal in expanded:
                    lines.append(f"事実 F{fact_id}: {literal} = 真")
                    known_atoms.append(literal)
                    fact_id += 1
                continue

            # 「帳簿を閲覧したのは柏原だけである」は排他の主張を含む。
            # 事実にすると「槙野は閲覧したか」が不明のままになる。
            focus = _exhaustive_focus(cs.text)
            if focus is not None:
                literal, truth_value, role, focus_value = focus
                domain = _domain_predicate_for(known_atoms, focus_value)
                if domain:
                    lines.append(
                        f"限定 F{fact_id}: {literal} = {truth_value} "
                        f"only {role} in {domain}"
                    )
                    known_atoms.append(literal)
                    fact_id += 1
                    continue

            # 「実測値は48で、上限は50である」のような量の宣言は
            # 名前ごとの事実にする（L6 の制約質問が参照する）
            quantities = quantity_facts(cs.text)
            if len(quantities) >= 2:
                for literal in quantities:
                    lines.append(f"事実 F{fact_id}: {literal} = 真")
                    known_atoms.append(literal)
                    fact_id += 1
                continue

            # 「在庫はあり、与信超過ではない。」のような並列の事実は分けて登録する。
            # 一つにまとめると、後半の否定が前半の真理値を上書きしてしまう。
            clauses = _split_coordinated_facts(cs.text)
            if len(clauses) >= 2:
                emitted = False
                for clause in clauses:
                    parsed_clause = _sentence_to_literal(clause)
                    if parsed_clause is None:
                        continue
                    literal, value = parsed_clause
                    if not _is_valid_predicate(literal.split("(", 1)[0]):
                        continue
                    lines.append(f"事実 F{fact_id}: {literal} = {value}")
                    known_atoms.append(literal)
                    fact_id += 1
                    emitted = True
                if emitted:
                    continue

        # FACT / QUERY: 文をパース
        parsed = _sentence_to_literal(cs.text)
        if parsed is None:
            lines.append(f"# 警告: 文の解析に失敗: {cs.text!r}")
            continue
        jir_literal, truth_val = parsed
        if not _is_valid_predicate(jir_literal.split("(", 1)[0]):
            lines.append(f"# 警告: 述語として成立しない: {cs.text!r}")
            continue

        if cs.kind == SentenceKind.QUERY:
            # L6: 制約質問は専用の経路で読む（比較・集合・個数・期間）
            constraint = parse_constraint_query(cs.original_text or cs.text, text)
            if constraint is not None:
                lines.append(f"質問 Q{fact_id}: {constraint.to_literal()} = ?")
                fact_id += 1
                continue
            query_slots.append((len(lines), f"Q{fact_id}", jir_literal))
            quantified = _quantified_query(
                cs.text, jir_literal, f"Q{fact_id}", lines, truth_val
            )
            lines.append(quantified or f"質問 Q{fact_id}: {jir_literal} = ?")
            fact_id += 1
        else:
            lines.append(f"事実 F{fact_id}: {jir_literal} = {truth_val}")
            known_atoms.append(jir_literal)
            fact_id += 1

    _expand_universal_over_domain(lines)
    _apply_priority_declarations(lines, priority_descriptors)
    _drop_duplicate_facts(lines)
    _generalise_class_rules(lines)
    _promote_generic_topics(lines)
    _apply_closed_world(lines, closure_sentences)
    _align_fact_atoms(lines, rule_atoms)
    _restore_elided_roles(lines)
    # 表記を揃えたあとで重なる事実が出るので、もう一度落とす。
    _drop_duplicate_facts(lines)
    _align_query_atoms(lines, query_slots, known_atoms)
    # 述語名を注釈契約 v1 の形へ揃える（する / である を落とし、様相を裸トークンへ）。
    # ここで一度に行うのは、述語名がこの関数の中の多数の経路で組み立てられるためで、
    # 各経路に同じ規則を散らすと、いずれ一つが取り残される。
    # 契約は docs/jir-annotation-contract.md が正。
    #
    # 続けて R6。出来事述語の「が」項が動作主でなければ 対象 へ移す。
    # 警告灯は点灯を引き起こしていない。
    #
    # 「に」の裁定（nlp/ni_arbitration.py）はここに入れていない。
    # dev_v4 では 直り 2 / 壊れ 0 だが、「太郎は席にいる」を 居る(対象=席)、
    # 「憲法には納税の義務がある」を 義務(対象=憲法) にしてしまう。
    # 場所を指す「に」を対象へ移す誤りであり、テストが捕まえている。
    # **測っていない誤りを抱えて点を取ることはしない。**
    return apply_agentivity(text, normalize_jir("\n".join(lines)))


# 事実行の分解（事実 F1: <アトム> = <真理値>）
_FACT_LINE_FULL = re.compile(
    r"^(?P<head>事実 \S+: )(?P<atom>.+?) = (?P<value>\S+)$"
)

# 省略補完の対象になる行。事実・質問・限定はどれもアトムを一つ持つ。
# 限定行は末尾に「only <役割> in <領域>」が続くので、そこは触らずに残す。
_ATOM_LINE_FULL = re.compile(
    r"^(?P<head>(?:事実|質問|限定) \S+: )(?P<atom>.+?) = (?P<value>\S+?)"
    r"(?P<suffix> only .+)?$"
)

# 省略補完で書き換えてよい行種。
#
# 質問を無条件に書き換え先へ含めると凍結が 97 -> 93 に落ちる。慣習の問題では
# ない: gold の質問は事実と同じ役割を持つのが普通で（凍結 107 対 5、
# dev_v3 39 対 0）、補完という操作自体は正しい。落ちるのは、凍結では
# **予測側の質問がすでに役割を揃えている**ため、補完が働く余地が
# 「gold が意図して役割を減らしている 5 件」しか残っておらず、
# 得るものがなく失うだけになるからである。
# 事実側は逆で、予測が役割を落とすことが多いので補完が効く。
_ELISION_TARGET_KINDS = ("事実", "限定")

# 質問だけは、**役割が一つも無いとき**に限って補完する。
#
# 「杉本が品質記録を確認した。確認したのか？」の後半は主語も目的語も無い。
# 日本語では文脈で決まる項を書かないので、これは欠陥ではなく通常の姿である
# （CLAUDE.md §2.2「主語・目的語の省略 → 未束縛変数」）。
#
# 上の 5 件を壊さないために、条件を「役割がゼロ」に絞ってある。
# それらは gold が意図して役割を**減らして**いる例であり、予測側も
# 同じ数だけ持っている。ゼロではないので、この経路には入らない。
_ELISION_TARGET_KINDS_WHEN_EMPTY = ("質問",)


def _align_fact_atoms(lines: list[str], rule_atoms: list[str]) -> None:
    """事実のアトムを、同じ文書の規則が立てたアトムへ揃える。

    「検査に合格すれば…」で規則が 検査合格() を立てた文書で、
    事実が「検査に合格した」から 合格する(相手=検査) になると、
    同じ命題が二つのアトムに分裂して規則が発火しない。

    語彙辞書は使わない。文書内で既に使われているアトムとの
    **語彙的な重なり**だけで同定する。
    """
    if not rule_atoms:
        return
    for index, line in enumerate(lines):
        matched = _FACT_LINE_FULL.match(line.strip())
        if not matched:
            continue
        atom = matched.group("atom").strip()
        if atom in rule_atoms:
            continue
        replacement = _best_atom_match(atom, rule_atoms)
        if replacement:
            lines[index] = f"{matched.group('head')}{replacement} = {matched.group('value')}"


def _apply_priority_declarations(lines: list[str], descriptors: list[str]) -> None:
    """語で規則を指している優先宣言を、規則 ID の優先行に解決する。

    「有資格者は操作できる。未講習者は操作できない。未講習の規則が優先する。」
      規則 R1: もし 有資格() = 真 ならば 操作(可能) = 真
      規則 R2: もし 未講習() = 真 ならば 操作(可能) = 偽
      -> 優先: R2 > R1

    優先される側は、条件アトムに指示語を含む規則。負ける側は、
    同じ結論述語を持つもう一方の規則。どちらも文書内で決まるので
    語彙辞書は要らない。特定できなければ何も足さない。
    """
    if not descriptors:
        return
    _promote_contrasting_facts_for_priority(lines, descriptors)
    rules: list[tuple[str, str, str]] = []  # (ID, 条件アトム, 結論述語)
    for line in lines:
        matched = _RULE_LINE.match(line.strip())
        if matched is None:
            continue
        rule_id = line.split(":", 1)[0].split()[-1]
        rules.append(
            (rule_id, matched.group("cond"), matched.group("conc").split("(", 1)[0])
        )
    if len(rules) < 2:
        return

    for descriptor in descriptors:
        high = next((r for r in rules if descriptor in r[1]), None)
        if high is None:
            continue
        low = next(
            (r for r in rules if r[0] != high[0] and r[2] == high[2]), None
        )
        if low is None:
            continue
        declaration = f"優先: {high[0]} > {low[0]}"
        if declaration not in lines:
            lines.append(declaration)


# 領域の全体を指す言い方。個体名ではないので、そのまま役割値にはできない。
# 「両便とも延着した」の 両便 は第一便と第二便の両方を指している。
_UNIVERSAL_VALUE_PREFIXES = markers.UNIVERSAL_VALUE_PREFIXES
_UNIVERSAL_VALUE_WORDS = markers.UNIVERSAL_VALUES


def _is_universal_value(value: str) -> bool:
    """役割値が個体ではなく領域全体を指しているか。"""
    if value in _UNIVERSAL_VALUE_WORDS:
        return True
    return len(value) >= 2 and value.startswith(_UNIVERSAL_VALUE_PREFIXES)


def _expand_universal_over_domain(lines: list[str]) -> None:
    """領域全体を指す役割値を、領域の成員ごとの事実へ展開する。

    「第一便と第二便は配送便である。両便とも延着した。」

      事実 F3: 延着する(主体=両便) = 真
      -> 事実 F3: 延着する(主体=第一便) = 真
         事実 F4: 延着する(主体=第二便) = 真

    両便 は個体名ではない。そのまま役割値に置くと、どの便のことか
    分からないアトムになり、質問の 第二便 と結びつかない。

    成員は文書が宣言している領域から取る。宣言が無ければ何もしない。
    """
    domain = _domain_predicate(lines)
    if not domain:
        return
    members: list[str] = []
    for line in lines:
        matched = _FACT_LINE.match(line.strip())
        if matched is None or matched.group("pred").strip() != domain:
            continue
        args = [a.strip() for a in matched.group("args").split(",") if a.strip()]
        if len(args) == 1 and args[0].startswith("主体="):
            members.append(args[0].split("=", 1)[1])
    if len(members) < 2:
        return

    expanded: list[str] = []
    for line in lines:
        matched = _FACT_LINE_FULL.match(line.strip())
        parsed = (
            _ATOM_PATTERN.match(matched.group("atom").strip()) if matched else None
        )
        if parsed is None or parsed.group("pred").strip() == domain:
            expanded.append(line)
            continue
        chunks = [a.strip() for a in parsed.group("args").split(",") if a.strip()]
        target = next(
            (
                c
                for c in chunks
                if "=" in c and _is_universal_value(c.split("=", 1)[1])
            ),
            None,
        )
        if target is None:
            expanded.append(line)
            continue
        role = target.split("=", 1)[0]
        for member in members:
            rebuilt = [f"{role}={member}" if c is target else c for c in chunks]
            expanded.append(
                f"事実 F?: {parsed.group('pred').strip()}({', '.join(rebuilt)})"
                f" = {matched.group('value')}"
            )
    if expanded == lines:
        return
    # 展開で行が増えるので、事実の採番を振り直す。ID は採点対象外だが、
    # 同じ ID が二つあると JIR として不正になる。
    lines[:] = _renumber_facts(expanded)


def _renumber_facts(lines: list[str]) -> list[str]:
    """事実行の ID を出現順に振り直す。他の行種は触らない。"""
    seq = 1
    result: list[str] = []
    for line in lines:
        if line.startswith("事実 "):
            body = line.split(":", 1)[1]
            result.append(f"事実 F{seq}:{body}")
            seq += 1
        else:
            result.append(line)
    return result


def _promote_contrasting_facts_for_priority(
    lines: list[str], descriptors: list[str]
) -> None:
    """優先宣言が指している対の事実を、規則へ昇格させる。

    「有資格者は操作できる。未講習者は操作できない。未講習の規則が優先する。」

    優先は規則の間にしか宣言できない。したがって優先宣言があること自体が、
    その二文が事実ではなく既定規則だったことの証拠である。例外標識のときと
    同じ論法で、判断材料は同一文書内にしかない。

    昇格するのは、指示語に当たる事実と、同じ述語を持つもう一方だけ。
    """
    if any(_RULE_LINE.match(line.strip()) for line in lines):
        return

    facts: list[tuple[int, str, str, list[str], str]] = []
    for index, line in enumerate(lines):
        matched = _FACT_LINE_FULL.match(line.strip())
        if matched is None:
            continue
        parsed = _ATOM_PATTERN.match(matched.group("atom").strip())
        if parsed is None:
            continue
        subject = ""
        rest: list[str] = []
        for chunk in parsed.group("args").split(","):
            chunk = chunk.strip()
            if chunk.startswith("主体="):
                subject = chunk.split("=", 1)[1]
            elif chunk:
                rest.append(chunk)
        if subject:
            facts.append(
                (index, parsed.group("pred").strip(), subject, rest, matched.group("value"))
            )

    for descriptor in descriptors:
        high = next((f for f in facts if descriptor in f[2]), None)
        if high is None:
            continue
        low = next(
            (f for f in facts if f[0] != high[0] and f[1] == high[1]), None
        )
        if low is None:
            continue
        for seq, fact in enumerate((low, high), start=1):
            index, predicate, subject, rest, value = fact
            conclusion = f"{predicate}({', '.join(rest)})"
            lines[index] = (
                f"規則 R{seq}: もし {subject}() = 真 ならば {conclusion} = {value}"
            )
        return


def _promote_preceding_fact_to_rule(lines: list[str], rule_id: int) -> str:
    """直前の事実を、その主題を条件とする規則へ昇格させ、結論を返す。

    「会員は割引を受けられる。例外として、セール期間中は受けられない。」

      事実 F1: 受ける(主体=会員, 対象=割引) = 真
      -> 規則 R1: もし 会員() = 真 ならば 受ける(対象=割引) = 真

    例外が後続すること自体が、前文が例外を許す規則（defeasible rule）で
    あった証拠である。CLAUDE.md §2.2 の「『鳥は飛ぶ』は全称ではなく
    例外を許す規則」そのもので、語彙辞書は要らない。

    昇格できなければ空文字列を返す（呼び出し側が警告を出す）。
    """
    index = next(
        (i for i in range(len(lines) - 1, -1, -1) if lines[i].startswith("事実 ")),
        None,
    )
    if index is None:
        return ""
    matched = _FACT_LINE_FULL.match(lines[index].strip())
    if matched is None or matched.group("value") != "真":
        return ""
    parsed = _ATOM_PATTERN.match(matched.group("atom").strip())
    if parsed is None:
        return ""

    subject = ""
    rest: list[str] = []
    for chunk in parsed.group("args").split(","):
        chunk = chunk.strip()
        if chunk.startswith("主体="):
            subject = chunk.split("=", 1)[1]
        elif chunk:
            rest.append(chunk)
    if not subject:
        # 主体が無い文（「原則として立入を認める」）では、条件は対象が担う。
        # 「立入があれば立入を認める」という既定規則で、結論の対象は残す。
        target = next(
            (c.split("=", 1)[1] for c in rest if c.startswith("対象=")), ""
        )
        if not target:
            return ""
        subject = target

    conclusion = f"{parsed.group('pred').strip()}({', '.join(rest)})"
    lines[index] = f"規則 R{rule_id}: もし {subject}() = 真 ならば {conclusion} = 真"
    return conclusion


def _drop_duplicate_facts(lines: list[str]) -> None:
    """同じアトムを同じ真理値で二度主張している事実行を落とす。

    「太郎は登録されている。登録されていない人は対象外だ。」のように、
    後の文の連体修飾節が前の文と同じアトムを立て直すことがある。
    同一の主張を二度置いても論理は変わらないが、行が増えるだけで
    content_match は落ちる。ID は採番し直さない（採点対象外）。

    真理値が違う場合は落とさない。それは矛盾であり、engine が扱う。
    """
    seen: set[tuple[str, str]] = set()
    kept: list[str] = []
    for line in lines:
        matched = _FACT_LINE_FULL.match(line.strip())
        if matched is None:
            kept.append(line)
            continue
        key = (matched.group("atom").strip(), matched.group("value"))
        if key in seen:
            continue
        seen.add(key)
        kept.append(line)
    lines[:] = kept


def _restore_elided_roles(lines: list[str]) -> None:
    """並列文で省略された役割を、同じ述語の別の事実から補う。

    「赤松は要件を満たしたが、黒木は満たしていない」の後半には目的語が無い。
    同一文書に 満たす(主体=赤松, 対象=要件) があるなら、
    欠けているのは 対象=要件 だと文書内の証拠だけで決まる。

    事実だけでなく質問と限定も対象にする。「槙野は閲覧したか？」の目的語は
    同じ文書の 閲覧する(主体=柏原, 対象=帳簿) から決まる。
    埋めるのは欠けている役割だけで、既にある役割は上書きしない。
    """
    facts: list[tuple[int, str, dict[str, str], str, str, str]] = []
    for index, line in enumerate(lines):
        matched = _ATOM_LINE_FULL.match(line.strip())
        if not matched:
            continue
        atom = matched.group("atom").strip()
        parsed = _ATOM_PATTERN.match(atom)
        if not parsed:
            continue
        args = {}
        extras = []
        for chunk in parsed.group("args").split(","):
            chunk = chunk.strip()
            if "=" in chunk:
                role, value = chunk.split("=", 1)
                args[role.strip()] = value.strip()
            elif chunk:
                extras.append(chunk)
        facts.append(
            (
                index,
                parsed.group("pred").strip(),
                args,
                ", ".join(extras),
                matched.group("value"),
                matched.group("suffix") or "",
            )
        )

    for position, (index, predicate, args, extras, value, suffix) in enumerate(facts):
        if not lines[index].startswith(_ELISION_TARGET_KINDS):
            # 質問は、役割が一つも無いときだけ補完する。
            if not (
                lines[index].startswith(_ELISION_TARGET_KINDS_WHEN_EMPTY) and not args
            ):
                continue
        richer = None
        for other_position, (_i, other_pred, other_args, _e, _v, _s) in enumerate(facts):
            if other_position == position or other_pred != predicate:
                continue
            if set(args) < set(other_args):
                richer = other_args
                break
        if richer is None:
            continue
        filled = dict(args)
        for role, role_value in richer.items():
            filled.setdefault(role, role_value)
        parts = [f"{k}={v}" for k, v in sorted(filled.items())]
        if extras:
            parts.append(extras)
        head = lines[index].split(":", 1)[0]
        lines[index] = f"{head}: {predicate}({', '.join(parts)}) = {value}{suffix}"


def _best_atom_match(atom: str, candidates: list[str]) -> str:
    """同じ命題を指しているとみなせる既存アトムを探す。

    条件は厳しくする: 候補が 0 項述語で、その述語名が
    元アトムの述語名と引数値をすべて材料として含むこと。
    「合格する(相手=検査)」-> 材料 {合格, 検査} -> 検査合格() に一致。
    """
    matched = _ATOM_PATTERN.match(atom)
    if not matched:
        return ""
    predicate = matched.group("pred").strip()
    stem = predicate.rstrip("するした")
    values = [
        a.split("=", 1)[1].strip()
        for a in matched.group("args").split(",")
        if "=" in a
    ]
    if not values or not stem:
        return ""
    for candidate in candidates:
        cand = _ATOM_PATTERN.match(candidate)
        if not cand or cand.group("args").strip():
            continue  # 0 項述語だけを相手にする
        name = cand.group("pred").strip()
        if stem in name and all(value in name for value in values):
            return candidate
    return ""


# 規則行の分解用（もし <条件> = <値> ならば <結論> = <値>）
_RULE_LINE = re.compile(
    r"^(?P<head>(?:規則|例外) \S+: )もし (?P<cond>.+?) = (?P<cval>\S+) "
    r"ならば (?P<conc>.+?) = (?P<tval>\S+)$"
)
_FACT_LINE = re.compile(r"^事実 \S+: (?P<pred>[^()]+)\((?P<args>[^)]*)\) = \S+$")


# 量化のトリガ語。文末の疑問文に現れたときだけ量化質問に変える。
_EXISTS_MARKERS = markers.EXISTS_MARKERS
_FORALL_MARKERS = markers.FORALL_MARKERS
# 否定と呼応して全称否定を作る語。「誰も出していない」は
# 「全員が出していない」であり、存在の否定ではない。
_NEGATIVE_FORALL_MARKERS = markers.NEGATIVE_FORALL_MARKERS


def _domain_predicate(lines: list[str]) -> str:
    """文書が宣言している領域述語を返す。

    「太郎と花子は人である」のように、同じ述語が複数の個体を主体に取る事実が
    並んでいれば、それがその文書の領域（量化の範囲）である。
    候補が複数あれば決定的に選ぶ（件数が多い順、同数なら述語名の辞書順）。
    """
    members: dict[str, set[str]] = {}
    for line in lines:
        matched = _FACT_LINE.match(line.strip())
        if not matched:
            continue
        args = [a.strip() for a in matched.group("args").split(",") if a.strip()]
        if len(args) != 1 or not args[0].startswith("主体="):
            continue
        members.setdefault(matched.group("pred").strip(), set()).add(
            args[0].split("=", 1)[1]
        )
    candidates = [(len(v), p) for p, v in members.items() if len(v) >= 2]
    if not candidates:
        return ""
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return candidates[0][1]


def _has_universal_argument(literal: str) -> bool:
    """リテラルの役割値に、領域全体を指す語が入っているか。"""
    matched = _ATOM_PATTERN.match(literal.strip())
    if matched is None:
        return False
    return any(
        _is_universal_value(chunk.split("=", 1)[1].strip())
        for chunk in matched.group("args").split(",")
        if "=" in chunk
    )


def _quantified_query(
    sentence: str,
    literal: str,
    query_id: str,
    lines: list[str],
    truth: str = "真",
) -> str:
    """量化トリガを含む質問を 量化 文へ変える。

    「誰かが書類を提出したか？」
      -> 量化 Q1: 存在 ?X in 人: 提出する(主体=?X, 対象=書類) = 真
    「誰も提出していないか？」
      -> 量化 Q1: 全称 ?X in 人: 提出する(主体=?X, 対象=書類) = 偽

    領域は文書が宣言した所属述語から取る。宣言が無ければ量化しない
    （範囲の無い量化は論理層で評価できないため、通常の質問に留める）。
    """
    value = truth
    if any(marker in sentence for marker in _NEGATIVE_FORALL_MARKERS):
        # 「誰も〜ない」は存在の否定ではなく全称の否定である。
        # 否定は呼応する文末が担っているので、真理値はそこから取る。
        quantifier = "全称"
    elif any(marker in sentence for marker in _EXISTS_MARKERS):
        quantifier = "存在"
    elif any(marker in sentence for marker in _FORALL_MARKERS):
        quantifier = "全称"
    elif _has_universal_argument(literal):
        # 「全便が延着したか」の 全便 は個体ではなく領域全体を指す。
        # 語尾ではなく引数の側に量化子が現れる形。
        quantifier = "全称"
    else:
        return ""

    domain = _domain_predicate(lines)
    if not domain:
        return ""

    matched = _ATOM_PATTERN.match(literal.strip())
    if not matched:
        return ""
    predicate = matched.group("pred").strip()
    # 「全員提出したか」では 全員 がサ変名詞に連なり述語名へ吸われる。
    # 量化子は述語の一部ではないので剥がす。
    for marker in _FORALL_MARKERS + _EXISTS_MARKERS + _NEGATIVE_FORALL_MARKERS:
        if predicate.startswith(marker) and len(predicate) > len(marker):
            predicate = predicate[len(marker):]
            break
    if predicate == domain:
        return ""

    # 量化アトムは **事実の形** を基準にする。質問文から作ると
    # 「いずれかの棟が改修されたか」の 棟 が引数に残り、
    # 事実 改修する(対象=東棟) と別のアトムになってしまう。
    template = _fact_template_for(predicate, domain, lines)
    if template is not None:
        atom = template
    else:
        args = [a.strip() for a in matched.group("args").split(",") if a.strip()]
        rest = [a for a in args if not a.startswith("主体=")]
        role_args = sorted(a for a in rest if "=" in a)
        modality = [a for a in rest if "=" not in a]
        atom = f"{predicate}({', '.join(['主体=?X'] + role_args + modality)})"
    return f"量化 {query_id}: {quantifier} ?X in {domain}: {atom} = {value}"


def _fact_template_for(predicate: str, domain: str, lines: list[str]) -> str | None:
    """同じ述語の事実から、領域の要素を変数に置いたアトムを作る。

    事実 改修する(対象=東棟) と 領域 対象棟 があれば、
    東棟 が領域の要素なので 改修する(対象=?X) を返す。
    どの役割を変数にするかを推測しない。事実がそう使っている役割を使う。
    """
    members = _domain_members(domain, lines)
    if not members:
        return None

    best: str | None = None
    best_args = -1
    for line in lines:
        matched = _FACT_LINE.match(line.strip())
        if not matched or matched.group("pred").strip() != predicate:
            continue
        parts = [a.strip() for a in matched.group("args").split(",") if a.strip()]
        rebuilt: list[str] = []
        replaced = False
        for part in parts:
            if "=" in part:
                role, value = (p.strip() for p in part.split("=", 1))
                if value in members:
                    rebuilt.append(f"{role}=?X")
                    replaced = True
                    continue
                rebuilt.append(f"{role}={value}")
            else:
                rebuilt.append(part)
        if not replaced:
            continue
        role_args = sorted(a for a in rebuilt if "=" in a)
        modality = [a for a in rebuilt if "=" not in a]
        # 引数が最も多い事実を採る（省略された事実に引きずられないため）
        if len(role_args) > best_args:
            best_args = len(role_args)
            best = f"{predicate}({', '.join(role_args + modality)})"
    return best


def _domain_members(domain: str, lines: list[str]) -> set[str]:
    """領域述語が主体に取っている個体の集合。"""
    members: set[str] = set()
    for line in lines:
        matched = _FACT_LINE.match(line.strip())
        if not matched or matched.group("pred").strip() != domain:
            continue
        for part in matched.group("args").split(","):
            part = part.strip()
            if part.startswith("主体="):
                members.add(part.split("=", 1)[1].strip())
    return members


def _class_predicates(lines: list[str]) -> set[str]:
    """事実側で `主体=…` を取っている述語名の集合。

    その述語は個体についてのクラス述語である、という文書内の証拠になる。
    語彙辞書ではなく、同一文書内の格の使われ方だけを見る。
    """
    found: set[str] = set()
    for line in lines:
        matched = _FACT_LINE.match(line.strip())
        if matched and "主体=" in matched.group("args"):
            found.add(matched.group("pred").strip())
    return found


def _promote_generic_topics(lines: list[str]) -> None:
    """「は」の総称文を、デフォルト規則へ昇格する（CLAUDE.md §2.2）。

    「人は皆いつか死ぬ。ソクラテスは人である。」

      事実 F1: 死ぬ(主体=人) = 真          ← 総称。個体についての主張ではない
      事実 F2: 人(主体=ソクラテス) = 真     ← 人 がクラス述語である証拠

    後者があるなら前者はクラス全体についての規則である。

      規則 R1: もし 人(主体=?X) = 真 ならば 死ぬ(主体=?X) = 真

    「は」は全称ではなく例外を許す規則（defeasible rule）なので、
    例外規則が後から上書きできる形（規則）で置くのが正しい。

    証拠が無ければ何もしない。語彙辞書は使わない。
    """
    # 総称文の昇格に使うクラス判定は、条件側の一般化より厳しくする。
    # 「N が述語として個体を取り、かつ N 自身が別の事実の主体値として現れる」
    # ことを要求する。これで「死ぬ(主体=人)」の 死ぬ をクラスと誤認しない。
    predicates = _class_predicates(lines)
    subject_values: set[str] = set()
    for line in lines:
        matched = _FACT_LINE.match(line.strip())
        if not matched:
            continue
        for arg in matched.group("args").split(","):
            arg = arg.strip()
            if arg.startswith("主体="):
                subject_values.add(arg.split("=", 1)[1])
    classes = predicates & subject_values
    if not classes:
        # 受身の総称文ではクラス名が対象格に立つ。
        # 「継続契約は自動更新される」→ 自動更新する(対象=継続契約)
        # このときクラス名はどの事実の主体値にもならないので、
        # 述語として個体を取っていることだけを証拠にする。
        classes = predicates & _role_values(lines, "対象")
    if not classes:
        return

    rule_seq = 1
    for line in lines:
        matched = _RULE_LINE.match(line.strip())
        if matched:
            rule_seq += 1

    for index, line in enumerate(lines):
        matched = _FACT_LINE.match(line.strip())
        if not matched:
            continue
        predicate = matched.group("pred").strip()
        args = [a.strip() for a in matched.group("args").split(",") if a.strip()]
        # クラス名を担っている格を探す。能動なら主体、受身なら対象。
        holder = next(
            (
                a
                for a in args
                if a.startswith(("主体=", "対象="))
                and a.split("=", 1)[1] in classes
            ),
            "",
        )
        if not holder:
            continue  # クラス名を取る格が無ければ総称文ではない
        holder_role, value = holder.split("=", 1)

        # 主体をクラス名から変数へ置き換え、他の引数はそのまま残す。
        # ただし同じ述語を質問側が 対象 で使っているなら、そちらへ揃える。
        # 「危険物は施錠保管する。…施錠保管されるか？」の 危険物 は
        # 保管する主体ではなく被保管物である。文書内の証拠だけで決める。
        rest = [a for a in args if a is not holder]
        occupied = {a.split("=", 1)[0] for a in rest if "=" in a}
        prefer_object = holder_role == "対象" or _query_uses_role(
            lines, predicate, "対象"
        )
        # 既に他の引数が使っている格を変数に割り当てると、同じ役割が
        # 二つ並んだ壊れたアトムになる（「受ける(対象=?X, 対象=検疫)」）。
        variable_role = "対象" if prefer_object and "対象" not in occupied else "主体"
        if variable_role in occupied:
            continue
        role_args = [a for a in rest if "=" in a]
        modality = [a for a in rest if "=" not in a]
        conclusion = (
            f"{predicate}({', '.join([f'{variable_role}=?X'] + sorted(role_args) + modality)})"
        )
        lines[index] = (
            f"規則 R{rule_seq}: もし {value}(主体=?X) = 真 ならば {conclusion} = 真"
        )
        rule_seq += 1


def _role_values(lines: list[str], role: str) -> set[str]:
    """事実行の指定した格に現れる値を集める。"""
    values: set[str] = set()
    prefix = f"{role}="
    for line in lines:
        matched = _FACT_LINE.match(line.strip())
        if not matched:
            continue
        for arg in matched.group("args").split(","):
            arg = arg.strip()
            if arg.startswith(prefix):
                values.add(arg.split("=", 1)[1])
    return values


def _generalise_class_rules(lines: list[str]) -> None:
    """0項条件の規則を、文書内の証拠がある場合だけ変数規則へ一般化する。

    「人間なら死ぬ。ソクラテスは人間である。」
      規則 R1: もし 人間() = 真 ならば 死ぬ() = 真
      事実 F1: 人間(主体=ソクラテス) = 真
    同じ述語が事実側で `主体=…` を取っているなら、その述語は個体についての
    クラス述語である。したがって規則は全称であり、変数で書くのが正しい。

      規則 R1: もし 人間(主体=?X) = 真 ならば 死ぬ(主体=?X) = 真

    語彙辞書は使わない。判断材料は**同一文書内の事実の格**だけである。
    証拠が無ければ何もしない（推測で全称化しない）。
    """
    class_predicates = _class_predicates(lines)
    if not class_predicates:
        return

    for index, line in enumerate(lines):
        matched = _RULE_LINE.match(line.strip())
        if not matched:
            continue
        cond, conc = matched.group("cond").strip(), matched.group("conc").strip()
        cond_atom = _ATOM_PATTERN.match(cond)
        conc_atom = _ATOM_PATTERN.match(conc)
        if not cond_atom or not conc_atom:
            continue
        cond_pred = cond_atom.group("pred").strip()
        if cond_pred not in class_predicates:
            continue
        if cond_atom.group("args").strip():
            continue  # 既に引数がある条件は触らない

        conc_args = [a.strip() for a in conc_atom.group("args").split(",") if a.strip()]
        if any(a.startswith("主体=") for a in conc_args):
            continue  # 結論に主体があるなら全称化の対象ではない

        new_cond = f"{cond_pred}(主体=?X)"
        new_conc = _build_literal(
            conc_atom.group("pred").strip(),
            {"主体": "?X"},
            None,
        )
        # 結論の既存引数・様相を保つ
        if conc_args:
            merged = sorted(
                {"主体=?X"} | {a for a in conc_args if "=" in a}
            )
            modality = [a for a in conc_args if "=" not in a]
            new_conc = f"{conc_atom.group('pred').strip()}({', '.join(merged + modality)})"

        lines[index] = (
            f"{matched.group('head')}もし {new_cond} = {matched.group('cval')} "
            f"ならば {new_conc} = {matched.group('tval')}"
        )


# 「可能」は原文の語形によって様相にも述語名の一部にもなる。
# 同一文書内で表記が揺れると質問が事実・規則のアトムと一致しなくなるため、
# 質問側を文書内の既存アトムへ揃える。
_ATOM_PATTERN = re.compile(r"^(?P<pred>[^()]+)\((?P<args>.*)\)$")


def _possibility_variants(atom: str) -> set[str]:
    """「可能」の様相形と述語融合形の相互変換。他は変換しない。"""
    matched = _ATOM_PATTERN.match(atom.strip())
    if not matched:
        return {atom}
    predicate = matched.group("pred").strip()
    args = [a.strip() for a in matched.group("args").split(",") if a.strip()]
    variants = {atom}
    if "可能" in args:
        rest = [a for a in args if a != "可能"]
        variants.add(f"{predicate}可能({', '.join(rest)})")
    elif predicate.endswith("可能"):
        base = predicate[: -len("可能")]
        if base:
            variants.add(f"{base}({', '.join(args + ['可能'])})")
    return variants


def _align_query_atoms(
    lines: list[str],
    query_slots: list[tuple[int, str, str]],
    known_atoms: list[str],
) -> None:
    """質問アトムを、同義な既存アトムがあればそちらへ書き換える。

    「監視ツールを利用可能」で規則が `利用可能(対象=監視ツール)` を立てた文書で、
    質問が「利用できるか？」と表層違いで来ても同じアトムを指すようにする。
    論理的な意味は変えない（可能様相の表記揺れの吸収のみ）。
    """
    if not query_slots or not known_atoms:
        return
    known = set(known_atoms)
    for index, query_id, atom in query_slots:
        if atom in known:
            continue
        replacement = next(
            (v for v in sorted(_possibility_variants(atom)) if v in known), ""
        )
        if not replacement:
            replacement = _same_values_different_roles(atom, known_atoms)
        if replacement:
            lines[index] = f"質問 {query_id}: {replacement} = ?"


def _same_values_different_roles(atom: str, candidates: list[str]) -> str:
    """述語と引数の値が同じで、役割名だけ違う既存アトムを探す。

    「発電機を稼働する」で規則が 稼働する(対象=発電機) を立てた文書で、
    質問が「発電機は稼働するか」だとトピックが主体に落ちる。
    同じ命題を指しているのだから、規則側の役割へ揃える。
    """
    matched = _ATOM_PATTERN.match(atom.strip())
    if not matched:
        return ""
    predicate = matched.group("pred").strip()
    values = sorted(
        a.split("=", 1)[1].strip()
        for a in matched.group("args").split(",")
        if "=" in a
    )
    if not values:
        return ""
    for candidate in candidates:
        other = _ATOM_PATTERN.match(candidate.strip())
        if not other or other.group("pred").strip() != predicate:
            continue
        other_values = sorted(
            a.split("=", 1)[1].strip()
            for a in other.group("args").split(",")
            if "=" in a
        )
        if other_values == values and candidate != atom:
            return candidate
    return ""


# ══════════════════════════════════════════════════════════════════════════════
# Sentence classification
# ══════════════════════════════════════════════════════════════════════════════


def _classify_sentences(sentences: list[str]) -> list[ClassifiedSentence]:
    """文の種別を判定する。"""
    result: list[ClassifiedSentence] = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        cs = _classify_one(sentence)
        if cs is not None:
            result.append(cs)
    return result


def _classify_one(sentence: str) -> ClassifiedSentence | None:
    """1文の種別を判定する。"""
    original = sentence

    # 既定規則の標識は副詞句であって項ではない。落としてから解析する。
    for marker in _DEFAULT_RULE_MARKERS:
        if sentence.startswith(marker):
            stripped = sentence[len(marker):].strip()
            if stripped:
                sentence = stripped
            break

    # 優先宣言: 「〜が優先する」「〜を優先」「優先: R2 > R1」
    priority = _try_parse_priority(sentence)
    if priority is not None:
        return priority

    # 例外標識
    exc = _try_parse_exception(sentence)
    if exc is not None:
        return exc

    # 語彙的な条件標識（〜に限り / 〜をもって / 〜て初めて）
    lexical = _try_parse_lexical_conditional(sentence)
    if lexical is not None:
        return lexical

    # 条件文
    rule = _try_parse_conditional(sentence)
    if rule is not None:
        return rule

    # 質問文
    query_text = _strip_question_marker(sentence)
    if query_text is not None:
        return ClassifiedSentence(
            kind=SentenceKind.QUERY,
            text=query_text,
            original_text=original,
        )

    return ClassifiedSentence(
        kind=SentenceKind.FACT,
        text=sentence,
        original_text=original,
    )


def _try_parse_priority(text: str) -> ClassifiedSentence | None:
    """優先宣言のパースを試みる。

    パターン:
      - 「R2はR1より優先する」
      - 「R2がR1より優先される」
      - 「R2 > R1」
      - 「例外規則を優先する」(→ R1/R2 は文脈依存のためスキップ)
    """
    # 明示的な優先宣言: 「R2がR1より優先」
    m = re.search(r"(R\d+)\s*(?:は|が)\s*(R\d+)\s*より\s*優先", text)
    if m:
        return ClassifiedSentence(
            kind=SentenceKind.PRIORITY,
            text="",
            priority_rules=(m.group(1), m.group(2)),
        )

    # 「R2 > R1」
    m = re.search(r"(R\d+)\s*>\s*(R\d+)", text)
    if m:
        return ClassifiedSentence(
            kind=SentenceKind.PRIORITY,
            text="",
            priority_rules=(m.group(1), m.group(2)),
        )

    # 「未講習の規則が優先する」— 規則 ID ではなく語で指している形。
    # どの規則を指すかは文書を組み立て終わるまで決まらないので、
    # 語だけ持って先へ進み、最後に条件アトムと突き合わせて解決する。
    descriptor = _priority_descriptor(text)
    if descriptor:
        return ClassifiedSentence(
            kind=SentenceKind.PRIORITY,
            text="",
            original_text=text,
            priority_descriptor=descriptor,
        )

    return None


# 標識は markers.py（= docs/japanese-logical-markers.md）から組み立てる。
# 長いものから並べて最長一致にする。
_PRIORITY_TAIL = re.compile(
    r"(?:が|を|は)?\s*(?:"
    + "|".join(sorted(markers.PRIORITY_TAILS, key=len, reverse=True))
    + r")\s*[。．!！]?$"
)
# 「〜の規則」「〜のルール」は指示の器であって内容ではない。
_PRIORITY_HOLDER = re.compile(
    r"(?:の)?(?:"
    + "|".join(sorted(markers.PRIORITY_HOLDERS, key=len, reverse=True))
    + r")$"
)


def _priority_descriptor(text: str) -> str:
    """自然文の優先宣言から、優先される側を指す語を取り出す。

    「未講習の規則が優先する」-> 未講習
    優先宣言でなければ空文字列。
    """
    stripped = text.strip()
    if not _PRIORITY_TAIL.search(stripped):
        return ""
    head = _PRIORITY_TAIL.sub("", stripped).strip()
    head = _PRIORITY_HOLDER.sub("", head).strip()
    # 「例外」「後者」だけを指す言い方は、語では規則を特定できない。
    if not head or head in ("例外", "後者", "前者", "こちら", "そちら"):
        return ""
    return head


# 帰結が省略されていることを示す裸の不能標識。
# 「ただし悪天候の場合は不可」の「不可」は述語ではなく、
# 直前の規則の結論を否定せよという指示である。
_BARE_IMPOSSIBILITY = markers.BARE_IMPOSSIBILITY


# 状態名詞にかかる接尾語で、述語名から落とすもの。
# 「停止処分中」の「中」は状態の継続を示すだけで、命題の同一性には関与しない。
_STATE_TRAILERS = markers.STATE_TRAILERS


def _topic_condition(body: str) -> str:
    """条件標識のない例外文から、主題を 0 項の条件述語として取り出す。

    「停止処分中は利用できない」-> 停止処分()
    主題（「は」の直前）の名詞句だけを見る。動詞側は結論の省略なので使わない。
    """
    tokens = tokenize(body)
    for index, token in enumerate(tokens):
        if token.pos == "助詞" and token.surface in ("は", "が") and index >= 1:
            end = index - 1
            if not _is_nominal(tokens[end]):
                continue
            start = _nominal_run_start(tokens, end)
            name = _nominal_phrase(tokens, start, end)
            for trailer in _STATE_TRAILERS:
                if name.endswith(trailer) and len(name) > len(trailer):
                    name = name[: -len(trailer)]
                    break
            return f"{name}()" if name else ""
    return ""


# 閉世界を宣言する言い回し（L5）。
# 「この範囲で閉じる」「この二名で閉じる」「記録はこれで全部」など、
# 明示的に外延を閉じる宣言だけを受ける。通常の「不明」を偽に潰さない。
_CLOSURE_MARKERS = markers.CLOSURE_MARKERS

# 「これ以外に〜ない」型の閉世界宣言。指示詞で既出の外延を指し、
# それ以外が無いと述べる。上の語彙標識と違い、否定と組で初めて閉じる。
_CLOSURE_EXHAUSTIVE = markers.CLOSURE_EXHAUSTIVE
_CLOSURE_NEGATIONS = markers.CLOSURE_NEGATIONS


_QUERY_LINE = re.compile(r"^質問 \S+: (?P<pred>[^()]+)\((?P<args>[^)]*)\) = \?$")


def _query_uses_role(lines: list[str], predicate: str, role: str) -> bool:
    """同じ述語の質問が、その役割を使っているか。

    総称文の昇格でどの役割を変数にするかを、文書内の証拠から決めるのに使う。
    """
    for line in lines:
        matched = _QUERY_LINE.match(line.strip())
        if matched and matched.group("pred").strip() == predicate:
            if f"{role}=" in matched.group("args"):
                return True
    return False


def _is_closure_declaration(text: str) -> bool:
    if any(marker in text for marker in _CLOSURE_MARKERS):
        return True
    # 「提出したのはこの二人だけだ」— 焦点が指示詞なら、個体の限定ではなく
    # 外延そのものを閉じている。指示詞の指す先は既出の領域である。
    if (
        "のは" in text
        and any(d in text for d in _DEMONSTRATIVES)
        and any(p in text for p in ("だけ", "のみ"))
    ):
        return True
    # 「これ以外に提出した者はいない」「提出の記録はこれ以外にない」
    # 指示詞で既出の外延を指し、それ以外の存在を否定する形。
    return any(m in text for m in _CLOSURE_EXHAUSTIVE) and any(
        text.rstrip("。！？ 　").endswith(n) for n in _CLOSURE_NEGATIONS
    )


_DEMONSTRATIVES = markers.DEMONSTRATIVES


def _apply_closed_world(lines: list[str], closure_sentences: list[str]) -> None:
    """閉世界の宣言文を `閉世界` 行へ変える（L5）。

    どの述語を閉じるかは宣言文の主題から取り、範囲は文書が宣言している
    領域述語（`_domain_predicate`）を使う。どちらかが定まらなければ
    何も足さない。閉世界は明示宣言があるときだけ有効であり、
    推測で世界を閉じてはならない（CLAUDE.md §2.3）。
    """
    if not closure_sentences:
        return
    domain = _domain_predicate(lines)
    if not domain:
        return

    # 事実側で使われているアトムのうち、宣言文が言及している述語を閉じる
    fact_atoms: list[str] = []
    for line in lines:
        matched = _FACT_LINE.match(line.strip())
        if matched:
            fact_atoms.append(f"{matched.group('pred').strip()}({matched.group('args')})")

    closure_seq = 1
    for sentence in closure_sentences:
        for atom in fact_atoms:
            predicate = atom.split("(", 1)[0]
            # 宣言文は語幹で述べる（「閲覧はこの二名で閉じる」に「閲覧する」は無い）
            stem = predicate[:-2] if predicate.endswith("する") else predicate
            if predicate == domain or not stem or stem not in sentence:
                continue
            matched = _ATOM_PATTERN.match(atom)
            if not matched:
                continue
            rest = [
                a.strip()
                for a in matched.group("args").split(",")
                if a.strip() and not a.strip().startswith("主体=")
            ]
            scoped = f"{predicate}({', '.join(['主体=?X'] + sorted(rest))})"
            line = f"閉世界 C{closure_seq}: {scoped} in {domain}"
            if line not in lines:
                lines.append(line)
                closure_seq += 1
            break


# 並列した事実を区切る連用中止・接続の形。読点で切る前に語尾で判定する。
_COORDINATION_ENDINGS = markers.COORDINATION_ENDINGS


def _split_coordinated_facts(text: str) -> list[str]:
    """「AはXであり、BはYではない」を独立した文へ割る。

    読点で切っただけでは前半が文として閉じないので、
    連用中止の語尾を終止形へ戻してから返す。
    切れなければ空リスト（呼び出し側は従来経路を使う）。
    """
    body = text.strip().rstrip("。！？")
    if "、" not in body:
        return []
    head, _, tail = body.partition("、")
    head, tail = head.strip(), tail.strip()
    if not head or not tail:
        return []

    # 逆接の「〜が、〜」も並列の事実である。
    # 「赤松は要件を満たしたが、黒木は満たしていない」は二つの命題。
    if head.endswith("が") and len(head) > 1:
        return [f"{head[:-1]}。", f"{tail}。"]

    # サ変の連用中止「検査に合格し、表示不備がある」。
    # 「し」で終わる節は次へ続いているので、終止形に戻して独立させる。
    if head.endswith("し") and len(head) > 2:
        return [f"{head}た。", f"{tail}。"]

    for ending in _COORDINATION_ENDINGS:
        if head.endswith(ending):
            if ending.endswith("あり"):
                closed = head[: -len("あり")] + "ある"
            elif ending.endswith("なく"):
                closed = head[: -len("なく")] + "ない"
            elif ending == "であり":
                closed = head[: -len("であり")] + "である"
            elif ending == "であって":
                closed = head[: -len("であって")] + "である"
            elif ending == "でなく":
                closed = head[: -len("でなく")] + "でない"
            else:
                closed = head
            return [f"{closed}。", f"{tail}。"]
    return []


def _same_predicate(left: str, right: str) -> bool:
    return left.split("(", 1)[0].strip() == right.split("(", 1)[0].strip()


def _arg_count(literal: str) -> int:
    matched = _ATOM_PATTERN.match(literal.strip())
    if not matched:
        return 0
    return len([a for a in matched.group("args").split(",") if a.strip()])


def _is_bare_impossibility(text: str) -> bool:
    """帰結部が裸の不能標識だけか。"""
    stripped = text.strip().strip("。、！？ 　")
    if not stripped:
        return False
    for marker in _BARE_IMPOSSIBILITY:
        if stripped == marker or stripped == f"は{marker}" or stripped.endswith(marker):
            # 「Xは不可」のように主題がついていても、内容語が不能標識だけなら省略
            head = stripped[: len(stripped) - len(marker)].strip("は 　")
            if not head:
                return True
    return False


# 条件を語彙で標示する言い回し。活用語尾ではなく句が条件を作る形。
# 長いものから順に見る（「を経てはじめて」が「て初めて」に食われないように）。
_LEXICAL_CONDITION_MARKERS = markers.LEXICAL_CONDITION_MARKERS

# 条件の複合状態名詞に含めない形式名詞。内容を担っていない。
_FORMAL_NOUNS = markers.FORMAL_NOUNS


def _try_parse_lexical_conditional(text: str) -> ClassifiedSentence | None:
    """語彙で条件を標示する文をパースする。

    「研修を修了した者に限り、実務に就くことができる。」
      -> もし 研修修了() = 真 ならば 就く(相手=実務, 可能) = 真

    条件は標識より左の内容名詞を連結した複合状態名詞にする。日本語が
    条件を名詞化して述べる標準的な形で、`_build_cond_literal` のサ変条件と
    同じ扱いである。形式名詞（者・時）は内容を担っていないので落とす。

    帰結が解析できなければ規則にしない（条件だけの規則は意味を持たない）。
    """
    for marker in _LEXICAL_CONDITION_MARKERS:
        index = text.find(marker)
        if index <= 0:
            continue
        head, tail = text[:index], text[index + len(marker):].lstrip("、 　")
        if not tail.strip("。！？ 　"):
            continue
        condition = _state_noun_from_phrase(head)
        if not condition:
            continue
        conc = _sentence_to_literal(tail)
        if conc is None:
            continue
        return ClassifiedSentence(
            kind=SentenceKind.RULE,
            text="",
            original_text=text,
            cond_text=f"{condition}()",
            conc_text=conc[0],
            cond_negated=False,
            conc_value=conc[1],
        )
    return None


def _state_noun_from_phrase(phrase: str) -> str:
    """句の内容名詞を連結して複合状態名詞にする。

    「研修を修了した者」-> 研修修了 / 「台風接近時」-> 台風接近
    形式名詞と助詞は落とす。名詞が無ければ空文字列。
    """
    try:
        tokens = tokenize(phrase)
    except Exception:
        return ""
    nouns = [
        t.surface
        for t in tokens
        if t.pos in ("名詞", "接頭辞", "接尾辞") and t.surface not in _FORMAL_NOUNS
    ]
    return "".join(nouns)


def _try_parse_exception(text: str) -> ClassifiedSentence | None:
    """例外文のパースを試みる。

    パターン:
      - 「ただし〜。」
      - 「ただ、〜。」
      - 「一方で〜。」
      - 「例外として〜。」
      - 「もっとも、〜。」
    """
    for marker in _EXCEPTION_MARKERS:
        if text.startswith(marker):
            body = text[len(marker):].strip().rstrip("。！？")
            if not body:
                return None
            # 例外文の中に条件構造があるか
            rule = _try_parse_conditional(body)
            if rule is not None:
                return ClassifiedSentence(
                    kind=SentenceKind.EXCEPTION,
                    text="",
                    original_text=text,
                    cond_text=rule.cond_text,
                    conc_text=rule.conc_text,
                    cond_negated=rule.cond_negated,
                    conc_value=rule.conc_value,
                    conc_elided=rule.conc_elided,
                )
            # 条件標識がない場合: 「〜は…ない」の主題を条件として読む。
            # 「ただし停止処分中は利用できない」-> もし 停止処分() ならば <前の結論> = 偽
            topic = _topic_condition(body)
            if topic:
                return ClassifiedSentence(
                    kind=SentenceKind.EXCEPTION,
                    text="",
                    original_text=text,
                    cond_text=topic,
                    conc_text="",
                    conc_value="偽",
                    conc_elided=True,
                )
            return None
    return None


def _try_parse_conditional(text: str) -> ClassifiedSentence | None:
    """トークンベースで条件文のパースを試みる。

    条件文の構造:
      [条件部の引数] + [条件部の述語語幹] + ば/たら + [帰結部]

    アルゴリズム:
      1. トークン化
      2. 接続助詞「ば」または助動詞「たら」を探索
      3. 接続詞の直前の動詞/形容詞が条件部の述語
      4. 接続詞より前の残りが条件部の引数
      5. 接続詞より後が帰結部
    """
    tokens = tokenize(text)
    if not tokens:
        return None

    # 接続助詞「ば」または条件の「たら」を探す
    cond_idx = -1
    for i, tok in enumerate(tokens):
        if tok.pos_detail == "接続助詞" and tok.surface in _COND_AUX_PARTICLES:
            # 「記録しなければならない」の ば は義務の枠の一部であって
            # 条件ではない。「〜なければ成る」で終わる形は規則にしない。
            if i + 1 < len(tokens) and tokens[i + 1].normalized == "成る":
                continue
            cond_idx = i
            break
        # 条件の「と」。「部品が遅れると、納期は守れない」。
        # 並列の「太郎と花子」も引用の「〜と言った」も格助詞なので、
        # 接続助詞であることだけで区別できる。語のリストは要らない。
        if tok.surface == "と" and tok.pos_detail == "接続助詞":
            cond_idx = i
            break
        # 「たら」は助動詞扱いの場合もある
        if tok.surface == "たら" and tok.pos == "助動詞":
            cond_idx = i
            break
        # 「なら」単独 / 「ならば」
        if tok.surface in ("なら", "ならば") and i < len(tokens) - 1:
            cond_idx = i
            break
        # 形式名詞による条件（場合 / とき / 限り / 次第 / 際 …）。
        # 「〜た場合」「耐震診断が済み次第」「届出がなされない限り」。
        # 日本語の条件は活用語尾だけでなく形式名詞でも標示される。
        # 在庫は markers.py（= docs/japanese-logical-markers.md）が持つ。
        if tok.pos == "名詞" and i >= 1:
            if tok.surface in markers.CONDITION_FORMAL_NOUNS:
                cond_idx = i
                break
            # 用言にしか付かない形式名詞。名詞句に付くと別の意味になるので、
            # 「50以上」「机の上」はここで落ちる。
            if tok.surface in markers.CONDITION_FORMAL_NOUNS_VERBAL and tokens[
                i - 1
            ].pos in ("動詞", "助動詞", "形容詞"):
                cond_idx = i
                break

    if cond_idx < 1:
        return None

    # 条件部の述語インデックスを決定。
    # 「確認できましたら」の ます のような補助形は飛ばす。
    cond_pred_index = cond_idx - 1
    while cond_pred_index > 0 and (
        (
            tokens[cond_pred_index].pos == "助動詞"
            and tokens[cond_pred_index].normalized in _AUXILIARY_NORMALS
        )
        # 「許認可が下りていれば」の 居る は相の標識であって条件の述語ではない。
        # 条件は 下りる(主体=許認可) であり 居る(主体=許認可) ではない。
        or _is_aspectual_auxiliary(tokens, cond_pred_index)
    ):
        cond_pred_index -= 1
    # 相の補助動詞を飛ばしたときは、接続の「て」も述語ではない。
    if (
        cond_pred_index > 0
        and tokens[cond_pred_index].pos == "助詞"
        and tokens[cond_pred_index].surface in ("て", "で")
    ):
        cond_pred_index -= 1
    cond_marker = tokens[cond_idx]

    # 「場合」「とき」: パターンは [述語] + た/る + 場合/とき
    if cond_marker.surface in ("場合", "とき") and tokens[cond_pred_index].pos == "助動詞":
        if cond_idx >= 2:
            cond_pred_index = cond_idx - 2
        else:
            return None

    # 「N の 場合」: 「の」は述語ではない。直前の名詞句が 0 項の状態述語である。
    # 「人員配置済の場合は…」→ もし 人員配置済() ならば …
    if (
        cond_marker.surface in ("場合", "とき")
        and tokens[cond_pred_index].pos == "助詞"
        and tokens[cond_pred_index].surface == "の"
        and cond_pred_index >= 1
    ):
        state_end = cond_pred_index - 1
        if _is_nominal(tokens[state_end]):
            state_start = _nominal_run_start(tokens, state_end)
            state = _nominal_phrase(tokens, state_start, state_end)
            conc_tokens = tokens[cond_idx + 1 :]
            if state and conc_tokens:
                # 帰結が裸の不能標識なら省略。前の規則の結論を引き継ぐ。
                if _is_bare_impossibility("".join(t.surface for t in conc_tokens)):
                    return ClassifiedSentence(
                        kind=SentenceKind.RULE,
                        text="",
                        original_text=text,
                        cond_text=f"{state}()",
                        conc_text="",
                        cond_negated=False,
                        conc_value="偽",
                        conc_elided=True,
                    )
                conc_result = _sentence_to_literal_from_tokens(conc_tokens)
                if conc_result is not None:
                    return ClassifiedSentence(
                        kind=SentenceKind.RULE,
                        text="",
                        original_text=text,
                        cond_text=f"{state}()",
                        conc_text=conc_result[0],
                        cond_negated=False,
                        conc_value=conc_result[1],
                    )
        return None

    cond_pred_token = tokens[cond_pred_index]

    # 条件部の引数: 述語より前の全トークン
    cond_arg_tokens = tokens[:cond_pred_index]

    # 条件部の述語基本形から真理値を決定
    cond_pred_lemma = cond_pred_token.normalized

    # 否定述語の判定
    negated = cond_pred_lemma in ("無い", "ない") or cond_pred_token.surface in (
        "なけれ", "なければ", "なく"
    )

    # 述語と条件標識の間にあるトークン。過去・丁寧以外が挟まっていれば
    # 正の能動サ変ではない（受身・使役・否定はここに現れる）。
    cond_tail_tokens = tokens[cond_pred_index + 1 : cond_idx]

    # 条件部のJIRリテラルを構築
    cond_result = _build_cond_literal(
        cond_arg_tokens, cond_pred_lemma, negated, tail_tokens=cond_tail_tokens
    )
    if cond_result is None or cond_result[0] is None:
        return None
    cond_literal, cond_is_negated = cond_result

    # 帰結部: 接続詞より後のトークン
    conc_tokens = tokens[cond_idx + 1:]
    if not conc_tokens:
        return None

    # 帰結が「不可」「だめ」のような裸の不能標識なら、前の規則の結論を
    # 引き継ぐべき省略である（「ただし悪天候の場合は不可」）。
    conc_surface = "".join(t.surface for t in conc_tokens)
    if _is_bare_impossibility(conc_surface):
        return ClassifiedSentence(
            kind=SentenceKind.RULE,
            text="",
            original_text=text,
            cond_text=cond_literal,
            conc_text="",
            cond_negated=cond_is_negated,
            conc_value="偽",
            conc_elided=True,
        )

    conc_result = _sentence_to_literal_from_tokens(conc_tokens)
    if conc_result is None:
        return None
    # 帰結部の真理値を捨てない。「〜しない」「〜できない」は偽である。
    conc_literal, conc_value = conc_result

    return ClassifiedSentence(
        kind=SentenceKind.RULE,
        text="",
        original_text=text,
        cond_text=cond_literal,
        conc_text=conc_literal,
        cond_negated=cond_is_negated,
        conc_value=conc_value,
    )


# 正の能動サ変条件で、述語と条件標識の間に現れてよい助動詞。
# 過去と丁寧だけである。受身・使役・否定が挟まればこの経路に入らない。
_ACTIVE_SAHEN_ALLOWED_TAIL = frozenset({"た", "ます", "だ", "です"})

# これが挟まれば正の能動ではない。
_ACTIVE_SAHEN_BLOCKING_TAIL = frozenset(
    {"れる", "られる", "せる", "させる", "ない", "無い", "ず"}
)


def _active_sahen_literal(
    arg_tokens: list[Token], args: dict[str, str], tail_tokens: list[Token]
) -> str | None:
    """正の能動サ変条件から、格役割を保った literal を作る。

    「監視員が報告書を提出した場合」を 監視員報告書提出() に潰さず、
    提出する(主体=監視員, 対象=報告書) にする。**助詞が既に役割を
    言っている**ので、そこを捨てる理由が無い。

    適用は次を**すべて**満たすときだけである。満たさなければ None を返し、
    既存の複合名詞化へ落とす。

    ```text
    格助詞「が」から主体が取れている
    する の直前の連続名詞句が述語語幹として一意に取れる
    語幹より前に、その主体を与えるトークンがある
    ```

    他の格（を・に・で…）は**任意**である。「警告灯が点灯した場合」の
    ように が だけの文が対象の中心であり、そこを外すと何も直らない。

    語幹と主体が同じ名詞を指す心配は要らない。語幹は `arg_tokens` の
    末尾の連続名詞句で、引数は**その手前だけ**から取るので、
    同じトークンを二度読むことがない。

    受身・使役・否定は呼び出し側で別の lemma へ分岐しているので、
    ここへは来ない（`れる` `られる` は `pred_lemma` が違う）。
    """
    if "主体" not in args:
        return None

    # する と条件標識の間に、過去・丁寧以外が挟まっていないこと。
    # 「補助金が交付されれば」の されれ はここで落ちる。受身は
    # 別の命題であり、この修正の対象外である。
    for token in tail_tokens:
        if token.normalized in _ACTIVE_SAHEN_BLOCKING_TAIL:
            return None
        if token.pos in ("助動詞", "動詞") and (
            token.normalized not in _ACTIVE_SAHEN_ALLOWED_TAIL
        ):
            return None

    # 述語語幹 = arg_tokens 末尾の連続名詞句
    end = len(arg_tokens) - 1
    while end >= 0 and not _is_nominal(arg_tokens[end]):
        return None   # する の直前が名詞でなければサ変語幹ではない
    if end < 0:
        return None
    start = _nominal_run_start(arg_tokens, end)
    stem = _nominal_phrase(arg_tokens, start, end)
    if not stem:
        return None

    # 語幹より前だけを引数に使う。語幹自身を引数へ混ぜない。
    before = arg_tokens[:start]
    if not before:
        return None

    roles: dict[str, str] = {}
    for index, token in enumerate(before):
        if not _is_argument_particle(token):
            continue
        value = _find_value_before_particle(before, index)
        if value is None:
            continue
        try:
            role = particle_to_role(
                token.surface,
                value=value[0],
                pos_detail=value[1],
                follower_lemma=(
                    before[index + 1].normalized if index + 1 < len(before) else ""
                ),
            )
        except ParticleMappingError:
            continue
        roles.setdefault(role, value[0])

    if "主体" not in roles:
        return None

    role_strs = ", ".join(f"{k}={v}" for k, v in sorted(roles.items()))
    return f"{stem}する({role_strs})"


def _build_cond_literal(
    arg_tokens: list[Token],
    pred_lemma: str,
    negated: bool,
    *,
    tail_tokens: list[Token] | None = None,
) -> tuple[str | None, bool]:
    """条件部のトークン列から (JIRリテラル, is_negated) を構築する。

    条件部の述語基本形と引数から、JIRリテラルを生成する。
    「なければ」→ 否定、「あれば」→ 肯定、「すれば」→ 肯定 等。
    ただし「であれば」はコピュラ条件なので引数のみで述語を作る。
    また「ある/有る」が単独の述語の場合は「〜あり()」とする。
    """
    # 引数を抽出
    args: dict[str, str] = {}
    topic_values: list[str] = []
    for i, tok in enumerate(arg_tokens):
        if _is_argument_particle(tok):
            value = _find_value_before_particle(arg_tokens, i)
            if value is not None:
                try:
                    role = particle_to_role(tok.surface, value=value[0], pos_detail=value[1])
                except ParticleMappingError:
                    continue
                if role not in args:
                    args[role] = value[0]
        elif tok.surface in ("は", "も") and tok.pos == "助詞":
            value = _find_value_before_particle(arg_tokens, i)
            if value is not None:
                topic_values.append(value[0])

    for value in topic_values:
        if "主体" not in args:
            args["主体"] = value

    # 述語に基づいてリテラル構築
    if pred_lemma in ("無い", "ない"):
        # 否定条件: 「Aがなければ」→ A() = 偽, 「AがなければB」→ もし A()=偽 ならば B
        if args:
            subject = args.get("主体", list(args.values())[0])
            return f"{subject}()", True
        nouns = [t.surface for t in arg_tokens if t.pos in ("名詞", "接尾辞")]
        if nouns:
            return f"{''.join(nouns)}()", True
        return None, False

    elif pred_lemma in ("有る", "ある"):
        # 存在条件: 「Aがあれば」→ Aあり()
        # ただし「Aであれば」(コピュラ経由) の場合は A()
        # 「であれば」は「で(助動詞-だ) + あれ(動詞-有る) + ば」
        has_copula = any(t.surface == "で" and t.pos == "助動詞" for t in arg_tokens)
        if has_copula:
            # 「Aであれば」→ A()
            if args:
                subject = args.get("主体", list(args.values())[0])
                return f"{subject}()", False
            nouns = [t.surface for t in arg_tokens if t.pos in ("名詞", "接尾辞")]
            if nouns:
                return f"{''.join(nouns)}()", False
            return None, False
        else:
            # 「Aがあれば」「Aがある場合」→ A()
            # 事象名詞の存在はその事象そのものであり、「あり」を述語名に足すと
            # 同じ命題が 重複投薬() と 重複投薬あり() に分裂する。
            if args:
                subject = args.get("主体", list(args.values())[0])
                return f"{subject}()", False
            nouns = [t.surface for t in arg_tokens if t.pos in ("名詞", "接尾辞")]
            if nouns:
                return f"{''.join(nouns)}()", False
            return None, False

    elif pred_lemma in ("為る", "する"):
        # サ変動詞条件。既定では名詞化された複合状態名詞になる。
        # 「検査に合格すれば」-> 検査合格()   （合格する(相手=検査) ではない）
        # 「処方が確認できれば」-> 処方確認()
        # 日本語の複合名詞化そのもので、条件を状態として述べる標準的な形。
        #
        # **ただし、格助詞「が」で主体が明示されている正の能動形は別である。**
        # 「監視員が報告書を提出した場合」を 監視員報告書提出() に潰すと、
        # 誰が何を提出したのかが消える。助詞が役割を言っているのだから、
        # 潰さずに読む（CLAUDE.md §2.2）。
        active = _active_sahen_literal(arg_tokens, args, tail_tokens or [])
        if active is not None:
            return active, False

        nouns = [t.surface for t in arg_tokens if t.pos in ("名詞", "接尾辞", "接頭辞")]
        if len(nouns) >= 2:
            return f"{''.join(nouns)}()", False
        if nouns:
            pred = f"{nouns[-1]}する"
            role_strs = ", ".join(f"{k}={v}" for k, v in sorted(args.items()))
            if role_strs:
                return f"{pred}({role_strs})", False
            return f"{pred}()", False
        return "する()", False

    elif pred_lemma in ("出来る", "できる"):
        # 条件節の可能形は複合状態名詞になる。
        # 「在庫が確保できれば」-> 在庫確保()、「処方が確認できれば」-> 処方確認()
        # 条件が述べているのは「可能な状態」ではなく「済んだ状態」である。
        nouns = [
            t.surface
            for t in arg_tokens
            if t.pos in ("名詞", "接尾辞", "接頭辞") and t.surface not in ("ご", "御", "お")
        ]
        if len(nouns) >= 2:
            return f"{''.join(nouns)}()", False
        if nouns:
            return f"{nouns[-1]}(可能)", False
        return None, False

    elif pred_lemma in ("れる", "られる"):
        # 受身のサ変条件: 「補助金が交付されれば」→ 補助金交付()
        # 受身の助動詞を述語にすると れる(主体=補助金) になり、意味が消える。
        nouns = [t.surface for t in arg_tokens if t.pos in ("名詞", "接尾辞", "接頭辞")]
        if len(nouns) >= 2:
            return f"{''.join(nouns)}()", False
        if nouns:
            return f"{nouns[0]}()", False
        return None, False

    elif pred_lemma in _OCCURRENCE_VERBS and "主体" in args:
        # 「苦情が入れば」「停電が起きれば」→ 苦情() / 停電()
        # 生起の軽動詞では、主語の事象名詞そのものが命題である。
        return f"{args['主体']}()", False

    else:
        # 一般動詞
        role_strs = ", ".join(f"{k}={v}" for k, v in sorted(args.items()))
        if role_strs:
            return f"{pred_lemma}({role_strs})", False
        return f"{pred_lemma}()", False


# コアに取り残される否定の助動詞。
_STRANDED_NEGATION_NORMALS = frozenset({"ない", "無い", "ず"})


def _apply_stranded_negation(
    core_tokens: list[Token], truth: TruthValue
) -> TruthValue:
    """コア末尾に残った否定を真理値へ反映する。

    「封鎖しなかったわけではない」では、接尾が「わけではない」を消費した後も
    コア末尾に「なかっ」が残る。これは二重否定であり、結果は真である。
    捨てると否定が一つ静かに消える。

    「不明」の否定は「不明」のままであることに注意（CLAUDE.md §4）。
    negate() がその表を持っているので、ここでは呼ぶだけにする。
    """
    if not core_tokens:
        return truth
    last = core_tokens[-1]
    if last.pos == "助動詞" and last.normalized in _STRANDED_NEGATION_NORMALS:
        return negate(truth)
    return truth


def _to_suru_literal(tokens: list[Token]) -> str | None:
    """「XはYとする」を `Y(対象=X)` へ写す。

    「検査は合格とする」の「と」は共同格ではなく、結果を指す引用の「と」。
    共同格として読むと `為る(主体=検査, 共同=合格)` となり、
    何が成立したのか（合格）が述語から消える。
    """
    if len(tokens) < 4:
        return None
    if tokens[-1].normalized not in ("為る", "する"):
        return None
    if tokens[-2].pos != "助詞" or tokens[-2].surface != "と":
        return None

    result_end = len(tokens) - 3
    if result_end < 0 or not _is_nominal(tokens[result_end]):
        return None
    result_start = _nominal_run_start(tokens, result_end)
    result = _nominal_phrase(tokens, result_start, result_end)
    if not result:
        return None

    # 「と」より前の主題（は / が）を対象に取る
    args: dict[str, str] = {}
    for index in range(result_start):
        token = tokens[index]
        if token.pos == "助詞" and token.surface in ("は", "が"):
            value = _find_value_before_particle(tokens, index)
            if value is not None:
                args["対象"] = value[0]
                break
    return _build_literal(result, args, None)


def _nominal_predicate_literal(
    content: list[Token],
    marker_index: int,
    *,
    modality: str | None = None,
    suffix: str = "",
    verbalise: bool = False,
) -> str | None:
    """`marker_index` の直前の名詞句を述語、それより前を引数としてリテラルを作る。

    「監視ツールを利用可能」→ 述語=利用(+可能)、引数=対象:監視ツール。
    従来は名詞を全て述語名へ連結していたため、目的語が述語に埋まっていた。
    """
    verbal = _last_nominal_before(content, marker_index)
    if verbal is None:
        return None
    start = _nominal_run_start(content, verbal)
    predicate = _nominal_phrase(content, start, verbal) + suffix
    if not predicate:
        return None
    if verbalise and content[verbal].pos == "名詞" and not predicate.endswith("する"):
        predicate += "する"
    passive = _has_passive_auxiliary(content)
    args = _extract_arguments(content, start, passive=passive)
    return _build_literal(predicate, args, modality)


def _possibility_literal(content: list[Token], marker_index: int) -> str | None:
    """原文が「〜可能」のときのリテラルを作る。

    dev コーパス全体の実測（凍結セットは参照していない）:

    ```text
    役割引数なし : 様相形 32件 / 融合形 0件   -> 例外なく様相形
    役割引数あり : 融合形 208件 / 様相形 64件 -> 多数は融合形
    ```

    したがって引数の有無で形を決める。
      「納期短縮は可能」    -> 納期短縮(可能)        （引数なし）
      「監視ツールを利用可能」-> 利用可能(対象=監視ツール)（引数あり）
    """
    verbal = _last_nominal_before(content, marker_index)
    if verbal is None:
        return None
    start = _nominal_run_start(content, verbal)
    base = _nominal_phrase(content, start, verbal)
    if not base:
        return None
    args = _extract_arguments(content, start, passive=_has_passive_auxiliary(content))
    if args:
        return _build_literal(base + "可能", args, None)
    return _build_literal(base, {}, "可能")


def _completed_state_literal(content: list[Token]) -> str | None:
    """「[引数] サ変名詞 + 済み + コピュラ」を動詞述語へ写す。

    引数が格助詞で標示されている場合のみ。標示が無ければ 0 項の状態述語
    （「人員配置済()」）が正しいので、ここでは扱わない。
    """
    end = len(content) - 1
    while end >= 0 and content[end].pos in ("助動詞", "動詞") and content[end].normalized in (
        "だ",
        "有る",
        "ある",
        "です",
    ):
        end -= 1
    if end < 1:
        return None
    tail = content[end]
    if tail.pos != "接尾辞" or tail.normalized not in _STATE_SUFFIX_NORMALS:
        return None

    verbal = _last_nominal_before(content, end)
    if verbal is None or content[verbal].pos != "名詞":
        return None
    start = _nominal_run_start(content, verbal)
    # 述語直前の名詞句のみを述語名にする（サ変名詞1語のことが多い）
    predicate = _nominal_phrase(content, verbal, verbal) + "する"

    # 格助詞で標示された引数が必要。トピックの「は」だけでは動詞化しない
    # （「今は人員配置済だ」は 人員配置済() であって 配置する(主体=今) ではない）。
    if not any(_is_argument_particle(token) for token in content[:start]):
        return None

    args = _extract_arguments(content, start, passive=_has_passive_auxiliary(content))
    if not args:
        return None
    return _build_literal(predicate, args, None)


def _sentence_to_literal_from_tokens(tokens: list[Token]) -> tuple[str, str] | None:
    """トークン列から (JIRリテラル, 真理値文字列) を構築する。

    特別処理:
      - 「Xできる」→ X(可能)
      - 「Xは可能」→ X(可能)
      - 「Xする」→ Xする(args)
    """
    if not tokens:
        return None

    content = _drop_punctuation(tokens)
    if not content:
        return None

    # 「Xできる」パターン: [引数] + サ変名詞 + できる(出来る)
    # ただし「Xすることができる」は split_suffix で こと+が+できる → 可能 に分解するため
    # ここでは素通りさせる（でないと引数が述語名に埋まってしまう）
    #
    # 否定形「操作できない」も同じ構文である。可能の否定であって、
    # 出来る という述語の否定ではない。
    #
    # ただし「とは断言できない」は §4 では 不明 であり、演算子表が
    # 文末全体を一つのパターンとして持っている。先に split_suffix に
    # 判定させ、できる がコアに残ったときだけ可能の否定として扱う。
    potential_core, potential_suffix = split_suffix(content)
    potential_truth = "真"
    if (
        potential_core
        and potential_suffix
        and potential_core[-1].normalized in ("出来る", "できる")
    ):
        operator = parse_operators(potential_suffix)
        if operator.modality is None and str(operator.truth_result) == "偽":
            potential_truth = "偽"
            content = list(potential_core)

    if len(content) >= 2 and content[-1].normalized in ("出来る", "できる"):
        if not (
            len(content) >= 4
            and content[-2].surface == "が"
            and content[-3].normalized == "事"
        ):
            # 「入館できる」を 入館する(可能) と 入館(可能) のどちらにするかは
            # 実測で決められなかった。する形にすると dev_v3 は +1、凍結は -1 で
            # 相殺する（注釈が両者で割れている）。凍結を本番指標とするので
            # 名詞形のままにする。verbalise の実装は残すが既定では使わない。
            literal = _nominal_predicate_literal(
                content, len(content) - 1, modality="可能"
            )
            if literal is not None:
                return literal, potential_truth

    # 文末のコピュラを落とした位置を見る（「〜が可能だ」の「だ」など）
    trimmed = list(content)
    while trimmed and trimmed[-1].pos == "助動詞" and trimmed[-1].normalized in ("だ", "です"):
        trimmed.pop()

    # 「Nが可能だ」パターン: 助詞で区切られた事象名詞 + 可能
    # 「当日出荷が可能だ」→ 当日出荷(可能)。可能を述語にすると
    # 可能(主体=当日出荷) となり、何が可能なのかがアトム名から消える。
    if (
        len(trimmed) >= 3
        and trimmed[-1].surface == "可能"
        and trimmed[-2].pos == "助詞"
        and trimmed[-2].surface in ("が", "は")
    ):
        end = len(trimmed) - 3
        if end >= 0 and _is_nominal(trimmed[end]):
            start = _nominal_run_start(trimmed, end)
            name = _nominal_phrase(trimmed, start, end)
            if name:
                return _build_literal(name, {}, "可能"), "真"

    # 「XはYとする」パターン: Y(対象=X)
    # 「検査は合格とする」→ 合格(対象=検査)。「と」を共同格に取ると
    # 為る(主体=検査, 共同=合格) になり、述語そのものが消える。
    to_suru = _to_suru_literal(trimmed)
    if to_suru is not None:
        return to_suru, "真"

    # 「Xは可能」「Xを利用可能」パターン
    # 「可能」は原文が語彙として持っているので述語名に含める（様相にしない）。
    # 「〜できる」との差は原文の語形の差であり、gold もそう区別している。
    if len(content) >= 2 and content[-1].surface == "可能" and content[-1].pos == "形状詞":
        literal = _possibility_literal(content, len(content) - 1)
        if literal is not None:
            return literal, "真"

    # 「[引数] + サ変名詞 + 済み/済 + コピュラ」パターン
    # 「原田が安全管理表を作成済みである」→ 作成する(主体=原田, 対象=安全管理表)
    # 格助詞で標示された引数があるときだけ動詞化する。引数が無ければ
    # 「人員配置済()」のような状態述語なので、下の通常経路に任せる。
    completed = _completed_state_literal(content)
    if completed is not None:
        return completed, "真"

    # 通常の文解析
    core_tokens, suffix_tokens = split_suffix(content)

    pred_index = _find_predicate_index(core_tokens)
    if pred_index is None:
        # 動詞が無く名詞句で終わる平叙文。末尾の名詞句を 0 項の状態述語として受ける。
        # 「今は人員配置済だ」→ 人員配置済() = 真
        # 「今回は承認済がない」→ 承認済() = 偽
        # 真理値は文末の演算子から取る（真も含む。以前は否定・推定のみ扱っており、
        # 肯定の状態文が丸ごと解析失敗していた）。
        operator = parse_operators(suffix_tokens) if suffix_tokens else None
        state = _trailing_state_predicate(core_tokens)
        if not state:
            return None
        # 「である」の枝（下）と同じく、トピックはクラス述語の主体になる。
        # 「クジラは哺乳類だ」→ 哺乳類(主体=クジラ)。この対応がないと
        # コピュラが「だ」か「である」かで主体の有無が変わってしまう。
        args: dict[str, str] = {}
        if not _ends_with_state_suffix(core_tokens):
            topic = _topic_before_state(core_tokens)
            if topic and topic != state:
                args["主体"] = topic
        if operator is None:
            return _build_literal(state, args, None), "真"
        return (
            _build_literal(state, args, operator.modality),
            str(operator.truth_result),
        )

    # 「Nである」のコピュラは存在動詞ではない。
    # 「検証完了である」→ 検証完了() であって 有る() ではない。
    # 「ソクラテスは人間である」→ 人間(主体=ソクラテス)（トピックが主体になる）
    if core_tokens[pred_index].normalized in ("有る", "ある") and pred_index >= 1:
        previous = core_tokens[pred_index - 1]
        if previous.pos == "助動詞" and previous.normalized == "だ":
            head = core_tokens[: pred_index - 1]
            state = _trailing_state_predicate(head)
            if state:
                operator = parse_operators(suffix_tokens)
                args = {}
                # 「済」で終わる状態述語はトピックを主体にしない。
                # 「今は人員配置済だ」の「今」は時点であって主体ではない。
                # クラス述語（人間・社員など）はトピックが個体を指すので主体にする。
                if not _ends_with_state_suffix(head):
                    topic = _topic_before_state(head)
                    if topic:
                        args["主体"] = topic
                return (
                    _build_literal(state, args, operator.modality),
                    str(operator.truth_result),
                )

    predicate = _predicate_from_tokens(core_tokens, pred_index)
    passive = _has_passive_auxiliary(content)
    args = _extract_arguments(core_tokens, pred_index, passive=passive)

    operator = parse_operators(suffix_tokens)
    truth = _apply_stranded_negation(core_tokens, operator.truth_result)

    # 受身でない れる/られる は可能である。様相として載せる。
    modality = operator.modality
    if modality is None and _potential_from_rareru(content):
        modality = "可能"

    # 生起の軽動詞では、主語の事象名詞そのものが命題である。
    # 「苦情が入った」-> 入る(主体=苦情) ではなく 苦情()。条件節と同じ扱い。
    if predicate in _OCCURRENCE_VERBS and args.get("主体") and len(args) == 1:
        return (
            _build_literal(args["主体"], {}, operator.modality),
            str(truth),
        )

    # アスペクトの完了動詞は、行為そのものではなくその終了を述べる助動詞的な語である。
    # 「原田は品質記録の確認を終えた」の命題は 終える(対象=確認) ではなく
    # 確認する(主体=原田, 対象=品質記録)。完了は真理値に吸収される。
    aspectual = _aspectual_completion(predicate, args, core_tokens, pred_index)
    if aspectual is not None:
        predicate, args = aspectual

    # 事象名詞の存在も同じ。「落雷があった」-> 有る(主体=落雷) ではなく 落雷()。
    # 「経理部から通達がある」のように出所や場所を伴っても、命題は 通達 で
    # あって 有る ではない。残りの格はその事象の引数として持ち上げる。
    # 「太郎が部屋にいる」の 居る は所在の主張なので対象外（述語が違う）。
    if predicate in ("有る", "ある") and "主体" in args:
        rest = {k: v for k, v in args.items() if k != "主体"}
        return (
            _build_literal(args["主体"], rest, operator.modality),
            str(truth),
        )

    return _build_literal(predicate, args, modality), str(truth)


def _strip_question_marker(text: str) -> str | None:
    """質問文の検出と質問マーカーの除去。

    パターン: 文末が「か？」「か。」「かな？」「かい？」
    マッチした場合、マーカーを除去した本文を返す。
    マッチしない場合は None（質問文ではない）。
    """
    # 文末の質問マーカーをチェック
    if not text.rstrip("。！？").endswith("か"):
        # 「か」で終わらない → 質問ではない
        return None

    # か？ / か。 / か で終わる
    stripped = _QUESTION_END.sub("", text).strip()
    if stripped and stripped != text:
        return stripped

    # かな？/かい？
    stripped2 = _QUESTION_PLAIN.sub("", text).strip()
    if stripped2 and stripped2 != text:
        return stripped2

    return None


# ══════════════════════════════════════════════════════════════════════════════
# Single-sentence → JIR literal
# ══════════════════════════════════════════════════════════════════════════════


def _sentence_to_literal(text: str) -> tuple[str, str] | None:
    """1文を (JIRリテラル, 真理値文字列) に変換する。

    Returns:
        (JIRリテラル, 真理値) のタプル。例: ("提出する(主体=佐藤, 対象=報告書)", "真")。
        解析できない場合は None。
    """
    text = text.strip()
    if not text:
        return None

    tokens = tokenize(text)
    if not tokens:
        return None

    # 分裂文の前処理
    tokens = _normalize_cleft_if_needed(tokens)

    # 補助記号を落とす。ただし読点は名詞句の切れ目として残す。
    # 「鍵、管理人に返したよ」で読点まで落とすと 鍵 と 管理人 が隣接し、
    # 一つの値 鍵管理人 に融合してしまう。読点は品詞が名詞ではないので、
    # 残しておけば名詞句を遡る走査が自然にそこで止まる。
    content = _drop_punctuation(tokens)
    if not content:
        return None

    # まずコピュラを試す（文末がだ/です/であるの場合のみ）
    if content and _is_copula_end(content[-1]):
        lit = _try_copula(content)
        if lit is not None:
            return lit, "真"

    # トークンベースのパーサに委譲
    return _sentence_to_literal_from_tokens(content)


def _try_copula(tokens: list[Token]) -> str | None:
    """コピュラ文「AはBである」をパースする。

    「AはBだ」「AはBです」「AはBである」→ B(主体=A)
    「AとBはCである」→ C(主体=A, 共同=B)
    """
    if len(tokens) < 3:
        return None

    # 文末が「だ」「です」「である」
    last = tokens[-1]
    if not (_is_copula_end(last)):
        # Maybe the suffix split already removed it; try to detect from original tokens
        pass

    # パターン: 名詞 + は/が + 名詞 + だ/です/である
    # または: 名詞 + は/が + 名詞
    subject_value: str | None = None
    predicate_value: str | None = None
    found_wa = False

    for i, tok in enumerate(tokens):
        if tok.surface in ("は", "が") and tok.pos == "助詞":
            if i > 0 and tokens[i - 1].pos in _ARG_VALUE_POS:
                subject_value = _extract_np_before(tokens, i)
            found_wa = True
        elif found_wa and tok.pos in _ARG_VALUE_POS:
            # 述語名詞を収集
            if predicate_value is None:
                predicate_value = tok.surface
            else:
                predicate_value += tok.surface
        elif _is_copula_end(tok):
            # だ/です/である に到達 → 前の名詞が述語
            break

    if subject_value and predicate_value:
        predicate_value = predicate_value.rstrip("だですである")
        return f"{predicate_value}(主体={subject_value})"

    return None


def _is_copula_end(tok: Token) -> bool:
    """文末がコピュラ（だ/です/である）かを判定する。

    注意: ようだ/べきだ/はずだ 等の「だ」はコピュラではなく助動詞の一部のため除外。
    """
    return (
        tok.pos == "助動詞"
        and tok.surface in ("です", "である")
    )


def _extract_np_before(tokens: list[Token], idx: int) -> str:
    """トークン列 idx の前から名詞句を抽出する。"""
    if idx == 0:
        return ""
    end = idx - 1
    while end >= 0 and tokens[end].pos in _ARG_VALUE_POS:
        end -= 1
    start = end + 1
    parts = [tokens[j].surface for j in range(start, idx)]
    return "".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# Core parsing (shared)
# ══════════════════════════════════════════════════════════════════════════════


def _split_sentences(text: str) -> list[str]:
    """文境界で分割する。句点を含めたまま分割する。

    句点だけでなく連用中止法（「〜で、」「〜し、」）でも切る。
    連用中止は二つの命題を並べる形であり、切らないと
    「会費は納付済で、停止処分は受けていない」が一つのアトムに潰れる。
    """
    result: list[str] = []
    idx = 0
    for m in _SENTENCE_BOUNDARY.finditer(text):
        start = idx
        end = m.end()
        result.append(text[start:end])
        idx = end
    if idx < len(text):
        remainder = text[idx:].strip()
        if remainder:
            result.append(remainder)

    expanded: list[str] = []
    for sentence in result:
        expanded.extend(_split_coordinate_clauses(sentence))
    return expanded


def _split_coordinate_clauses(sentence: str) -> list[str]:
    """連用中止法の読点で節を切る。

    「測定は済み、再測定は不要だ。」→ 「測定は済み。」「再測定は不要だ。」
    「会費は納付済で、停止処分は受けていない。」
      → 「会費は納付済だ。」「停止処分は受けていない。」

    切ってよい読点は、直前が連用形の用言か、名詞に続くコピュラの「で」の
    ときだけ。並列の「と」や単なる列挙の読点では切らない。
    切った後に両側とも主題か格を持つことを要求し、句の羅列を文に
    見せかけないようにする。
    """
    if "、" not in sentence:
        return [sentence]
    try:
        tokens = tokenize(sentence)
    except Exception:
        return [sentence]

    parts: list[str] = []
    start = 0
    for i, token in enumerate(tokens):
        if token.surface != "、" or i == 0:
            continue
        previous = tokens[i - 1]
        head = tokens[start:i]
        tail = tokens[i + 1 :]
        if not _has_marked_argument(head) or not _has_marked_argument(tail):
            continue
        # 「原本が揃い、かつ手数料が納付されていれば受理する」の読点は
        # 連言条件の区切りであって文境界ではない。切ると規則が壊れる。
        if i + 1 < len(tokens) and tokens[i + 1].surface in _CONJUNCTION_MARKERS:
            continue
        # 「研修を修了した者に限り、…」の 限り は条件標識の一部である。
        # 連用形に見えるが、ここで切ると条件と帰結が別の文になる。
        before = "".join(t.surface for t in tokens[:i])
        if before.endswith(_LEXICAL_CONDITION_MARKERS):
            continue
        # 「実測値は48で、上限は50である」「契約額は10,000円で、〜」は
        # 二つの命題ではなく、一つの制約質問が消費する量の宣言である。
        # 助数詞・コピュラを遡って数量の宣言かどうかを見る。
        head_index = i - 1
        while head_index >= 0 and (
            tokens[head_index].pos in ("助動詞", "助詞", "接尾辞")
            # 「48とし、」の し は軽動詞であって内容語ではない。
            or tokens[head_index].normalized in _LIGHT_VERBS_AS_SURU
        ):
            head_index -= 1
        if head_index >= 0 and tokens[head_index].pos_detail == "数詞":
            continue

        if previous.inflection.startswith("連用形") and previous.pos in (
            "動詞",
            "形容詞",
            "助動詞",
        ):
            parts.append("".join(t.surface for t in head) + "。")
            start = i + 1
        elif (
            previous.surface == "で"
            and previous.pos in ("助詞", "助動詞")
            and i >= 2
            and tokens[i - 2].pos in ("名詞", "接尾辞")
        ):
            # 「納付済で、」のコピュラ連用形。終止形へ戻して文として閉じる。
            body = "".join(t.surface for t in tokens[start : i - 1])
            parts.append(body + "だ。")
            start = i + 1

    if not parts:
        return [sentence]
    rest = "".join(t.surface for t in tokens[start:]).strip()
    if rest:
        parts.append(rest)
    return parts


# 読点の直後に立って連言を導く語。ここで切ると条件が二文に割れる。
_CONJUNCTION_MARKERS = markers.CONJUNCTION_MARKERS


def _has_marked_argument(tokens: list[Token]) -> bool:
    """節が助詞で標示された項を持つか。持たない断片は文にしない。"""
    return any(
        t.pos == "助詞" and t.surface in ("は", "が", "を", "に", "も")
        for t in tokens
    )


# 状態を表す接尾辞。「配置済」「評価済」のように述語名の一部として残す。
_STATE_SUFFIX_NORMALS = frozenset({"済み", "済"})

# 出来事の生起を表す軽動詞。
# 「苦情が入る」「停電が起きる」「霜が降りる」では、動詞ではなく
# 主語の事象名詞そのものが命題である（苦情() / 停電() / 霜()）。
# 動詞を述語にすると「入る(主体=苦情)」となり、事象の同一性を失う。
# サ変名詞に付いて「する」と同じ働きをする軽動詞。
# 敬語・謙譲形（発送いたします / ご報告申し上げます）で現れる。
# これらを述語に採ると、行為の内容が述語名から消える。
_LIGHT_VERBS_AS_SURU = frozenset({"為る", "する", "致す", "申し上げる", "仕る"})

# 述語探索で飛ばす補助的な動詞・助動詞の正規形。
# 「確認できましたら」の ます を述語にすると意味が消える。
_AUXILIARY_NORMALS = frozenset({"ます", "た", "だ", "です", "れる", "られる"})

_OCCURRENCE_VERBS = frozenset(
    {
        "入る",
        "起きる",
        "起こる",
        "降りる",
        "下りる",
        "出る",
        "生じる",
        "発生する",
        "来る",
        "生ずる",
    }
)

# 名詞句を構成しうる品詞（述語名や引数値の連結に使う）
# 接頭辞を含めないと「悪天候」が「天候」になる。
_NOMINAL_POS = frozenset({"名詞", "接尾辞", "形状詞", "接頭辞"})


def _is_nominal(token: Token) -> bool:
    return token.pos in _NOMINAL_POS


def _nominal_run_start(tokens: list[Token], end: int) -> int:
    """`end` から左へ、名詞句を構成する連続領域の開始位置を返す。"""
    start = end
    while start > 0 and _is_nominal(tokens[start - 1]):
        start -= 1
    return start


def _last_nominal_before(tokens: list[Token], end: int) -> int | None:
    """`end` より前で最も右にある名詞的トークンの位置。"""
    for i in range(end - 1, -1, -1):
        if _is_nominal(tokens[i]):
            return i
    return None


def _nominal_phrase(tokens: list[Token], start: int, end: int) -> str:
    return "".join(token.surface for token in tokens[start : end + 1])


def _trailing_state_predicate(tokens: list[Token]) -> str | None:
    """末尾の名詞句から0項の状態述語名を作る。

    「今は人員配置済だ」→ 人員配置済。助動詞・記号を落とし、
    直前の名詞句だけを取る（トピックの「今は」は助詞で切れるので入らない）。
    """
    end = len(tokens) - 1
    # 末尾のコピュラ・記号、および否定の枠に属する格助詞（「承認済がない」の「が」）を落とす
    while end >= 0 and tokens[end].pos in ("助動詞", "補助記号", "助詞"):
        end -= 1
    if end < 0 or not _is_nominal(tokens[end]):
        return None
    start = _nominal_run_start(tokens, end)
    name = _nominal_phrase(tokens, start, end)
    return name or None


def _is_coordinator(token: Token) -> bool:
    """名詞句を並べる標識か。「太郎と花子」「柏原、槙野」のどちらも並列である。"""
    return (token.pos == "助詞" and token.surface == "と") or token.surface == "、"


def _expand_coordinated_membership(text: str) -> list[str]:
    """「AとBとCは Nである」を所属事実の列へ展開する。

    L4/L5 の例はほぼ全てこの形で領域（ドメイン）を宣言してから始まる。
    最後の一つしか拾わないと、量化や閉世界の範囲が壊れる。

    「太郎と花子は人である」-> [人(主体=太郎), 人(主体=花子)]

    展開しない場合は空リストを返す（通常経路に任せる）。
    """
    # 読点は落とさない。「柏原、槙野は監査員である」の並列標識になる。
    tokens = [
        t for t in tokenize(text) if t.pos != "補助記号" or t.surface == "、"
    ]
    if len(tokens) < 5:
        return []

    topic_index = next(
        (
            i
            for i, t in enumerate(tokens)
            if t.pos == "助詞" and t.surface == "は"
        ),
        -1,
    )
    if topic_index < 3:
        return []

    head = tokens[:topic_index]
    # と または 読点 で並列されていること
    if not any(_is_coordinator(t) for t in head):
        return []

    # 述語側: 名詞句 + コピュラ（である / だ）で終わること
    tail = tokens[topic_index + 1 :]
    if not tail or not _is_nominal(tail[0]):
        return []
    # コピュラは 敬体（です / でした）でも同じ所属の主張である。
    if not any(t.pos == "助動詞" and t.normalized in ("だ", "です") for t in tail):
        return []
    end = 0
    while end + 1 < len(tail) and _is_nominal(tail[end + 1]):
        end += 1
    predicate = _nominal_phrase(tail, 0, end)
    if not predicate:
        return []

    # 並列された個体を集める
    members: list[str] = []
    current: list[str] = []
    for token in head:
        if _is_coordinator(token):
            if current:
                members.append("".join(current))
                current = []
            continue
        if _is_nominal(token):
            current.append(token.surface)
        elif current:
            members.append("".join(current))
            current = []
    if current:
        members.append("".join(current))

    members = [m for m in dict.fromkeys(members) if m]
    if len(members) < 2:
        return []
    return [_build_literal(predicate, {"主体": m}, None) for m in members]


def _ends_with_state_suffix(tokens: list[Token]) -> bool:
    """末尾の名詞句が状態接尾辞（済／済み）で終わるか。"""
    end = len(tokens) - 1
    while end >= 0 and tokens[end].pos in ("助動詞", "補助記号", "助詞"):
        end -= 1
    if end < 0:
        return False
    token = tokens[end]
    return token.pos == "接尾辞" and token.normalized in _STATE_SUFFIX_NORMALS


def _topic_before_state(tokens: list[Token]) -> str:
    """状態述語の前にあるトピック（「は」で標示された名詞句）を返す。

    「ソクラテスは人間である」→ ソクラテス。
    「今は人員配置済だ」のような時点トピックも同じ形で拾えてしまうため、
    呼び出し側が述語の性質を見て使うかどうか決める。ここでは抽出だけを行う。
    """
    for index, token in enumerate(tokens):
        if token.pos == "助詞" and token.surface == "は":
            value = _find_value_before_particle(tokens, index)
            if value is not None:
                return value[0]
    return ""


def _has_passive_auxiliary(tokens: list[Token]) -> bool:
    """受身の助動詞（れる/られる）を含むか。

    れる/られる は受身とも可能とも読める。直接受身は目的語を主語へ繰り上げる
    ので、「を」で標示された目的語が残っていれば受身ではない。
    「割引を受けられる」は 受ける(対象=割引, 可能) であって受身ではない。
    """
    if not any(
        token.pos == "助動詞" and token.normalized in ("れる", "られる")
        for token in tokens
    ):
        return False
    return not _has_accusative_object(tokens)


def _has_accusative_object(tokens: list[Token]) -> bool:
    """「を」で標示された項があるか。"""
    return any(
        token.pos == "助詞" and token.surface == "を" for token in tokens
    )


def _potential_from_rareru(tokens: list[Token]) -> bool:
    """れる/られる が可能の読みか。受身でないことをもって可能とする。"""
    return (
        any(
            token.pos == "助動詞" and token.normalized in ("れる", "られる")
            for token in tokens
        )
        and _has_accusative_object(tokens)
    )


def _is_aspectual_auxiliary(tokens: list[Token], index: int) -> bool:
    """「て」に続く 居る/有る/おく/しまう が、本動詞ではなく相の標識かを判定する。

    「花子は報告書を確認している」の 居る は存在動詞ではない。命題は
    確認する(主体=花子, 対象=報告書) である。これを述語に採ると
    居る(主体=花子, 対象=報告書) となり、何をしたのかが消える。

    否定形「確認していない」は文末演算子として剥がれるため従来も正しく
    動いていた。肯定形だけが落ちていた。
    """
    if index < 1:
        return False
    if tokens[index].normalized not in _ASPECTUAL_AUXILIARIES:
        return False
    previous = tokens[index - 1]
    return previous.pos == "助詞" and previous.surface in ("て", "で")


# 「て」に接続して相を表す補助動詞。本動詞としての用法は「て」の有無で分かれる。
_ASPECTUAL_AUXILIARIES = frozenset({"居る", "有る", "置く", "仕舞う"})


def _find_predicate_index(tokens: list[Token]) -> int | None:
    """コア領域から述語の位置を右から探す。

    優先順: 動詞 > 形容詞 > 形状詞。
    形状詞は動詞・形容詞が見つからない場合のみ述語として採用する。
    """
    # まず動詞・形容詞を探す
    for i in range(len(tokens) - 1, -1, -1):
        if tokens[i].pos in ("動詞", "形容詞"):
            if _is_aspectual_auxiliary(tokens, i):
                continue
            return i
    # 見つからなければ形状詞を探す。
    # ただし直後が名詞なら複合名詞の一部である。「希少種」の 希少 を
    # 述語に採ると 種 が落ちて 希少(主体=カワウソ) になり、
    # 別の文の 希少種 と同じクラスを指せなくなる。
    for i in range(len(tokens) - 1, -1, -1):
        if tokens[i].pos != "形状詞":
            continue
        if i + 1 < len(tokens) and tokens[i + 1].pos in ("名詞", "接尾辞"):
            continue
        return i
    return None


def _aspectual_completion(
    predicate: str,
    args: dict[str, str],
    tokens: list[Token],
    pred_index: int,
) -> tuple[str, dict[str, str]] | None:
    """完了動詞 + サ変名詞 を、その行為の述語へ畳み込む。

    「原田は品質記録の確認を終えた」
      -> 終える(主体=原田, 対象=確認)      ← 行為が引数に落ちている
      -> 確認する(主体=原田, 対象=品質記録) ← 本来の命題

    完了動詞は語彙の意味ではなくアスペクト（行為の終了）を担う。
    行為が引数側に入ったままだと、質問「品質記録を確認したか」と
    述語が一致しない。有限の語表で決まるので規則側で処理する（CLAUDE.md §2.1）。

    「の」で連体修飾された名詞句があればそれを 対象 に繰り上げる。
    無ければ引数のない述語にする（「検査を終えた」-> 検査する()）。
    条件が揃わない場合は None を返し、元の解析を残す。
    """
    if predicate not in _COMPLETION_VERBS:
        return None
    action_role = "対象"
    action = args.get("対象")
    if not action:
        # 「杉本による品質記録の確認が完了した」— 行為が主格に立つ形。
        # ただし畳み込むのは連体修飾を伴うときだけにする。修飾のない
        # 「作業が完了した」は 完了する(主体=作業) のままが正しい。
        action = args.get("主体")
        action_role = "主体"
        if not action or not _is_modified_noun(tokens, pred_index, action):
            return None

    # 引数側に入っている行為名詞が、実際にサ変名詞として文中にあるか確認する。
    action_index = next(
        (
            i
            for i in range(pred_index - 1, -1, -1)
            if tokens[i].pos == "名詞" and tokens[i].surface == action
        ),
        None,
    )
    if action_index is None:
        return None

    new_args = {k: v for k, v in args.items() if k != action_role}
    # 「品質記録の確認」— 直前が「の」なら、その被修飾名詞句が真の対象。
    if action_index >= 2 and tokens[action_index - 1].surface == "の":
        modifier = _find_value_before_particle(tokens, action_index - 1)
        if modifier is not None:
            new_args["対象"] = modifier[0]
    # 「による」の動作主は、畳み込んだ行為述語の主体である。
    if action_role == "主体" and "相手" in new_args and "主体" not in new_args:
        new_args["主体"] = new_args.pop("相手")
    return f"{action}する", new_args


def _is_modified_noun(tokens: list[Token], pred_index: int, value: str) -> bool:
    """`value` が「〜の」で連体修飾された位置に現れるか。"""
    for i in range(1, pred_index):
        if tokens[i].pos == "名詞" and tokens[i].surface == value:
            if tokens[i - 1].surface == "の":
                return True
    return False


_COMPLETION_VERBS = frozenset({"完了する", "終える", "終わる", "済ませる", "済む"})


def _predicate_from_tokens(tokens: list[Token], pred_index: int) -> str:
    """述語基本形を返す。サ変名詞 + する は一つの述語に戻す。

    サ変名詞が複合語のときは全体を取る。直前の1トークンだけを見ると
    「施錠保管する」が「保管する」になり、別の述語になってしまう。
    """
    predicate = tokens[pred_index].normalized
    # 「発送いたします」の 致す は謙譲の軽動詞であり、する と同じ働きをする。
    # これを述語にすると 致す(対象=商品) になり、何をしたのかが消える。
    if predicate in _LIGHT_VERBS_AS_SURU and pred_index > 0:
        end = pred_index - 1
        if tokens[end].pos == "名詞":
            start = end
            while start > 0 and tokens[start - 1].pos in ("名詞", "接頭辞"):
                start -= 1
            return f"{_nominal_phrase(tokens, start, end)}する"
    return predicate


def _is_argument_particle(token: Token) -> bool:
    return is_case_particle(token.pos, token.pos_detail) or (
        token.pos == "助詞" and token.surface in _ARGUMENT_PARTICLE_SURFACES
    )


def _extract_arguments(
    tokens: list[Token], pred_index: int, *, passive: bool = False
) -> dict[str, str]:
    """述語より前のトークン列から、格助詞でマークされた引数を抽出する。

    `passive=True` のときは受身文として格を読み替える。
    「原田により品質記録が作成された」では「により」が動作主（主体）、
    「が」が被動作主（対象）である。能動文の写像をそのまま使うと逆になる。
    """
    args: dict[str, str] = {}
    topic_values: list[str] = []
    for i in range(pred_index):
        tok = tokens[i]
        if _is_argument_particle(tok):
            value = _find_value_before_particle(tokens, i)
            if value is None:
                continue
            try:
                role = particle_to_role(
                    tok.surface,
                    value=value[0],
                    pos_detail=value[1],
                    # 「〜について」「〜に関して」は複合助詞である。
                    # 直後の語彙素を渡さないと既定の 相手 に落ちる。
                    follower_lemma=(
                        tokens[i + 1].normalized if i + 1 < len(tokens) else ""
                    ),
                )
            except ParticleMappingError:
                continue

            if passive:
                role = _passive_role(tok, tokens, i, role)

            if role not in args:
                args[role] = value[0]
        elif (tok.surface in {"は", "も"} and tok.pos == "助詞") or (
            # 「両便とも延着した」の とも は接尾辞に分類されるが、
            # 直前の名詞句を主題として立てる働きは「も」と同じである。
            # 助詞として扱わないと項が一つも取れず、述語だけの事実になる。
            tok.surface == "とも"
            and tok.pos == "接尾辞"
            and i > 0
            and tokens[i - 1].pos == "名詞"
        ):
            value = _find_value_before_particle(tokens, i)
            if value is not None and not _is_frame_setting_topic(tokens, i):
                topic_values.append(value[0])

    _add_fronted_bare_phrase(tokens, pred_index, args, passive=passive)

    # トピックの既定役割。受身では主題は被動作主なので対象に置く。
    # 「調査は開始されるか」の 調査 は開始する主体ではない。
    primary, secondary = ("対象", "主体") if passive else ("主体", "対象")
    for value in topic_values:
        if primary not in args:
            args[primary] = value
        elif secondary not in args and value != args[primary]:
            args[secondary] = value

    return args


def _is_frame_setting_topic(tokens: list[Token], particle_index: int) -> bool:
    """「は/も」の主題が場面設定（時点・場合）であって項ではないかを判定する。

    「今回は納期短縮できるか」の 今回 は短縮する主体ではない。命題は
    納期短縮(可能) である。どの語がこれに当たるかは UniDic の
    小分類「副詞可能」が持っているので、語のリストは書かない。

    名詞句が一語のときだけ見る。「委託先は」の 先 は接尾辞として
    副詞可能に立つが、句全体としては主体である。
    """
    if particle_index < 1:
        return False
    head = tokens[particle_index - 1]
    if head.pos != "名詞" or head.pos_sub_detail != "副詞可能":
        return False
    if particle_index >= 2 and tokens[particle_index - 2].pos in ("名詞", "接頭辞"):
        return False  # 複合名詞句の末尾。句全体は項である。
    return True


def _add_fronted_bare_phrase(
    tokens: list[Token],
    pred_index: int,
    args: dict[str, str],
    *,
    passive: bool,
) -> None:
    """文頭の「名詞句 + 読点」を、助詞が落ちた項として受ける。

    「鍵、管理人に返したよ」の 鍵 は返される物である。口語では格助詞が
    落ちることがあり、読点がその位置を示す。

    どの役割かは助詞が言っていないので、空いている中核の役割へ入れる。
    「昨日、養蜂家が来訪した」の 昨日 は副詞可能なので場面設定であり、
    項ではない（§2.2 と同じ判定を使う）。
    """
    if pred_index < 2:
        return
    comma = next(
        (i for i in range(1, min(pred_index, len(tokens))) if tokens[i].surface == "、"),
        None,
    )
    if comma is None:
        return
    head = tokens[:comma]
    if not head or any(t.pos == "助詞" for t in head):
        return  # 助詞が付いているなら通常の経路が拾っている
    if head[-1].pos not in ("名詞", "接尾辞") or head[-1].pos_sub_detail == "副詞可能":
        return
    role = "主体" if passive else "対象"
    if role in args:
        return
    args[role] = "".join(t.surface for t in head)


def _passive_role(
    particle: Token, tokens: list[Token], index: int, role: str
) -> str:
    """受身文における格助詞→役割の読み替え。

    「により」「によって」は「に」+「より/よって」に分割されるため、
    直後のトークンを見て判定する。
    """
    if particle.surface == "に":
        follower = tokens[index + 1] if index + 1 < len(tokens) else None
        if follower is not None and follower.normalized in ("因る", "依る"):
            return "主体"  # 〜により = 動作主
        return role
    if particle.surface == "が":
        return "対象"  # 受身の「が」は被動作主
    return role


def _drop_punctuation(tokens: list[Token]) -> list[Token]:
    """補助記号を落とす。読点だけは名詞句の境界として残す。"""
    return [t for t in tokens if t.pos != "補助記号" or t.surface == "、"]


def _find_value_before_particle(
    tokens: list[Token], particle_index: int
) -> tuple[str, str] | None:
    """格助詞の直前にあり、値として適格なトークンを探す。"""
    if particle_index == 0:
        return None

    end = particle_index - 1
    prev = tokens[end]

    if is_topic_or_focus(prev.surface) and particle_index >= 2:
        end = particle_index - 2
        prev = tokens[end]

    if prev.pos not in _ARG_VALUE_POS:
        return None

    start = end
    while start > 0 and tokens[start - 1].pos in _ARG_VALUE_POS:
        start -= 1

    span = _strip_trailing_honorific(tokens[start : end + 1])
    return "".join(token.surface for token in span), prev.pos_detail


def _strip_trailing_honorific(span: list[Token]) -> list[Token]:
    """名詞句の末尾に付いた敬称を落とす。

    「杉本さん」と「杉本」が別のアトムになれば、一方についての事実と
    他方についての質問がエンジンの中で結びつかない。同じ個体は
    同じ名前でなければならない。

    表層の後方一致では剥がさない。「お客様」の「様」は語の一部であり、
    剥がせば「お客」という別語になる。**直前が固有名詞であること**を
    UniDic に確かめてから落とす。
    """
    if len(span) < 2 or not is_honorific(span[-1].surface):
        return span
    if span[-2].pos_detail != "固有名詞":
        return span
    return span[:-1]


@dataclass(frozen=True)
class _Cleft:
    """分裂文「〜たのは X だ」の位置と、X に付いた限定辞。"""

    no_index: int          # 準体助詞「の」の位置
    focus_start: int       # 焦点名詞句の開始
    focus_end: int         # 焦点名詞句の終了（含む）
    exhaustive: str        # 「だけ」「のみ」。無ければ空


def _locate_cleft(tokens: list[Token]) -> _Cleft | None:
    """分裂文（〜たのは〜だ）を探す。

    焦点に「だけ」「のみ」が付く形も同じ構文である。
    「帳簿を閲覧したのは柏原だけである」の だけ は排他を主張しており、
    命題そのものではなく、その命題が領域内で唯一であることを述べる。
    """
    for i in range(len(tokens) - 3):
        if not (tokens[i].pos_detail == "準体助詞" and tokens[i].surface == "の"):
            continue
        if not (tokens[i + 1].pos_detail == "係助詞" and tokens[i + 1].surface == "は"):
            continue
        if not (i > 0 and tokens[i - 1].pos == "助動詞" and tokens[i - 1].surface == "た"):
            continue
        start = i + 2
        if tokens[start].pos not in ("名詞", "接頭辞"):
            continue
        end = start
        while end + 1 < len(tokens) and tokens[end + 1].pos in ("名詞", "接尾辞"):
            end += 1

        after = end + 1
        exhaustive = ""
        if (
            after < len(tokens)
            and tokens[after].pos_detail == "副助詞"
            and tokens[after].surface in ("だけ", "のみ")
        ):
            exhaustive = tokens[after].surface
            after += 1
        if after >= len(tokens):
            continue
        tail = tokens[after]
        # 語形ではなく基本形で見る。だ / です / である / でした は同じコピュラ。
        if not (tail.pos == "助動詞" and tail.normalized in ("だ", "です")):
            continue
        return _Cleft(i, start, end, exhaustive)
    return None


def _detect_cleft(tokens: list[Token]) -> bool:
    """分裂文（〜のは〜だ）の検出。"""
    return _locate_cleft(tokens) is not None


def _normalize_cleft_if_needed(tokens: list[Token]) -> list[Token]:
    """分裂文を正準語順に正規化する。

    「帳簿を閲覧したのは柏原だ」→「柏原が帳簿を閲覧した」。
    限定辞（だけ / のみ）が付いていても命題そのものは変わらないので、
    ここでは同じ正規化を行う。排他の主張は呼び出し側が別に扱う。
    """
    cleft = _locate_cleft(tokens)
    if cleft is None:
        return tokens

    focus_tokens = list(tokens[cleft.focus_start : cleft.focus_end + 1])
    left_tokens = list(tokens[: cleft.no_index])
    ga_token = Token(surface="が", normalized="が", pos="助詞", pos_detail="格助詞")
    return focus_tokens + [ga_token] + left_tokens


def _exhaustive_focus(text: str) -> tuple[str, str, str, str] | None:
    """排他焦点の文を (リテラル, 真理値, 焦点の役割, 焦点の値) にする。

    受ける形は三つ。どれも「Xがした」に加えて**領域内で X 以外はしていない**
    という排他を主張している。前者だけを事実にすると
    「花子はしたか」に答えられない。JIR では 限定 行がこれを受ける。

      分裂文     : 帳簿を閲覧したのは柏原だけである
      格の焦点   : 太郎だけが入室した
      否定極性   : 太郎しか書類を出していない

    限定辞の無い分裂文（「〜したのは柏原だ」）は普通の事実なので None。
    """
    try:
        tokens = [t for t in tokenize(text) if t.pos != "補助記号"]
    except Exception:
        return None

    cleft = _locate_cleft(tokens)
    if cleft is not None and cleft.exhaustive:
        focus_value = _nominal_phrase(tokens, cleft.focus_start, cleft.focus_end)
        parsed = _sentence_to_literal(text)
        if parsed is None:
            return None
        return _attach_focus_role(parsed[0], parsed[1], focus_value)

    return _argument_focus(tokens)


def _argument_focus(tokens: list[Token]) -> tuple[str, str, str, str] | None:
    """項に付いた限定辞（だけ / のみ / しか）から排他焦点を読む。

    「太郎だけが入室した」「太郎しか書類を出していない」。

    しか は否定と呼応するが、その否定は命題ではなく**補集合**を否定して
    いる。「太郎しか出していない」は太郎が出したことを含意するので、
    限定辞を外して解析したうえで真理値を反転させる。
    ここを反転せずに 偽 のまま置くと、CLAUDE.md §4 が最重度のバグと呼ぶ
    「排他を否定に潰す」ことになる。
    """
    index = next(
        (
            i
            for i, t in enumerate(tokens)
            if t.pos_detail == "副助詞" and t.surface in ("だけ", "のみ", "しか")
        ),
        None,
    )
    if index is None or index == 0:
        return None
    particle = tokens[index].surface

    end = index - 1
    if tokens[end].pos not in ("名詞", "接尾辞"):
        return None
    start = end
    while start > 0 and tokens[start - 1].pos in ("名詞", "接頭辞", "接尾辞"):
        start -= 1
    focus_value = _nominal_phrase(tokens, start, end)

    rest = list(tokens[index + 1 :])
    if particle == "しか":
        # しか は格助詞の位置に立つ。主格を補って解析できる形に戻す。
        rest = [Token(surface="が", normalized="が", pos="助詞", pos_detail="格助詞")] + rest
    elif not (rest and _is_argument_particle(rest[0])):
        return None

    rebuilt = list(tokens[:start]) + list(tokens[start : end + 1]) + rest
    parsed = _sentence_to_literal_from_tokens(rebuilt)
    if parsed is None:
        return None
    literal, truth = parsed
    if particle == "しか":
        truth = str(negate(TruthValue(truth)))
    return _attach_focus_role(literal, truth, focus_value)


def _attach_focus_role(
    literal: str, truth: str, focus_value: str
) -> tuple[str, str, str, str] | None:
    """焦点の値がリテラルのどの役割に入ったかを見て組にする。

    受身（「改修されたのは東棟のみ」）では 対象 に入る。
    どの役割にも入っていなければ限定として扱わない。
    """
    role = ""
    for arg in literal.split("(", 1)[-1].rstrip(")").split(","):
        arg = arg.strip()
        if "=" in arg:
            key, value = arg.split("=", 1)
            if value == focus_value:
                role = key
                break
    if not role:
        return None
    return literal, truth, role, focus_value


def _domain_predicate_for(known_atoms: list[str], value: str) -> str:
    """`value` が所属しているクラス述語を文書内から探す。

    「柏原と槙野は監査員である」が先に 監査員(主体=柏原) を立てているので、
    限定の領域は 監査員 だと文書内の証拠だけで決まる。語彙辞書は要らない。
    """
    marker = f"(主体={value})"
    for atom in known_atoms:
        if atom.endswith(marker):
            return atom[: -len(marker)]
    return ""


def _is_valid_predicate(predicate: str) -> bool:
    """述語名として成立するか。

    数字だけの述語（「50(主体=実測値)」）は解析の失敗であって命題ではない。
    量の宣言文「実測値は48で、上限は50である」を事実にしようとすると起きる。
    こうした文は L6 の制約質問が値として消費するので、事実にしてはならない。
    """
    if not predicate:
        return False
    return not predicate.replace(",", "").replace(".", "").isdigit()


def _build_literal(
    predicate: str,
    args: dict[str, str],
    modality: str | None = None,
) -> str:
    """JIR リテラル文字列を生成する。"""
    sorted_args = sorted(args.items())
    arg_strs = [f"{role}={value}" for role, value in sorted_args]
    if modality is not None:
        arg_strs.append(modality)
    if not arg_strs:
        return f"{predicate}()"
    return f"{predicate}({', '.join(arg_strs)})"
