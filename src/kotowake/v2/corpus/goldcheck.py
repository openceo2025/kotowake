"""gold JIR の独立検証（eval-set-phaseA-spec §4-6 の検証者 (b)）。

起草者の判断ではなく、**コード上の規則表**を根拠に (input, gold) の整合を検査する。

```text
根拠にするもの:
  nlp/operator_stack.py の文末演算子表   -> 真理値・様相の整合
  nlp/particle_map.py の助詞写像表       -> 役割の妥当性
  入力文字列そのもの                     -> 役割値・数値・日付の出所
```

起草時に「こう書こう」と考えた内容には一切依存しない。したがって
起草者が同一セッションであっても、この検査は独立とみなせる。

**この検査は意味の正しさを保証しない。** 保証するのは
「入力の表層と gold の論理形が食い違っていないこと」だけである。
食い違いを見つけたら、それは gold か入力のどちらかが間違っている。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from ...logic.truth_values import TruthValue

# 文末表現 -> 期待される真理値。operator_stack の表と同じ根拠に立つが、
# 表層文字列で照合する（形態素解析に依存せず、gold 検査として独立に働く）。
_FINAL_FORM_EXPECTATIONS: tuple[tuple[str, TruthValue], ...] = (
    # 不明を主張する形（否定より先に見る。「ない」を含むため）
    ("とは限らない", TruthValue.UNKNOWN),
    ("とは限りません", TruthValue.UNKNOWN),
    ("とは言えない", TruthValue.UNKNOWN),
    ("とは断言できない", TruthValue.UNKNOWN),
    ("判断がつかない", TruthValue.UNKNOWN),
    ("決めかねる", TruthValue.UNKNOWN),
    ("あり得ないとは言えない", TruthValue.UNKNOWN),
    # 推定
    ("とは考えにくい", TruthValue.PRESUMED_FALSE),
    ("まず不可能だろう", TruthValue.PRESUMED_FALSE),
    ("かもしれない", TruthValue.PRESUMED_TRUE),
    ("かもしれません", TruthValue.PRESUMED_TRUE),
    ("に違いない", TruthValue.PRESUMED_TRUE),
    ("に違いありません", TruthValue.PRESUMED_TRUE),
    ("だろう", TruthValue.PRESUMED_TRUE),
    ("おそらく", TruthValue.PRESUMED_TRUE),
    # 二重否定は真（否定より先に照合する）
    ("なかったわけではない", TruthValue.TRUE),
    ("なかったわけではありません", TruthValue.TRUE),
    # 否定
    ("わけではない", TruthValue.FALSE),
    ("わけではありません", TruthValue.FALSE),
    ("ていない", TruthValue.FALSE),
    ("ておりません", TruthValue.FALSE),
    ("なかった", TruthValue.FALSE),
    ("ません", TruthValue.FALSE),
)

# 様相標識 -> 期待される様相。
# 「ものとする」は規程文のコピュラでもあるので義務標識に入れない
# （「差し支えないものとする」は許可であって義務ではない）。
# 撥音便で「て」が「で」になる形（持ち込ん→ではいけません）も拾う
_MODALITY_EXPECTATIONS: tuple[tuple[str, str], ...] = (
    ("てはいけない", "禁止"),
    ("てはいけません", "禁止"),
    ("ではいけない", "禁止"),
    ("ではいけません", "禁止"),
    ("すべきだ", "義務"),
    ("しなければならない", "義務"),
    ("なければならない", "義務"),
)

# 禁止・義務の標識は否定形を含む（「てはいけません」）。
# 真理値検査より先に判定し、該当したら真理値検査を飛ばす。
_MODAL_OVERRIDES_TRUTH: tuple[str, ...] = (
    "てはいけない",
    "てはいけません",
    "ではいけない",
    "ではいけません",
    "なければならない",
    "しなければならない",
)

# 「不可能」を「可能」と読まないための除外
_MODALITY_BLOCKERS: dict[str, tuple[str, ...]] = {
    "可能": ("不可能",),
}

_STATEMENT = re.compile(
    r"^\s*(?P<kind>事実|規則|例外|質問|量化|限定|閉世界)\s+\S+?\s*:\s*(?P<body>.*)$"
)
_LITERAL = re.compile(r"(?P<pred>[^\s(（=|]+)\((?P<args>[^)）]*)\)(?:\s*=\s*(?P<value>\S+))?")
_ROLE_ARG = re.compile(r"(?P<role>[^\s=,]+)\s*=\s*(?P<value>[^,]+)")
_MODALITY_TOKENS = frozenset({"可能", "義務", "禁止"})

# L6 の制約述語。これらを含む文書では、否定形が比較の言い換えに属しうる。
_CONSTRAINT_PREDICATES = frozenset(
    {
        "以下",
        "以上",
        "未満",
        "超過",
        "以前",
        "以後",
        "日数以内",
        "含む",
        "少なくとも",
        "高々",
        "ちょうど",
    }
)

# 役割値の出所検査を免除する難所タイプ（省略・言い換えが仕様上想定される）
_ELISION_RESIDUALS = frozenset(
    {"zero_pronoun", "paraphrase", "unknown_predicate", "normalization"}
)


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace(" ", "")


def is_constructible(predicate: str, normalized_input: str) -> bool:
    """述語名を、入力に現れる断片だけで組み立てられるか。

    「在庫が尽きたとき」から 在庫切れ は作れない（切れ が入力に無い）。
    「視程が回復すれば」から 視程回復 は作れる（視程 と 回復 が両方ある）。

    前者は 尽きる->切れ という同義語辞書を要求しており、
    CLAUDE.md §2.1 が NN 側へ割り当てた残差である。
    residual_type を none にしてはならない。

    貪欲に最長一致で切り出す。すべて切り出せれば構成可能。
    """
    remaining = re.sub(r"(する|した|される|できる)$", "", predicate.strip())
    if not remaining:
        return True
    position = 0
    while position < len(remaining):
        matched_length = 0
        for length in range(len(remaining) - position, 0, -1):
            piece = remaining[position : position + length]
            if len(piece) == 1 and not re.match(r"[一-龥]", piece):
                # 仮名 1 文字は活用の残りとみなして飛ばす
                matched_length = 1
                break
            if piece in normalized_input:
                matched_length = length
                break
        if matched_length == 0:
            return False
        position += matched_length
    return True


def _shares_material(predicate: str, normalized_input: str) -> bool:
    """述語名が入力と語彙的な素材を共有しているか。

    漢字二字（一字語なら一字）の単位で照合する。
    「承認済」は 承認/認済 のいずれかが入力にあれば通る。
    素材が一片も無いものだけを落とす、意図的に緩い検査。
    """
    kanji_runs = re.findall(r"[一-龥]+", predicate)
    if not kanji_runs:
        return True  # 仮名・英数のみの述語は対象外
    for run in kanji_runs:
        if len(run) == 1:
            if run in normalized_input:
                return True
            continue
        for index in range(len(run) - 1):
            if run[index : index + 2] in normalized_input:
                return True
    return False


@dataclass(frozen=True)
class GoldIssue:
    example_id: str
    kind: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.example_id}] {self.kind}: {self.detail}"


@dataclass(frozen=True)
class GoldCheckReport:
    checked: int = 0
    issues: tuple[GoldIssue, ...] = ()

    @property
    def clean(self) -> bool:
        return not self.issues

    def by_kind(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for issue in self.issues:
            counts[issue.kind] = counts.get(issue.kind, 0) + 1
        return dict(sorted(counts.items()))

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "issue_count": len(self.issues),
            "by_kind": self.by_kind(),
            "issues": [
                {"id": i.example_id, "kind": i.kind, "detail": i.detail}
                for i in self.issues
            ],
        }


def _parse_literals(jir_text: str) -> list[tuple[str, str, dict[str, str], list[str], str]]:
    """JIR から (文種別, 述語, 役割, 様相, 真理値) を取り出す。"""
    out = []
    for line in jir_text.splitlines():
        matched = _STATEMENT.match(line)
        if not matched:
            continue
        kind = matched.group("kind")
        body = matched.group("body")
        for literal in _LITERAL.finditer(body):
            roles: dict[str, str] = {}
            modality: list[str] = []
            for chunk in literal.group("args").split(","):
                chunk = chunk.strip()
                if not chunk:
                    continue
                arg = _ROLE_ARG.match(chunk)
                if arg:
                    roles[arg.group("role").strip()] = arg.group("value").strip()
                elif chunk in _MODALITY_TOKENS:
                    modality.append(chunk)
            out.append(
                (kind, literal.group("pred"), roles, modality, literal.group("value") or "")
            )
    return out


def check_example(
    example_id: str,
    input_text: str,
    gold_jir: str,
    metadata: Mapping[str, Any] | None = None,
) -> list[GoldIssue]:
    """1件の (入力, gold) の整合を検査する。"""
    metadata = metadata or {}
    residual = str(metadata.get("residual_type", "none"))
    issues: list[GoldIssue] = []
    normalized_input = _normalize(input_text)
    literals = _parse_literals(gold_jir)
    if not literals:
        return [GoldIssue(example_id, "no_literal", "gold からリテラルを取り出せない")]

    kinds = {kind for kind, _p, _r, _m, _v in literals}
    fact_values = [
        value for kind, _p, _r, _m, value in literals if kind == "事実" and value
    ]

    # --- 1. 文末形と真理値の整合 ---
    # 適用条件を絞る。単文で、事実が1つだけで、規則・例外・限定・量化・閉世界を
    # 含まない文書に限る。複文では否定がどの文に属するか表層から決まらないし、
    # 「しか〜ない」は限定文へ、「〜ません」は例外の条件へ落ちることがある。
    # 制約質問を含む文書では、否定形が比較の言い換え（「超えていない」= 以下）
    # に属することがある。事実の真理値と結びつけられないので検査しない。
    constraint_document = any(
        predicate in _CONSTRAINT_PREDICATES
        for _k, predicate, _r, _m, _v in literals
    )
    single_statement = (
        len(fact_values) == 1
        and kinds <= {"事実", "質問"}
        and normalized_input.count("。") <= 2
        and not constraint_document
    )
    modal_override = any(m in normalized_input for m in _MODAL_OVERRIDES_TRUTH)
    if single_statement and not modal_override:
        for marker, expected in _FINAL_FORM_EXPECTATIONS:
            if marker in normalized_input:
                if expected.value not in fact_values:
                    issues.append(
                        GoldIssue(
                            example_id,
                            "truth_value_mismatch",
                            f"入力に『{marker}』があるが gold の事実真理値は {fact_values}"
                            f"（期待: {expected.value}）",
                        )
                    )
                break  # 最初にマッチした（最も具体的な）形だけを見る

    # --- 2. 様相の整合 ---
    gold_modalities = {m for _k, _p, _r, mods, _v in literals for m in mods}
    # 述語名に様相が融合している場合（「使用可能(対象=X)」）は様相トークンを要求しない
    fused = {
        modality
        for modality in _MODALITY_TOKENS
        for _k, pred, _r, _m, _v in literals
        if pred.endswith(modality)
    }
    for marker, expected_modality in _MODALITY_EXPECTATIONS:
        if marker not in normalized_input:
            continue
        if any(b in normalized_input for b in _MODALITY_BLOCKERS.get(expected_modality, ())):
            break
        if expected_modality not in gold_modalities and expected_modality not in fused:
            issues.append(
                GoldIssue(
                    example_id,
                    "modality_missing",
                    f"入力に『{marker}』があるが gold に様相 {expected_modality} が無い"
                    f"（gold の様相: {sorted(gold_modalities) or 'なし'}）",
                )
            )
        break

    # --- 3. 役割値の出所 ---
    if residual not in _ELISION_RESIDUALS:
        for kind, _pred, roles, _mods, _value in literals:
            if kind in ("規則", "例外", "量化", "閉世界"):
                continue  # 変数や範囲述語を含むので対象外
            for role, value in roles.items():
                if value.startswith("?"):
                    continue
                # 「集合=A|B|C」の `|` は JIR の区切り記号。要素ごとに照合する。
                for element in value.split("|"):
                    element = element.strip()
                    if element and _normalize(element) not in normalized_input:
                        issues.append(
                            GoldIssue(
                                example_id,
                                "role_value_not_in_input",
                                f"{role}={element} が入力に現れない",
                            )
                        )

    # --- 3b. 述語名の出所 ---
    # 述語名が入力と素材を共有しているかを見る。
    #
    # 語全体の一致は要求できない。「承認が下りた」-> 承認済 のように、
    # 接尾辞を足した述語名は正当だからである。逆に素材が一片も無ければ
    # その述語は入力から導出できない。
    #
    # そこで漢字二字（一字語は一字）の重なりで判定する。
    # 緩い検査であり、拾えるのは「入力と全く無関係な述語」だけである。
    if residual not in _ELISION_RESIDUALS:
        for kind, predicate, _roles, _mods, _value in literals:
            if kind in ("量化", "閉世界", "限定"):
                continue
            if not _shares_material(predicate, normalized_input):
                issues.append(
                    GoldIssue(
                        example_id,
                        "predicate_not_in_input",
                        f"述語 {predicate} の語幹が入力に現れない",
                    )
                )

    # --- 4. 数値の出所（正規化系は免除） ---
    if residual != "normalization":
        input_numbers = set(re.findall(r"\d+", normalized_input))
        for _kind, _pred, roles, _mods, _value in literals:
            for role, value in roles.items():
                if not value.isdigit():
                    continue
                if value not in input_numbers:
                    issues.append(
                        GoldIssue(
                            example_id,
                            "number_not_in_input",
                            f"{role}={value} の数値が入力に現れない",
                        )
                    )

    return issues


def check_rows(rows: Iterable[Mapping[str, Any]]) -> GoldCheckReport:
    """v2 example の行列を検査する。"""
    issues: list[GoldIssue] = []
    checked = 0
    for row in rows:
        checked += 1
        issues.extend(
            check_example(
                str(row.get("id", "")),
                str(row.get("input", "")),
                str(row.get("target_jir", "")),
                row.get("metadata", {}),
            )
        )
    return GoldCheckReport(checked=checked, issues=tuple(issues))
