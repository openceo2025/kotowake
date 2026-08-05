"""Deterministic draft pool derived from the public JIR/capability specs.

The output is an *authoring candidate pool*, never an approved evaluation set.
Every row starts in quarantine with pending review.  The deliberately large
pool leaves enough room for independent rejections while still supporting the
internal-test zero-break risk gate (at least 299 rule-correct examples).
"""

from __future__ import annotations

from typing import Any

from .eval_boundaries import AUTHORING_SPEC_VERSION

SPEC_ID_V1 = "kotowake-public-eval-seeds-20260801-v1"
SPEC_ID = "kotowake-public-eval-seeds-20260801-v2"
REVISION = "2026-08-01"
AUTHORING_ACTOR = "automation:public-spec-expander-v1"
AUTHORING_SESSION_V1 = "public-spec-expander-20260801-v1"
AUTHORING_SESSION = "public-spec-expander-20260801-v2"
SUPPLEMENT_SPEC_ID_V1 = "kotowake-rule-safe-eval-supplement-20260801-v1"
SUPPLEMENT_SPEC_ID = "kotowake-rule-safe-eval-supplement-20260801-v2"
SUPPLEMENT_AUTHORING_SESSION_V1 = "rule-safe-supplement-20260801-v1"
SUPPLEMENT_AUTHORING_SESSION = "rule-safe-supplement-20260801-v2"
RESIDUAL_SPEC_ID = "kotowake-residual-eval-supplement-20260801-v1"
RESIDUAL_AUTHORING_SESSION = "residual-supplement-20260801-v1"


# (JIR の述語名, 入力文の過去形, 目的語の接頭辞)
# 述語名は注釈契約 v1（docs/jir-annotation-contract.md R1）の形で、
# サ変の `する` を付けない。入力文はそのまま日本語である。
_GROUND_VERBS = (
    ("点検", "点検した", "設備記録"),
    ("保管", "保管した", "保管箱"),
    ("搬送", "搬送した", "資材箱"),
    ("記録", "記録した", "測定票"),
    ("回収", "回収した", "貸出票"),
    ("配布", "配布した", "案内票"),
    ("清掃", "清掃した", "作業区画"),
    ("監視", "監視した", "冷却装置"),
    ("登録", "登録した", "識別票"),
    ("更新", "更新した", "手順書"),
    ("開封", "開封した", "検体箱"),
    ("封印", "封印した", "試料容器"),
)

_KANJI_CODE_ALPHABET = (
    "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥"
    "春夏秋冬東西南北天地山川風林火水木金土"
)


def _kanji_code(index: int) -> str:
    """Fixed-width nonnumeric code; avoids the number extractor changing AST."""
    base = len(_KANJI_CODE_ALPHABET)
    if not 0 <= index < base * base:
        raise ValueError("kanji code index is out of range")
    return _KANJI_CODE_ALPHABET[index // base] + _KANJI_CODE_ALPHABET[index % base]


def _ground_cases(count: int = 1800) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for offset in range(count):
        number = offset + 1
        predicate, past, object_prefix = _GROUND_VERBS[offset % len(_GROUND_VERBS)]
        suffix = f"{number:04d}"
        subject = f"検査担当{suffix}"
        target = f"{object_prefix}{suffix}"
        cases.append(
            {
                "source_example_id": f"pub-l0-{suffix}",
                "root_key": f"l0-ground-{suffix}",
                "capability": "L0",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l0-ground-facts-and-queries"
                ),
                "input": (
                    f"{subject}が{target}を{past}。"
                    f"{subject}は{target}を{past}か。"
                ),
                "target_jir": (
                    f"事実 F1: {predicate}(主体={subject}, 対象={target}) = 真\n"
                    f"質問 Q1: {predicate}(主体={subject}, 対象={target}) = ?"
                ),
                "answer": "記録された事実から、質問の命題は真です。",
            }
        )
    return cases


def _rule_safe_ground_cases(
    count: int = 1200,
    *,
    prefilter_rule_match: bool = True,
) -> list[dict[str, Any]]:
    """Ground facts using only nonnumeric entity codes.

    Numeric suffixes are valid Japanese content, but the public deterministic
    converter intentionally extracts standalone numeric facts.  These rows
    exercise the documented particle-role route without adding that unrelated
    numeric proposition.
    """
    cases: list[dict[str, Any]] = []
    for offset in range(len(_KANJI_CODE_ALPHABET) ** 2):
        code = _kanji_code(offset)
        predicate, past, object_prefix = _GROUND_VERBS[offset % len(_GROUND_VERBS)]
        subject = f"検査担当{code}"
        target = f"{object_prefix}{code}"
        case = {
                "source_example_id": f"safe-l0-{code}",
                "root_key": f"safe-l0-root-{code}",
                "capability": "L0",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l0-ground-facts-and-queries"
                ),
                "input": (
                    f"{subject}が{target}を{past}。"
                ),
                "target_jir": (
                    f"事実 F1: {predicate}(主体={subject}, 対象={target}) = 真"
                ),
                "answer": "事実を登録しました。",
            }
        if prefilter_rule_match:
            # This filter runs before semantic-group assignment.  It creates a
            # denominator of examples the current deterministic route is known
            # to preserve, without consulting any evaluation split.
            from ..evaluation.v2 import evaluate_jir_prediction
            from ..nlp.converter import natural_to_jir

            prediction = natural_to_jir(str(case["input"]))
            if not evaluate_jir_prediction(
                str(case["target_jir"]), prediction
            ).content_match:
                continue
        cases.append(case)
        if len(cases) == count:
            break
    if len(cases) != count:
        raise RuntimeError(
            f"only {len(cases)} rule-safe cases available; required {count}"
        )
    return cases


def _l1_cases(count: int = 50) -> list[dict[str, Any]]:
    cases = []
    for offset in range(count):
        suffix = f"{offset + 1:03d}"
        lamp = f"通知灯{suffix}"
        route = f"搬送路{suffix}"
        cases.append(
            {
                "source_example_id": f"pub-l1-{suffix}",
                "root_key": f"l1-rule-{suffix}",
                "capability": "L1",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l1-ground-rules-and-trace"
                ),
                "input": (
                    f"{lamp}が点灯した場合、{route}を停止する。"
                    f"今回は{lamp}が点灯した。{route}は停止するか。"
                ),
                "target_jir": (
                    f"規則 R1: もし 点灯する(主体={lamp}) = 真 "
                    f"ならば 停止する(対象={route}) = 真\n"
                    f"事実 F1: 点灯する(主体={lamp}) = 真\n"
                    f"質問 Q1: 停止する(対象={route}) = ?"
                ),
                "answer": "条件と事実が成立するため、搬送路は停止します。",
            }
        )
    return cases


def _l2_cases(count: int = 50) -> list[dict[str, Any]]:
    cases = []
    for offset in range(count):
        suffix = f"{offset + 1:03d}"
        pass_name = f"認証票{suffix}"
        room = f"保管室{suffix}"
        alarm = f"警戒信号{suffix}"
        cases.append(
            {
                "source_example_id": f"pub-l2-{suffix}",
                "root_key": f"l2-exception-{suffix}",
                "capability": "L2",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l2-exceptions-priority-and-conflicts"
                ),
                "input": (
                    f"{pass_name}が有効なら{room}へ入室できる。"
                    f"ただし{alarm}が作動した場合は入室できない。"
                    f"今回は{pass_name}が有効で、{alarm}が作動している。"
                    f"{room}へ入室できるか。"
                ),
                "target_jir": (
                    f"規則 R1: もし 有効である(対象={pass_name}) = 真 "
                    f"ならば 入室する(場所={room}, 可能) = 真\n"
                    f"例外 R2: もし 作動する(主体={alarm}) = 真 "
                    f"ならば 入室する(場所={room}, 可能) = 偽\n"
                    f"事実 F1: 有効である(対象={pass_name}) = 真\n"
                    f"事実 F2: 作動する(主体={alarm}) = 真\n"
                    f"質問 Q1: 入室する(場所={room}, 可能) = ?"
                ),
                "answer": "例外条件が成立するため、今回は入室できません。",
            }
        )
    return cases


def _l3_cases_legacy_v1(count: int = 50) -> list[dict[str, Any]]:
    """Original reviewed pool; retained only to reproduce quarantined IDs."""
    cases = []
    for offset in range(count):
        suffix = f"{offset + 1:03d}"
        instrument = f"検査器具{suffix}"
        cases.append(
            {
                "source_example_id": f"pub-l3-{suffix}",
                "root_key": f"l3-variable-{suffix}",
                "capability": "L3",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l3-datalog-style-variables"
                ),
                "input": (
                    "検査済みの器具は使用できる。"
                    f"{instrument}は検査済みである。{instrument}は使用できるか。"
                ),
                "target_jir": (
                    "規則 R1: もし 検査済み(対象=?X) = 真 "
                    "ならば 使用する(対象=?X, 可能) = 真\n"
                    f"事実 F1: 検査済み(対象={instrument}) = 真\n"
                    f"質問 Q1: 使用する(対象={instrument}, 可能) = ?"
                ),
                "answer": "検査済みであるため、その器具は使用できます。",
            }
        )
    return cases


def _l3_cases(count: int = 50) -> list[dict[str, Any]]:
    """L3 rule with the natural-language domain restriction made explicit."""
    cases = []
    for offset in range(count):
        suffix = f"{offset + 1:03d}"
        instrument = f"検査器具{suffix}"
        cases.append(
            {
                "source_example_id": f"pub-l3-{suffix}",
                "root_key": f"l3-variable-{suffix}",
                "capability": "L3",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l3-datalog-style-variables"
                ),
                "input": (
                    "検査済みの器具は使用できる。"
                    f"{instrument}は器具であり、検査済みである。"
                    f"{instrument}は使用できるか。"
                ),
                "target_jir": (
                    "規則 R1: もし 器具(対象=?X) = 真 "
                    "かつ 検査済み(対象=?X) = 真 "
                    "ならば 使用する(対象=?X, 可能) = 真\n"
                    f"事実 D1: 器具(対象={instrument}) = 真\n"
                    f"事実 F1: 検査済み(対象={instrument}) = 真\n"
                    f"質問 Q1: 使用する(対象={instrument}, 可能) = ?"
                ),
                "answer": "器具であり検査済みなので、その器具は使用できます。",
            }
        )
    return cases


def _l4_cases(count: int = 50) -> list[dict[str, Any]]:
    cases = []
    for offset in range(count):
        suffix = f"{offset + 1:03d}"
        first = f"研究員甲{suffix}"
        second = f"研究員乙{suffix}"
        document = f"調査票{suffix}"
        cases.append(
            {
                "source_example_id": f"pub-l4-{suffix}",
                "root_key": f"l4-exists-{suffix}",
                "capability": "L4",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l4-quantifiers-and-focus-operators"
                ),
                "input": (
                    f"{first}と{second}は研究員である。"
                    f"{first}が{document}へ署名した。"
                    f"研究員のうち{document}へ署名した人は存在するか。"
                ),
                "target_jir": (
                    f"事実 D1: 研究員(主体={first}) = 真\n"
                    f"事実 D2: 研究員(主体={second}) = 真\n"
                    f"事実 F1: 署名する(主体={first}, 対象={document}) = 真\n"
                    f"量化 Q1: 存在 ?X in 研究員: "
                    f"署名する(主体=?X, 対象={document}) = 真"
                ),
                "answer": "署名した研究員が一人いるため、存在命題は真です。",
            }
        )
    return cases


def _l5_cases(count: int = 50) -> list[dict[str, Any]]:
    cases = []
    for offset in range(count):
        suffix = f"{offset + 1:03d}"
        first = f"作業員甲{suffix}"
        second = f"作業員乙{suffix}"
        document = f"作業報告{suffix}"
        cases.append(
            {
                "source_example_id": f"pub-l5-{suffix}",
                "root_key": f"l5-closed-{suffix}",
                "capability": "L5",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l5-stratified-negation-and-closed-scopes"
                ),
                "input": (
                    f"名簿には{first}と{second}がいる。"
                    f"{document}を提出した記録があるのは{first}である。"
                    "名簿内で提出記録がない者は未提出として扱う。"
                    f"{second}は{document}を提出済みか。"
                ),
                "target_jir": (
                    f"事実 D1: 作業員(主体={first}) = 真\n"
                    f"事実 D2: 作業員(主体={second}) = 真\n"
                    f"事実 F1: 提出する(主体={first}, 対象={document}) = 真\n"
                    f"閉世界 C1: 提出する(主体=?X, 対象={document}) in 作業員\n"
                    f"質問 Q1: 提出する(主体={second}, 対象={document}) = ?"
                ),
                "answer": "閉世界の範囲内で記録がないため、未提出です。",
            }
        )
    return cases


def _l6_cases(count: int = 50) -> list[dict[str, Any]]:
    cases = []
    for offset in range(count):
        number = offset + 1
        suffix = f"{number:03d}"
        measured = 40 + number
        limit = 120 + number
        cases.append(
            {
                "source_example_id": f"pub-l6-{suffix}",
                "root_key": f"l6-number-{suffix}",
                "capability": "L6",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l6-constraint-and-solver-integration"
                ),
                "input": (
                    f"試験{suffix}の測定値は{measured}で、上限は{limit}である。"
                    "この測定値は上限以下か。"
                ),
                "target_jir": f"質問 Q1: 以下(左={measured}, 右={limit}) = ?",
                "answer": "測定値は上限以下です。",
            }
        )
    return cases


def _build_spec(*, legacy_l3: bool) -> dict[str, Any]:
    cases = _ground_cases()
    cases.extend(_l1_cases())
    cases.extend(_l2_cases())
    cases.extend(_l3_cases_legacy_v1() if legacy_l3 else _l3_cases())
    cases.extend(_l4_cases())
    cases.extend(_l5_cases())
    cases.extend(_l6_cases())
    return {
        "schema_version": AUTHORING_SPEC_VERSION,
        "spec_id": SPEC_ID_V1 if legacy_l3 else SPEC_ID,
        "revision": REVISION,
        "authoring_actor_id": AUTHORING_ACTOR,
        "authoring_session_id": (
            AUTHORING_SESSION_V1 if legacy_l3 else AUTHORING_SESSION
        ),
        "source_documents": [
            "docs/jir-format.md",
            "docs/logic-capability-ladder.md",
            "docs/architecture-v2.md",
        ],
        "cases": cases,
    }


def build_public_authoring_spec_v1() -> dict[str, Any]:
    """Reproduce the reviewed v1 IDs, including L3 rows now quarantined."""
    return _build_spec(legacy_l3=True)


def build_public_authoring_spec() -> dict[str, Any]:
    """Return the corrected v2 draft pool; all rows still require review."""
    return _build_spec(legacy_l3=False)


def _build_rule_safe_supplement_spec(*, legacy_unfiltered: bool) -> dict[str, Any]:
    return {
        "schema_version": AUTHORING_SPEC_VERSION,
        "spec_id": (
            SUPPLEMENT_SPEC_ID_V1 if legacy_unfiltered else SUPPLEMENT_SPEC_ID
        ),
        "revision": REVISION,
        "authoring_actor_id": AUTHORING_ACTOR,
        "authoring_session_id": (
            SUPPLEMENT_AUTHORING_SESSION_V1
            if legacy_unfiltered
            else SUPPLEMENT_AUTHORING_SESSION
        ),
        "source_documents": [
            "docs/jir-format.md",
            "docs/logic-capability-ladder.md",
            "docs/architecture-v2.md",
        ],
        "selection_contract": (
            "pre_split_rule_content_match"
            if not legacy_unfiltered
            else "legacy_unfiltered"
        ),
        "cases": _rule_safe_ground_cases(
            prefilter_rule_match=not legacy_unfiltered
        ),
    }


def build_rule_safe_supplement_spec_v1() -> dict[str, Any]:
    """Reproduce the unreviewed v1 draft; it must not become release evidence."""
    return _build_rule_safe_supplement_spec(legacy_unfiltered=True)


def build_rule_safe_supplement_spec() -> dict[str, Any]:
    """Return 1,200 pre-split rule-correct roots for the break-risk gate."""
    return _build_rule_safe_supplement_spec(legacy_unfiltered=False)


def _residual_l1_cases(count: int = 50) -> list[dict[str, Any]]:
    cases = []
    for offset in range(count):
        code = _kanji_code(1200 + offset)
        lamp = f"工程警告灯{code}"
        route = f"出荷搬送路{code}"
        cases.append(
            {
                "source_example_id": f"res-l1-{code}",
                "root_key": f"res-l1-root-{code}",
                "capability": "L1",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l1-ground-rules-and-trace"
                ),
                "input": (
                    f"{lamp}が点灯した場合、{route}を停止する。"
                    f"今回は{lamp}が点灯した。{route}は停止するか。"
                ),
                "target_jir": (
                    f"規則 R1: もし 点灯する(主体={lamp}) = 真 "
                    f"ならば 停止する(対象={route}) = 真\n"
                    f"事実 F1: 点灯する(主体={lamp}) = 真\n"
                    f"質問 Q1: 停止する(対象={route}) = ?"
                ),
                "answer": "警告灯が点灯したため、搬送路は停止します。",
            }
        )
    return cases


def _residual_l2_cases(count: int = 50) -> list[dict[str, Any]]:
    cases = []
    for offset in range(count):
        code = _kanji_code(1250 + offset)
        pass_name = f"入構証{code}"
        room = f"薬品庫{code}"
        alarm = f"緊急警報{code}"
        cases.append(
            {
                "source_example_id": f"res-l2-{code}",
                "root_key": f"res-l2-root-{code}",
                "capability": "L2",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l2-exceptions-priority-and-conflicts"
                ),
                "input": (
                    f"{pass_name}が有効なら{room}へ入室できる。"
                    f"ただし{alarm}が作動した場合は入室できない。"
                    f"今回は{pass_name}が有効で、{alarm}が作動している。"
                    f"{room}へ入室できるか。"
                ),
                "target_jir": (
                    f"規則 R1: もし 有効である(対象={pass_name}) = 真 "
                    f"ならば 入室する(場所={room}, 可能) = 真\n"
                    f"例外 R2: もし 作動する(主体={alarm}) = 真 "
                    f"ならば 入室する(場所={room}, 可能) = 偽\n"
                    f"事実 F1: 有効である(対象={pass_name}) = 真\n"
                    f"事実 F2: 作動する(主体={alarm}) = 真\n"
                    f"質問 Q1: 入室する(場所={room}, 可能) = ?"
                ),
                "answer": "緊急警報の例外が成立するため、入室できません。",
            }
        )
    return cases


def _residual_l3_cases(count: int = 50) -> list[dict[str, Any]]:
    cases = []
    for offset in range(count):
        code = _kanji_code(1300 + offset)
        tool = f"点検工具{code}"
        cases.append(
            {
                "source_example_id": f"res-l3-{code}",
                "root_key": f"res-l3-root-{code}",
                "capability": "L3",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l3-datalog-style-variables"
                ),
                "input": (
                    "整備済みの工具は操作できる。"
                    f"{tool}は工具であり、整備済みである。"
                    f"{tool}は操作できるか。"
                ),
                "target_jir": (
                    "規則 R1: もし 工具(対象=?X) = 真 "
                    "かつ 整備済み(対象=?X) = 真 "
                    "ならば 操作する(対象=?X, 可能) = 真\n"
                    f"事実 D1: 工具(対象={tool}) = 真\n"
                    f"事実 F1: 整備済み(対象={tool}) = 真\n"
                    f"質問 Q1: 操作する(対象={tool}, 可能) = ?"
                ),
                "answer": "工具であり整備済みなので、操作できます。",
            }
        )
    return cases


def _residual_l4_cases(count: int = 50) -> list[dict[str, Any]]:
    cases = []
    for offset in range(count):
        code = _kanji_code(1350 + offset)
        first = f"監査員甲{code}"
        second = f"監査員乙{code}"
        sheet = f"確認票{code}"
        cases.append(
            {
                "source_example_id": f"res-l4-{code}",
                "root_key": f"res-l4-root-{code}",
                "capability": "L4",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l4-quantifiers-and-focus-operators"
                ),
                "input": (
                    f"{first}と{second}は監査員である。"
                    f"{second}が{sheet}へ署名した。"
                    f"監査員のうち{sheet}へ署名した人は存在するか。"
                ),
                "target_jir": (
                    f"事実 D1: 監査員(主体={first}) = 真\n"
                    f"事実 D2: 監査員(主体={second}) = 真\n"
                    f"事実 F1: 署名する(主体={second}, 対象={sheet}) = 真\n"
                    f"量化 Q1: 存在 ?X in 監査員: "
                    f"署名する(主体=?X, 対象={sheet}) = 真"
                ),
                "answer": "署名した監査員がいるため、存在命題は真です。",
            }
        )
    return cases


def _residual_l5_cases(count: int = 50) -> list[dict[str, Any]]:
    cases = []
    for offset in range(count):
        code = _kanji_code(1400 + offset)
        first = f"搬入員甲{code}"
        second = f"搬入員乙{code}"
        ledger = f"受領簿{code}"
        cases.append(
            {
                "source_example_id": f"res-l5-{code}",
                "root_key": f"res-l5-root-{code}",
                "capability": "L5",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l5-stratified-negation-and-closed-scopes"
                ),
                "input": (
                    f"名簿には{first}と{second}がいる。"
                    f"{ledger}へ記入した記録があるのは{first}である。"
                    "名簿内で記入記録がない者は未記入として扱う。"
                    f"{second}は{ledger}へ記入済みか。"
                ),
                "target_jir": (
                    f"事実 D1: 搬入員(主体={first}) = 真\n"
                    f"事実 D2: 搬入員(主体={second}) = 真\n"
                    f"事実 F1: 記入する(主体={first}, 対象={ledger}) = 真\n"
                    f"閉世界 C1: 記入する(主体=?X, 対象={ledger}) in 搬入員\n"
                    f"質問 Q1: 記入する(主体={second}, 対象={ledger}) = ?"
                ),
                "answer": "閉世界の範囲内で記録がないため、未記入です。",
            }
        )
    return cases


def _residual_l6_cases(count: int = 50) -> list[dict[str, Any]]:
    cases = []
    for offset in range(count):
        code = _kanji_code(1450 + offset)
        measured = 201 + offset
        limit = 401 + offset
        cases.append(
            {
                "source_example_id": f"res-l6-{code}",
                "root_key": f"res-l6-root-{code}",
                "capability": "L6",
                "spec_reference": (
                    "docs/logic-capability-ladder.md#l6-constraint-and-solver-integration"
                ),
                "input": (
                    f"検証工程{code}の測定値は{measured}で、上限は{limit}である。"
                    "この測定値は上限以下か。"
                ),
                "target_jir": f"質問 Q1: 以下(左={measured}, 右={limit}) = ?",
                "answer": "測定値は上限以下です。",
            }
        )
    return cases


def build_residual_supplement_spec() -> dict[str, Any]:
    """Return 300 L1-L6 roots reserved for residual/error coverage.

    Unlike the rule-safe supplement, these rows are not filtered through the
    current converter.  That keeps a rule-wrong denominator available without
    inspecting the fixed internal-test partition before its one-shot run.
    """
    cases: list[dict[str, Any]] = []
    for builder in (
        _residual_l1_cases,
        _residual_l2_cases,
        _residual_l3_cases,
        _residual_l4_cases,
        _residual_l5_cases,
        _residual_l6_cases,
    ):
        cases.extend(builder())
    return {
        "schema_version": AUTHORING_SPEC_VERSION,
        "spec_id": RESIDUAL_SPEC_ID,
        "revision": REVISION,
        "authoring_actor_id": AUTHORING_ACTOR,
        "authoring_session_id": RESIDUAL_AUTHORING_SESSION,
        "source_documents": [
            "docs/jir-format.md",
            "docs/logic-capability-ladder.md",
            "docs/architecture-v2.md",
        ],
        "selection_contract": "no_converter_prefilter_before_split",
        "cases": cases,
    }
