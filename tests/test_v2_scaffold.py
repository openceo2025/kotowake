from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.jir.ast import AstDocument
from kotowake.logic.trace_schema import trace_to_records
from kotowake.nlp.adapters import RegexTokenizerAdapter, get_tokenizer_adapter
from kotowake.nlp.lexicon import operator_entries_for, roles_for_particle
from kotowake.v2.dataset import V2Example, load_jsonl, validate_example


def test_ast_canonicalizes_argument_order():
    a = AstDocument.from_jir_text("事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子)")
    b = AstDocument.from_jir_text("事実 F9: 渡す(対象=本, 相手=花子, 主体=太郎) = 真")

    assert a.content_key(ignore_ids=True) == b.content_key(ignore_ids=True)


def test_ast_preserves_l4_l5_statements_in_json_roundtrip():
    ast = AstDocument.from_jir_text(
        "\n".join(
            [
                "事実 D1: 人(主体=太郎)",
                "限定 F1: 入室する(主体=太郎) = 真 only 主体 in 人",
                "閉世界 C1: 提出する(主体=?X) in 人",
                "量化 Q1: 存在 ?X in 人: 提出する(主体=?X) = 真",
            ]
        )
    )
    restored = AstDocument.from_jsonable(ast.to_jsonable())

    assert restored.content_key(ignore_ids=True) == ast.content_key(ignore_ids=True)
    assert restored.focuses[0].operator == "only"
    assert restored.closed_worlds[0].variable == "?X"
    assert restored.quantified_queries[0].quantifier == "存在"


def test_v2_example_derives_ast_logic_result_and_trace():
    example = V2Example.from_jir(
        example_id="x",
        input="部長が帰宅するか？",
        target_jir="事実 F1: 帰宅する(主体=部長)\n質問 Q1: 帰宅する(主体=部長) = ?",
        answer="部長は帰宅します。",
    )

    assert not validate_example(example)
    assert example.logic_result.queries[0]["value"] == "真"
    assert example.trace


def test_trace_records_are_serializable():
    example = V2Example.from_jir(
        example_id="x",
        input="太郎が花子に本を渡した。",
        target_jir="事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子)",
    )
    records = trace_to_records(tuple())

    assert records == ()
    assert example.target_ast.facts[0].literal.atom.predicate == "渡す"


def test_evaluate_jir_prediction_reports_slot_scores():
    expected = "質問 Q1: 比較する(主体=取引先, 対象=価格) = ?"
    predicted = "質問 Q1: 比較する() = ?"

    scores = evaluate_jir_prediction(expected, predicted)

    assert scores.parse_ok
    assert scores.valid_ok
    assert not scores.content_match
    assert scores.predicate_accuracy == 1.0
    assert scores.role_f1 == 0.0


def test_regex_tokenizer_and_logical_lexicon():
    adapter = RegexTokenizerAdapter()
    tokens = adapter.tokenize("ただし、太郎が本を渡したとは限らない。")
    surfaces = [token.surface for token in tokens]

    assert "ただし" in surfaces
    assert "とは限らない" in surfaces
    assert roles_for_particle("が") == ("主体",)
    assert any(entry.value == "不明" for entry in operator_entries_for("Aとは限らない"))


def test_auto_tokenizer_adapter_returns_adapter():
    adapter = get_tokenizer_adapter("regex")

    assert adapter.name == "regex"


def test_v2_golden_jsonl_loads():
    examples = load_jsonl("examples/v2_golden.jsonl")

    assert len(examples) == 5
    assert all(not validate_example(example) for example in examples)
