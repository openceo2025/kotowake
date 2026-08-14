from kotowake.jir.parser import parse_document
from kotowake.jir.validator import ERROR, validate
from kotowake.v2.fld.adapter import JFLDExample, adapt_jfld_row


REVISION = "3dd1d25a00dc0898922d4370c29f761cd63a87e4"


def _row(facts_formula, hypothesis_formula, label, proofs=()):
    return {
        "facts": "合成された事実",
        "hypothesis": "合成された仮説",
        "facts_formula": facts_formula,
        "hypothesis_formula": hypothesis_formula,
        "proofs_formula": list(proofs),
        "world_assump_label": label,
    }


def test_adapter_builds_valid_jir_ast_logic_and_source_trace():
    example = adapt_jfld_row(
        _row(
            "fact1: {A}{a} -> {B}{a} fact2: {A}{a}",
            "{B}{a}",
            "PROVED",
            ("fact1 & fact2 -> hypothesis;",),
        ),
        config="D3",
        split="validation",
        row_index=4,
        dataset_revision=REVISION,
    )
    assert example.v2_example.logic_result.queries[0]["value"] == "真"
    assert not [issue for issue in validate(parse_document(example.target_jir)) if issue.level == ERROR]
    assert example.source_trace[-1].value == "真"
    assert example.source_trace[-1].atom == example.query_atom

    round_tripped = JFLDExample.from_jsonable(example.to_jsonable())
    assert round_tripped.ast_family_id == example.ast_family_id
    assert round_tripped.gold_logic_result == example.gold_logic_result


def test_adapter_preserves_negation_as_false_not_unknown():
    example = adapt_jfld_row(
        _row("fact1: {A}{a}", "¬{A}{a}", "DISPROVED", ("fact1 -> hypothesis;",)),
        config="D1_minus",
        split="test",
        row_index=5,
        dataset_revision=REVISION,
    )
    assert example.v2_example.logic_result.queries[0]["value"] == "偽"
    assert not example.conversion_issues


def test_adapter_keeps_unknown_as_unknown():
    example = adapt_jfld_row(
        _row("fact1: {A}{a}", "{B}{a}", "UNKNOWN"),
        config="D1",
        split="train",
        row_index=6,
        dataset_revision=REVISION,
    )
    assert example.v2_example.logic_result.queries[0]["value"] == "不明"
    assert example.source_trace == ()


def test_adapter_instantiates_finite_universal_quantifier_from_known_constants():
    example = adapt_jfld_row(
        _row("fact1: (x): {A}x", "{A}{a}", "PROVED"),
        config="D1",
        split="validation",
        row_index=7,
        dataset_revision=REVISION,
    )
    assert example.v2_example.logic_result.queries[0]["value"] == "真"


def test_jsonl_adapter_quarantines_only_unparseable_rows(tmp_path):
    import json

    from scripts.adapt_jfld_jsonl import main

    good = _row("fact1: {A}{a}", "{A}{a}", "PROVED")
    bad = _row("fact1: 日本語だけで形式式ではない", "{A}{a}", "UNKNOWN")
    source = tmp_path / "rows.jsonl"
    source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in (good, bad)) + "\n", encoding="utf-8")
    output = tmp_path / "adapted.jsonl"
    errors = tmp_path / "errors.jsonl"

    assert main(
        [
            "--input",
            str(source),
            "--output",
            str(output),
            "--errors",
            str(errors),
            "--config",
            "D3",
            "--split",
            "validation",
            "--on-error",
            "quarantine",
        ]
    ) == 0
    assert len(output.read_text(encoding="utf-8").splitlines()) == 1
    error_rows = [json.loads(line) for line in errors.read_text(encoding="utf-8").splitlines()]
    assert len(error_rows) == 1
    assert error_rows[0]["row_index"] == 1
    assert error_rows[0]["error_type"] == "FormulaParseError"
