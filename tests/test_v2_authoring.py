import json

from kotowake.v2.authoring import (
    build_examples,
    load_cases_jsonl,
    main as authoring_main,
    preset_cases,
)
from kotowake.v2.dataset import load_jsonl, validate_example


def test_seed_authoring_cases_build_v2_examples():
    result = build_examples(preset_cases("seed"))

    assert result.ok
    assert len(result.examples) == len(preset_cases("seed"))
    assert all(not validate_example(example) for example in result.examples)
    assert any(
        example.logic_result.queries
        and example.logic_result.queries[0]["atom"] == "死ぬ(主体=ソクラテス)"
        and example.logic_result.queries[0]["value"] == "真"
        for example in result.examples
    )


def test_authoring_cli_writes_jsonl(tmp_path, capsys):
    output = tmp_path / "seed.jsonl"

    code = authoring_main([
        "--preset",
        "seed",
        "--output",
        str(output),
        "--format",
        "json",
        "--fail-on-reject",
    ])
    printed = json.loads(capsys.readouterr().out)
    examples = load_jsonl(output)

    assert code == 0
    assert printed["accepted"] == len(examples)
    assert printed["rejected"] == 0
    assert examples[0].target_ast.facts


def test_authoring_cli_filters_candidate_jsonl(tmp_path, capsys):
    candidates = tmp_path / "candidates.jsonl"
    output = tmp_path / "accepted.jsonl"
    rows = [
        {
            "id": "ok-1",
            "input": "太郎が出発する。",
            "target_jir": "事実 F1: 出発する(主体=太郎) = 真",
            "metadata": {"source": "test"},
        },
        {
            "id": "bad-1",
            "input": "変数事実は不正。",
            "target_jir": "事実 F1: 人間(主体=?X) = 真",
        },
    ]
    candidates.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )

    loaded = load_cases_jsonl(candidates)
    code = authoring_main([
        "--input",
        str(candidates),
        "--output",
        str(output),
        "--format",
        "json",
    ])
    printed = json.loads(capsys.readouterr().out)
    examples = load_jsonl(output)

    assert len(loaded) == 2
    assert code == 0
    assert printed["accepted"] == 1
    assert printed["rejected"] == 1
    assert printed["reports"][1]["errors"]
    assert len(examples) == 1
