import json

from kotowake.v2.authoring import build_examples, main as authoring_main, preset_cases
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
