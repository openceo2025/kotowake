import json

from kotowake.v2.workflow import main, run_example_workflow


def test_example_workflow_renders_full_trace_sections():
    result = run_example_workflow(example_id="phase3-l1-001")
    rendered = result.render_markdown()

    assert result.ok
    assert "## Natural Input" in rendered
    assert "## JIR" in rendered
    assert "## AST" in rendered
    assert "## Logic Result" in rendered
    assert "## Trace" in rendered
    assert "## Answer" in rendered
    assert result.pipeline.trace
    assert result.pipeline.logic_result.queries


def test_workflow_cli_writes_json(tmp_path, capsys):
    output = tmp_path / "workflow.json"

    code = main(
        [
            "--example-id",
            "phase3-l1-001",
            "--format",
            "json",
            "--output",
            str(output),
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    saved = json.loads(output.read_text(encoding="utf-8"))

    assert code == 0
    assert printed["id"] == "phase3-l1-001"
    assert saved["pipeline"]["trace"]
    assert saved["pipeline"]["logic_result"]["queries"]
