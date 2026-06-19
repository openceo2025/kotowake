import json

from kotowake.v2.coverage import TAXONOMY, build_coverage_report, main
from kotowake.v2.dataset import load_jsonl


def test_coverage_taxonomy_has_l0_to_l6_entries():
    capabilities = {entry.capability for entry in TAXONOMY}

    assert {"L0", "L1", "L2", "L3", "L4", "L5", "L6"} <= capabilities
    assert all(entry.japanese_markers for entry in TAXONOMY)
    assert all(entry.jir_constructs for entry in TAXONOMY)


def test_coverage_report_counts_existing_golden_sets():
    examples = []
    examples.extend(load_jsonl("examples/v2_golden_expanded.jsonl"))
    examples.extend(load_jsonl("examples/v2_golden_l4_l5.jsonl"))
    examples.extend(load_jsonl("examples/v2_golden_l6.jsonl"))

    report = build_coverage_report(examples)
    payload = report.to_dict()

    assert payload["total_examples"] == len(examples)
    assert payload["by_capability"]["L0"] >= 1
    assert payload["by_capability"]["L6"] >= 5
    assert payload["covered"]["l6.numeric_constraint"] >= 1
    assert payload["covered"]["l6.set_constraint"] >= 1


def test_coverage_cli_outputs_json(capsys):
    exit_code = main(["--data", "examples/v2_golden_l6.jsonl", "--format", "json"])
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["by_capability"]["L6"] == 5
