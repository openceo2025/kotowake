import json

from kotowake.v2.authoring import build_examples, preset_cases
from kotowake.v2.dataset import dump_jsonl, load_jsonl
from kotowake.v2.export_pairs import (
    main as export_main,
    natural_to_jir_pairs,
    parse_split_ratios,
)


def test_natural_to_jir_pairs_canonicalize_statement_ids():
    examples = build_examples(preset_cases("seed")).examples
    rows = natural_to_jir_pairs(examples)

    assert len(rows) == len(examples)
    assert rows[0]["natural"] == examples[0].input
    assert rows[0]["jir"].startswith("事実 F1:")
    assert "seed-" not in rows[0]["jir"]
    assert rows[0]["split"] == "train"
    assert rows[0]["dataset_version"] == "v2"
    assert rows[0]["capability"]


def test_export_pairs_cli_writes_jsonl(tmp_path, capsys):
    examples = build_examples(preset_cases("seed")).examples
    source = tmp_path / "v2.jsonl"
    output = tmp_path / "pairs.jsonl"
    dump_jsonl(examples, source)

    code = export_main(
        [
            "--data",
            str(source),
            "--output",
            str(output),
            "--dataset-version",
            "v2-test",
            "--split",
            "dev",
        ]
    )
    printed = capsys.readouterr().out
    rows = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert code == 0
    assert "exported: 8" in printed
    assert rows[0]["natural"]
    assert rows[0]["jir"].startswith("事実 F1:")
    assert rows[0]["split"] == "dev"
    assert rows[0]["dataset_version"] == "v2-test"


def test_export_pairs_supports_deterministic_split_ratios():
    examples = load_jsonl("examples/v2_golden_phase3_200.jsonl")
    rows = natural_to_jir_pairs(
        examples,
        dataset_version="phase3-200",
        split_ratios=parse_split_ratios("80,10,10"),
    )

    assert len(rows) == 200
    assert sum(row["split"] == "train" for row in rows) == 160
    assert sum(row["split"] == "val" for row in rows) == 20
    assert sum(row["split"] == "test" for row in rows) == 20
    assert rows[0]["dataset_version"] == "phase3-200"
    assert rows[0]["capability"] == "L0"
