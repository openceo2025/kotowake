import json

from kotowake.v2.authoring import AuthoringCase, build_examples
from kotowake.v2.prompt_packs import (
    PROMPT_PACKS,
    get_prompt_pack,
    main,
    prompt_packs_for,
    write_prompt_packs,
)


def test_prompt_packs_cover_l0_to_l6():
    capabilities = {pack.capability for pack in PROMPT_PACKS}

    assert {"L0", "L1", "L2", "L3", "L4", "L5", "L6"} <= capabilities
    assert get_prompt_pack("l6-constraint").capability == "L6"
    assert prompt_packs_for("L6")[0].operator == "NUMERIC_CONSTRAINT"


def test_prompt_pack_few_shots_pass_authoring_gate():
    cases = []
    for pack in PROMPT_PACKS:
        for row in pack.few_shot:
            cases.append(
                AuthoringCase(
                    example_id=row["id"],
                    input=row["input"],
                    target_jir=row["target_jir"],
                    metadata=dict(row["metadata"]),  # type: ignore[arg-type]
                )
            )

    result = build_examples(cases)

    assert result.ok
    assert len(result.examples) == len(cases)


def test_prompt_pack_cli_and_markdown_output(tmp_path, capsys):
    output_dir = tmp_path / "packs"
    exit_code = main(["--capability", "L6", "--format", "json", "--output-dir", str(output_dir)])
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload[0]["capability"] == "L6"
    assert (output_dir / "l6-constraint.md").exists()

    write_prompt_packs(output_dir, prompt_packs_for("L0"))
    assert (output_dir / "l0-negation.md").read_text(encoding="utf-8").startswith("# l0-negation")
