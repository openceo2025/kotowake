import json

from kotowake.v2.dataset import load_jsonl
from kotowake.v2.llm_candidates import (
    build_candidate_prompt,
    cases_from_response,
    main as llm_candidates_main,
)


def test_cases_from_response_accepts_fenced_json_candidates():
    response = """```json
{
  "candidates": [
    {
      "id": "llm-001",
      "input": "太郎が出発する。",
      "target_jir": "事実 F1: 出発する(主体=太郎) = 真",
      "metadata": {"capability": "L0"}
    }
  ]
}
```"""

    cases = cases_from_response(response)

    assert len(cases) == 1
    assert cases[0].example_id == "llm-001"
    assert cases[0].metadata["source"] == "llm"


def test_candidate_prompt_keeps_llm_as_candidate_generator():
    system, user = build_candidate_prompt(count=3, capability="L5", focus="閉世界")

    assert "candidate generator" in system["content"]
    assert "Return exactly one JSON object" in user["content"]
    assert "閉世界" in user["content"]
    assert '"candidates"' in user["content"]


def test_llm_candidate_cli_filters_response_file(tmp_path, capsys):
    response_file = tmp_path / "response.json"
    candidates = tmp_path / "candidates.jsonl"
    accepted = tmp_path / "accepted.jsonl"
    report = tmp_path / "report.json"
    response_file.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "id": "ok-1",
                        "input": "太郎が出発する。",
                        "target_jir": "事実 F1: 出発する(主体=太郎) = 真",
                    },
                    {
                        "id": "bad-1",
                        "input": "変数事実は不正。",
                        "target_jir": "事実 F1: 人(主体=?X) = 真",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    code = llm_candidates_main(
        [
            "--response-file",
            str(response_file),
            "--output",
            str(candidates),
            "--accepted-output",
            str(accepted),
            "--report-output",
            str(report),
            "--format",
            "json",
        ]
    )
    printed = json.loads(capsys.readouterr().out)

    assert code == 0
    assert printed["accepted"] == 1
    assert printed["rejected"] == 1
    assert candidates.exists()
    assert json.loads(report.read_text(encoding="utf-8"))["rejected"] == 1
    assert load_jsonl(accepted)[0].example_id == "ok-1"


def test_llm_candidate_cli_can_print_prompt(capsys):
    code = llm_candidates_main(["--print-prompt", "--count", "2", "--capability", "L4"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["messages"][1]["role"] == "user"
    assert "L4" in payload["messages"][1]["content"]
