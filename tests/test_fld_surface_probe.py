from pathlib import Path

import pytest

from kotowake.v2.fld.surface_probe import (
    SurfaceProbeContractError,
    audit_surface_probe,
    load_surface_probe,
    run_surface_probe,
)


ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "docs" / "evaluation" / "surface-probe-v1.json"


def test_explicit_probe_contract_is_independently_checkable():
    cases = load_surface_probe(PROBE)
    audit = audit_surface_probe(cases)
    assert audit["ok"]
    assert audit["case_count"] == 9
    assert audit["family_count"] == 5
    assert audit["families"]["fact-question-equivalence-v1"]["semantic_key_count"] == 1


def test_probe_runner_passes_only_input_to_converter():
    cases = load_surface_probe(PROBE)[:1]
    seen: list[str] = []

    def converter(text: str):
        seen.append(text)
        return cases[0].expected_jir

    run = run_surface_probe(cases, converter=converter)
    assert seen == [cases[0].input]
    assert run.summary["content_match"] == 1
    assert run.summary["logic_result_matched"] == 1


def test_surface_probe_unknown_result_is_trace_grounded():
    case = next(case for case in load_surface_probe(PROBE) if case.case_id == "uncertain-question-v1-0")
    run = run_surface_probe((case,))
    assert run.summary["logic_result_matched"] == 1
    assert run.summary["grounded"] == 1


def test_probe_runner_records_a_bad_converter_without_promoting_it():
    cases = load_surface_probe(PROBE)[:1]
    run = run_surface_probe(cases, converter=lambda _text: "事実 F1: 別物() = 真")
    assert run.summary["content_match"] == 0
    assert run.summary["logic_result_matched"] == 0


def test_probe_rejects_unknown_review_status(tmp_path):
    raw = PROBE.read_text(encoding="utf-8").replace(
        '"review_status": "mechanical_contract_only"',
        '"review_status": "approved"',
        1,
    )
    path = tmp_path / "probe.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(SurfaceProbeContractError):
        load_surface_probe(path)
