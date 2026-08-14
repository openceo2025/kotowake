import json
from pathlib import Path

from kotowake.v2.fld.surface_probe import load_surface_probe, run_surface_probe
from kotowake.v2.fld.surface_review import review_surface_probe


ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "docs" / "evaluation" / "surface-probe-v2.json"


def test_p4_111j_probe_has_no_automatable_residuals():
    cases = load_surface_probe(PROBE)
    review = review_surface_probe(cases)
    run = run_surface_probe(cases)
    assert review["ok"] is True
    assert run.summary["content_match"] == 24
    assert run.summary["logic_result_matched"] == 24
    assert run.summary["parse_ok"] == 24
    assert run.summary["valid_ok"] == 24
    assert run.summary["grounded"] == 24


def test_p4_111j_artifact_is_not_a_training_or_frozen_split():
    payload = json.loads(PROBE.read_text(encoding="utf-8"))
    assert payload["source_contract"] == "p4-111j-new-vocabulary-v1"
    assert payload["review_status"] == "mechanical_contract_only"
