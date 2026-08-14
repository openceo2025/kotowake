import json
from pathlib import Path

from kotowake.v2.fld.surface_probe import load_surface_probe
from kotowake.v2.fld.surface_review import derive_surface_jir, review_surface_probe
from scripts.generate_surface_probe_v2 import build_probe


ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "docs" / "evaluation" / "surface-probe-v1.json"


def test_independent_review_derives_all_probe_meanings_without_gold_input():
    cases = load_surface_probe(PROBE)
    review = review_surface_probe(cases)
    assert review["ok"] is True
    assert review["matched"] == 9
    assert review["errors"] == 0


def test_independent_derivation_handles_negative_and_unknown_truth():
    negative = next(c for c in load_surface_probe(PROBE) if c.case_id == "negative-question-v1-0")
    uncertain = next(c for c in load_surface_probe(PROBE) if c.case_id == "uncertain-question-v1-0")
    assert "= 偽" in derive_surface_jir(negative.input)
    assert "= 不明" in derive_surface_jir(uncertain.input)


def test_independent_review_fails_closed_for_unseen_surface():
    cases = load_surface_probe(PROBE)[:1]
    altered = cases[0].__class__(
        case_id="unseen",
        family_id="unseen",
        variant=0,
        input="意味が取れない文です。別の質問ですか？",
        expected_jir=cases[0].expected_jir,
        expected_logic_result=cases[0].expected_logic_result,
    )
    review = review_surface_probe((altered,))
    assert review["ok"] is False
    assert review["errors"] == 1


def test_p4_111j_generated_probe_is_independently_reviewable():
    payload = build_probe()
    path = ROOT / "docs" / "evaluation" / "surface-probe-v2.json"
    # The committed artifact must be exactly what the deterministic generator
    # produces; otherwise a hand-edited expected JIR could bypass the probe
    # construction contract.
    assert len(payload["cases"]) == 24
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    cases = load_surface_probe(path)
    review = review_surface_probe(cases)
    assert review["ok"] is True
    assert review["matched"] == 24
