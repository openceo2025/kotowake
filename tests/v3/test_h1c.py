import json

import pytest

from kotowake.v3.h1b import runner as h1b
from kotowake.v3.h1c.runner import judge, prepare_cross


def _write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(h1b._line(r) for r in records))


def test_prepare_cross_reuses_v1_and_requires_identical_v2_requests(tmp_path, monkeypatch):
    monkeypatch.setitem(h1b.EVAL, "worlds", 4)
    source = tmp_path / "data/v3/h1b/run-x"
    h1b.prepare(tmp_path, source, "c")
    for condition in ("direct", "reasoned", "hybrid_sentence"):
        for surface in ("S1", "S2"):
            _write(source / "responses" / "g" / f"{condition}-{surface}.jsonl", [{"id": condition + surface}])
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    settings = prepare_cross(tmp_path, tmp_path / "cross", source, "g", "g+q")
    assert {p: p.read_bytes() for p in source.rglob("*") if p.is_file()} == before
    assert settings["set"] == "cross" and settings["view2_version"] == "c" and settings["v1_model"] == "g"
    for name in ("questions.jsonl", "gold.jsonl", "requests-view2-S1.jsonl"):
        assert (tmp_path / "cross" / name).read_bytes() == (source / name).read_bytes()
    assert (tmp_path / "cross/responses/g+q/hybrid_sentence-S2.jsonl").read_bytes() == \
        (source / "responses/g/hybrid_sentence-S2.jsonl").read_bytes()
    assert not (tmp_path / "cross/responses/g+q/view2-S1.jsonl").exists()
    with pytest.raises(FileExistsError):
        prepare_cross(tmp_path, tmp_path / "cross", source, "g", "g+q")
    (source / "requests-view2-S1.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="differ"):
        prepare_cross(tmp_path, tmp_path / "cross2", source, "g", "g+q")


def test_judge_rule_matches_the_plan():
    def entry(caught, wrong, ideal):
        return {"lines": {"S1:owns": {"lines": 500, "v1_right": 485, "caught": caught}},
                "checked": {"wrong": wrong, "ideal": ideal}}
    same = entry(0, 1, 196)
    assert judge(entry(8, 1, 194), same)["decision"] == "CONTINUE"
    assert judge(entry(7, 0, 199), same)["decision"] == "REVISIT"
    assert judge(entry(15, 2, 199), same)["decision"] == "REVISIT"
    assert judge(entry(15, 0, 193), same)["decision"] == "REVISIT"
    result = judge(entry(9, 0, 197), same)
    assert result["s1_ownership_misread"] == 15 and result["same_model_caught"] == 0
