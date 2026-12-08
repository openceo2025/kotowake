import json

import pytest

from kotowake.v3.research_data.audit import gold
from kotowake.v3.research_data.experiment import SPEC
from kotowake.v3.research_data.generate import draft_rows
from kotowake.v3.r3j import runner
from kotowake.v3.r3j.input import Tokenizer, encode_slots
from kotowake.v3.r3j.worlds import holdout_structures


def development_rows():
    rows = [dict(row, gold=gold(row["world"], row["query"]), review_status="independently_reviewed")
            for row in draft_rows() if row["split"] in ("train", "dev_tune")]
    return ([row for row in rows if row["split"] == "train"],
            [row for row in rows if row["split"] == "dev_tune"])


def oracle_prediction(row, *, hops=None):
    """Head logits that state the gold world and query; scoring-test input only."""
    item = encode_slots(row["text"], Tokenizer("bytes"))
    target = runner.training_target(row, item)
    heads = {"name": [[9. if n == value else -9. for n in range(2)] for value in target["name"]],
             "edge": [[9. if value else -9. for value in line] for line in target["edge"]],
             "direct": [0., 0.]}
    target = dict(target, hops=target["hops"] if hops is None else hops)
    for key, size in (("anchor", 6), ("focus", 7), ("hops", 4)):
        heads[key] = [9. if i == target[key] else -9. for i in range(size)]
    return {"complete": True, "labels": list(item.labels), "names": list(item.names),
            "heads": heads, "unknown_tokens": 0}


def test_baseline_schedule_is_the_sealed_r2_budget_and_arms_are_well_formed():
    assert runner.SCHEDULES["r3"] == {"updates": SPEC["training"]["max_updates"],
                                      "lr": SPEC["training"]["lr"], "warmup": 0, "cosine": False}
    assert runner.SCHEDULES["long"]["updates"] > runner.SCHEDULES["r3"]["updates"]
    assert {options["schedule"] for options in runner.ARMS.values()} == set(runner.SCHEDULES)
    assert {options["family"] for options in runner.ARMS.values()} == {"legacy", "slot"}
    for name in runner.ARMS:
        adapter = runner.ArmAdapter(name, ["文『a』"])
        assert adapter.legacy == (adapter.tokenizer is None)
    with pytest.raises(ValueError):
        runner.ArmAdapter("unregistered", [])


def test_generated_sets_are_separated_from_every_r2_split():
    train, tune = development_rows()
    generated = runner.build_datasets(train, tune)
    assert {name: len(rows) for name, rows in generated.items()} == {
        "train_augmented": 960, "holdout_recipe": 804, "holdout_random": 804}
    train_families = {row["family_id"] for row in train}
    assert {row["family_id"] for row in generated["train_augmented"]} == train_families
    held_out = {row["family_id"] for row in generated["holdout_recipe"]}
    assert held_out == {row["family_id"] for row in generated["holdout_random"]}
    assert len(held_out) == 67
    every_r2_family = {row["family_id"] for row in draft_rows()}
    assert len(every_r2_family) == 64 and not held_out & every_r2_family
    assert all(row["world"]["name_domain"] in (["ソラ", "リク"], ["リク", "ソラ"])
               for row in generated["holdout_recipe"] + generated["holdout_random"])

    leaked = [dict(row) for row in tune]
    leaked[0]["text"] = train[0]["text"]
    with pytest.raises(ValueError, match="also appears in training"):
        runner.build_datasets(train, leaked)


def test_structure_and_response_scoring_on_stated_gold():
    train, tune = development_rows()
    generated = runner.build_datasets(train, tune)
    rows = {"dev_tune": tune, "holdout_recipe": generated["holdout_recipe"][:24],
            "holdout_random": generated["holdout_random"][:24]}
    raw = {split: [oracle_prediction(row) for row in split_rows] for split, split_rows in rows.items()}
    structure = runner.score_structure(tune, raw["dev_tune"])
    assert all(value["correct"] == value["total"] for value in structure["scores"].values())
    assert structure["scores"]["name"]["total"] == 6 * len(tune)
    response = runner.score_responses(rows, raw)
    for split, split_rows in rows.items():
        for route in ("top1", "mixture"):
            summary = response["splits"][split][route]
            assert summary["ideal_behavior"] == len(split_rows)
            assert summary["wrong"] == 0 and summary["unnecessary_clarification"] == 0
            assert summary["families_all_ideal"] == summary["families"]
            assert summary["not_ideal_by_variant"] == {}

    depth_rows = [row for row in tune if row["variant"] == "depth"]
    wrong = [oracle_prediction(row, hops=1) for row in depth_rows]
    damaged = runner.score_structure(depth_rows, wrong)
    assert damaged["scores"]["hops"]["correct"] == 0
    assert damaged["scores"]["program_exact"]["correct"] == 0
    assert damaged["scores"]["world_exact"]["correct"] == len(depth_rows)
    incomplete = runner.score_structure(depth_rows, [{"complete": False, "reason": "x"}] * len(depth_rows))
    assert incomplete["incomplete"] == len(depth_rows)
    assert all(value["correct"] == 0 for value in incomplete["scores"].values())


def test_end_to_end_run_resumes_without_retraining_and_rescoring_is_separate(monkeypatch, tmp_path):
    train, tune = development_rows()
    small_train, small_tune = train[:12], tune[:12]
    structures = holdout_structures()[:1]
    monkeypatch.setattr(runner, "_load_r2", lambda root: (small_train, small_tune))
    monkeypatch.setattr(runner, "holdout_structures", lambda: structures)
    monkeypatch.setattr(runner, "_source_hashes", lambda root: {})
    monkeypatch.setitem(runner.AUGMENT, "per_family", 1)
    monkeypatch.setitem(runner.HOLDOUT_RANDOM, "per_family", 2)
    for schedule in runner.SCHEDULES.values():
        monkeypatch.setitem(schedule, "updates", 2)
    arms = ("r3i_opaque_short", "slot_binding__mean_pool", "slot_binding__augmented")
    output = tmp_path / "run"
    report = runner.run(tmp_path, output, device="cpu", arms=arms, seeds=(0,))

    assert json.loads((output / "result.json").read_text(encoding="utf-8")) == json.loads(
        json.dumps(runner._json_safe(report)))
    for arm in arms:
        entry = report["arms"][arm]["0"]
        assert entry["measured"] and entry["training"]["updates"] == 2
        assert set(entry["structure"]) == {"train", "dev_tune", "holdout_recipe", "holdout_random"}
        assert entry["structure"]["holdout_recipe"]["rows"] == 12
        assert entry["structure"]["holdout_random"]["rows"] == 2
        assert entry["structure"]["dev_tune"]["unknown_tokens"] == 0
        assert set(entry["response"]["splits"]) == set(runner.EVALUATION_SPLITS)
        bundle = json.loads((output / "seed-0" / arm / "predictions.json").read_text(encoding="utf-8"))
        assert all("gold" not in prediction and "world" not in prediction
                   for split in bundle["raw"].values() for prediction in split)
    assert report["arms"]["slot_binding__augmented"]["0"]["training"]["training_rows"] == 12 + 1
    assert report["arms"]["slot_binding__mean_pool"]["0"]["training"]["training_rows"] == 12
    assert len(runner.summary_lines(report)) == len(arms) * (1 + len(runner.EVALUATION_SPLITS))
    settings = json.loads((output / "settings.json").read_text(encoding="utf-8"))
    assert settings["allowed_r2_splits"] == ["train", "dev_tune"]

    monkeypatch.setattr(runner, "train_job", lambda *a, **k: pytest.fail("a saved job was retrained"))
    assert runner.run(tmp_path, output, device="cpu", arms=arms, seeds=(0,)) == report
    rescored = runner.score_run(tmp_path, output, arms=arms, seeds=(0,), result_name="result-2.json")
    assert rescored == report and (output / "result-2.json").exists()


def test_stalled_job_is_recorded_as_not_measured(monkeypatch, tmp_path):
    train, tune = development_rows()
    monkeypatch.setattr(runner, "_load_r2", lambda root: (train[:12], tune[:12]))
    monkeypatch.setattr(runner, "holdout_structures", lambda: holdout_structures()[:1])
    monkeypatch.setattr(runner, "_source_hashes", lambda root: {})
    monkeypatch.setitem(runner.AUGMENT, "per_family", 1)
    monkeypatch.setitem(runner.HOLDOUT_RANDOM, "per_family", 1)
    for schedule in runner.SCHEDULES.values():
        monkeypatch.setitem(schedule, "updates", 2)
    output = tmp_path / "run"
    report = runner.run(tmp_path, output, device="cpu", arms=("slot_binding",),
                        seeds=(0,), wall_seconds=0)
    entry = report["arms"]["slot_binding"]["0"]
    assert entry["measured"] is False and entry["training"]["stop"] == "wall_limit"
    assert entry["stalled_attempts"] == 1 and "structure" not in entry
    assert "not measured" in "\n".join(runner.summary_lines(report))
    directory = output / "seed-0" / "slot_binding"
    assert (directory / "stalled-1.json").exists()
    assert not (directory / "predictions.json").exists()

    # A stalled job measured nothing, so a later invocation may attempt it again.
    (output / "result.json").unlink()
    retried = runner.run(tmp_path, output, device="cpu", arms=("slot_binding",), seeds=(0,))
    entry = retried["arms"]["slot_binding"]["0"]
    assert entry["measured"] is True and entry["stalled_attempts"] == 1
    assert entry["training"]["stop"] == "max_updates"


def test_runner_never_names_a_protected_split():
    source = open(runner.__file__, encoding="utf-8").read()
    assert 'split="dev_eval"' not in source and '"evaluation"' not in source
    for forbidden in ("frozen", "blind", "internal"):
        assert f"/{forbidden}" not in source
