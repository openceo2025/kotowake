"""Artificial distributions and world-family IDs only; no evaluation corpus."""
import copy
import math
import random

import pytest

from kotowake.v3.learning.metrics import action, calibrate, compare_families, summarize
from kotowake.v3.research_data.experiment import SPEC, noninferiority_upper


def row(names=("アキ",), probabilities=((1, 1),), *, split="dev_tune", family="artificial-0"):
    return {"split": split, "family_id": family,
            "gold": {"names": list(names), "probabilities": [list(p) for p in probabilities]}}


def prediction(probabilities=(0.8, 0.2), *, names=("アキ", "ハル"), complete=True, threshold=0.5):
    value = {"names": list(names),
             "probabilities": None if probabilities is None else list(probabilities),
             "complete": complete}
    return {**value, **action(value, threshold)}


def grid(predictions):
    return {temperature: copy.deepcopy(predictions) for temperature in SPEC["calibration"]["temperatures"]}


def test_action_is_gold_free_and_tie_uses_inventory_order():
    pred = {"names": ["ハル", "アキ"], "probabilities": [0.5, 0.5], "complete": True}
    before = copy.deepcopy(pred)
    assert action(pred, 0.5) == {"route": "ANSWER", "answer": "ハル"}
    assert action(pred, 0.75) == {"route": "CLARIFY", "answer": None}
    assert action(pred, None) == {"route": "CLARIFY", "answer": None}
    assert pred == before


def test_incomplete_without_inventory_or_distribution_stays_incomplete():
    pred = {"complete": False, "names": [], "probabilities": None}
    for threshold in (0.5, 1, None):
        assert action(pred, threshold) == {"route": "INCOMPLETE", "answer": None}


@pytest.mark.parametrize("probabilities", [(float("nan"), 0), (float("inf"), 0),
                                            (-0.1, 1.1), (0.5, 0.4), (True, 0), (0.5,)])
def test_invalid_completed_distribution_is_not_repaired(probabilities):
    with pytest.raises(ValueError):
        action({"names": ["アキ", "ハル"], "probabilities": probabilities, "complete": True}, 0.5)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -0.1, 1.1, True])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        action(prediction(), threshold)


def test_probability_float32_tolerance_does_not_renormalize():
    pred = prediction((0.6000000238418579, 0.4000000059604645))
    result = summarize([row()], [pred])
    assert result["NLL"] == -math.log(pred["probabilities"][0])


def test_distribution_scoring_aligns_names_and_preserves_positive_mass_zero():
    rows = [row(("ハル", "アキ"), ((1, 4), (3, 4))), row()]
    preds = [prediction((0.75, 0.25)), prediction((0, 1))]
    result = summarize(rows, preds)
    assert result["per_row_scores"][0]["NLL"] == pytest.approx(-.75 * math.log(.75) - .25 * math.log(.25))
    assert result["per_row_scores"][0]["Brier"] == 0
    assert math.isinf(result["NLL"])
    assert result["per_row_scores"][1]["Brier"] == 2
    assert result["Brier"] == 1
    assert result["wrong"] == 2  # Ambiguous supported assertion is still wrong.
    assert result["gold_set_consistent_answers"] == 1


def test_zero_gold_mass_does_not_produce_nan_nll():
    result = summarize([row()], [prediction((1, 0))])
    assert result["NLL"] == 0
    assert result["Brier"] == 0


def test_incomplete_kept_in_action_denominator_and_null_score():
    rows = [row(), row(), row(), row(("アキ", "ハル"), ((1, 2), (1, 2)))]
    preds = [prediction((1, 0)), prediction(complete=False, probabilities=None),
             prediction(threshold=None), prediction((.5, .5))]
    result = summarize(rows, preds)
    assert result["coverage"] == .5
    assert result["selective_error"] == .5
    assert result["answer_accuracy"] == .25
    assert result["unnecessary_clarification"] == 1
    assert result["unnecessary_clarification_rate"] == pytest.approx(1 / 3)
    assert result["missed_necessary_clarification"] == 1
    assert result["missed_necessary_clarification_rate"] == 1
    assert result["applicable_count"] == 3
    assert result["incomplete_count"] == result["search_failures"] == 1
    assert result["per_row_scores"][1] == {"NLL": None, "Brier": None}


def test_all_incomplete_is_not_perfect_accuracy():
    result = summarize([row()], [prediction(complete=False, probabilities=None)])
    assert result["answer_accuracy"] == result["coverage"] == 0
    assert result["selective_error"] is None
    assert result["NLL"] is result["Brier"] is None
    assert result["applicable_count"] == 0


def test_completed_oracle_miss_is_scored_not_rerouted():
    pred = prediction((0, 1))
    before = copy.deepcopy(pred)
    result = summarize([row()], [pred])
    assert result["wrong"] == 1
    assert result["incomplete_count"] == 0
    assert pred == before and pred["route"] == "ANSWER"


@pytest.mark.parametrize("change", [
    {"complete": False, "route": "ANSWER"},
    {"route": "INCOMPLETE", "answer": None},
    {"answer": "ハル"}, {"route": "CLARIFY", "answer": "アキ"},
])
def test_inconsistent_saved_action_rejected(change):
    with pytest.raises(ValueError):
        summarize([row()], [{**prediction(), **change}])


@pytest.mark.parametrize("bad", [row(("別名",)), row(probabilities=((1, 2),)),
                                  row(probabilities=((True, 1),)),
                                  row(("アキ", "アキ"), ((1, 2), (1, 2)))])
def test_invalid_scoring_target_or_domain_fails_closed(bad):
    with pytest.raises(ValueError):
        summarize([bad], [prediction()])


def test_temperature_minimum_nll_then_maximum_safe_coverage():
    rows = [row(), row(("ハル",))]
    values = {.5: [prediction((.6, .4)), prediction((.1, .9))],
              1: [prediction((.8, .2)), prediction((.1, .9))],
              2: [prediction((.7, .3)), prediction((.1, .9))]}
    before = copy.deepcopy((rows, values))
    result = calibrate(rows, values)
    assert result["temperature"] == 1
    assert result["threshold"] == .75  # Same coverage as .5; higher threshold wins.
    assert (rows, values) == before


def test_temperature_tie_nearest_one_and_all_infinite_fallback():
    rows = [row()]
    assert calibrate(rows, grid([prediction()]))["temperature"] == 1
    result = calibrate(rows, grid([prediction((0, 1))]))
    assert result["temperature"] == 1
    assert result["threshold"] is None
    assert all(math.isinf(value["NLL"]) for value in result["temperature_scores"])


def test_temperature_nonunit_tie_chooses_nearest_one():
    values = {.5: [prediction((.9, .1))], 1: [prediction((.8, .2))],
              2: [prediction((.9, .1))]}
    assert calibrate([row()], values)["temperature"] == .5


def test_threshold_refuses_ambiguous_commits_even_if_inside_gold_set():
    rows = [row(("アキ", "ハル"), ((1, 2), (1, 2)))]
    assert calibrate(rows, grid([prediction((.5, .5))]))["threshold"] is None


def test_threshold_keeps_safe_subset_without_dropping_other_rows():
    rows = [row(), row(("ハル",))]
    result = calibrate(rows, grid([prediction((1, 0)), prediction((.8, .2))]))
    assert result["threshold"] == 1
    selected = [value for value in result["threshold_scores"] if value["threshold"] == 1][0]
    assert selected["coverage"] == .5
    assert selected["selective_error"] == 0


def test_exact_one_percent_empirical_error_is_eligible():
    rows = [row() for _ in range(99)] + [row(("ハル",))]
    result = calibrate(rows, grid([prediction((1, 0)) for _ in rows]))
    assert result["threshold"] == 1
    rows[0] = row(("ハル",))
    assert calibrate(rows, grid([prediction((1, 0)) for _ in rows]))["threshold"] is None


def test_all_incomplete_calibration_has_null_scores_and_abstains():
    result = calibrate([row()], grid([prediction(complete=False, probabilities=None)]))
    assert result["temperature"] == 1 and result["threshold"] is None
    assert all(value["NLL"] is None and value["applicable_count"] == 0
               and value["incomplete_count"] == 1 for value in result["temperature_scores"])


def test_calibration_refuses_eval_rows_missing_grid_and_temperature_dependent_failure():
    with pytest.raises(ValueError):
        calibrate([row(split="dev_eval")], grid([prediction()]))
    with pytest.raises(ValueError):
        calibrate([row()], {1: [prediction()]})
    values = grid([prediction()])
    values[2] = [prediction(complete=False, probabilities=None)]
    with pytest.raises(ValueError, match="completion mask"):
        calibrate([row()], values)
    values = grid([prediction()])
    values[2] = [prediction(names=("ハル", "アキ"))]
    with pytest.raises(ValueError, match="name inventory"):
        calibrate([row()], values)


def comparison_fixture(mode="all_correct"):
    rows = [row(split="dev_eval", family=f"artificial-{family:02}")
            for family in range(16) for _ in range(12)]
    seeds = []
    for seed in range(3):
        arms = {arm: [] for arm in ("top1", "mixture", "direct")}
        for index, _ in enumerate(rows):
            family = index // 12
            for arm in arms:
                if mode == "all_abstain":
                    value = prediction((1, 0), threshold=None)
                elif mode == "paired":
                    # A family is correlated over its 12 rows and all 3 seeds.
                    answer = arm != "top1" or family >= 8
                    value = prediction((1, 0), threshold=.5 if answer else None)
                elif mode == "seed_effect":
                    value = prediction((1, 0), threshold=.5 if arm != "top1" or seed == 0 else None)
                else:
                    value = prediction((1, 0))
                arms[arm].append(value)
        seeds.append(arms)
    return rows, seeds


def test_zero_observed_errors_keep_positive_noninferiority_uncertainty():
    rows, seeds = comparison_fixture()
    result = compare_families(rows, seeds)
    assert result["decision"] == "HOLD"
    assert result["noninferiority_upper_95"] == pytest.approx(noninferiority_upper([(0, 1)] * 16, [(0, 1)] * 16))
    assert result["noninferiority_upper_95"] > .01
    assert result["coverage_gain"] == result["coverage_gain_lower_95"] == 0
    assert result["arms"]["top1"]["pooled"]["rows"] == 16 * 12 * 3
    assert result["pilot_power_warning"]


def test_all_abstention_cannot_pass_and_zero_denominator_indeterminate():
    result = compare_families(*comparison_fixture("all_abstain"))
    assert result["decision"] == "HOLD"
    assert result["noninferiority_upper_95"] is None
    assert result["noninferiority_status"] == "INDETERMINATE"
    assert result["selective_error_difference"] is None
    assert "zero_answer_denominator" in result["hold_reasons"]


def test_bootstrap_pairs_whole_families_not_rows_or_seeds():
    rows, seeds = comparison_fixture("paired")
    before = copy.deepcopy((rows, seeds))
    result = compare_families(rows, seeds)
    rng = random.Random(20260913)
    independently_sampled = sorted(sum(rng.randrange(16) < 8 for _ in range(16)) / 16
                                   for _ in range(10000))
    position = .05 * (len(independently_sampled) - 1)
    expected = (independently_sampled[math.floor(position)] * (1 - position % 1)
                + independently_sampled[math.ceil(position)] * (position % 1))
    assert result["coverage_gain"] == .5
    assert result["coverage_gain_lower_95"] == expected
    assert result["coverage_gain_lower_95"] > 0
    assert result["decision"] == "HOLD"  # Pilot cannot establish 1% noninferiority.
    assert (rows, seeds) == before
    again = compare_families(rows, seeds)
    assert again == result


def test_seed_replicates_averaged_inside_family():
    result = compare_families(*comparison_fixture("seed_effect"))
    assert result["family_count"] == 16 and result["seed_count"] == 3
    assert result["coverage_gain"] == pytest.approx(2 / 3)
    assert result["coverage_gain_lower_95"] == pytest.approx(2 / 3)
    assert all(family["top1"]["committed_per_row"] == pytest.approx(1 / 3)
               for family in result["families"])
    assert [seed["coverage"] for seed in result["arms"]["top1"]["seeds"]] == [1, 0, 0]


def test_comparison_rejects_missing_family_row_seed_arm_or_wrong_split():
    rows, seeds = comparison_fixture()
    with pytest.raises(ValueError, match="16 families"):
        compare_families(rows[:-1], seeds)
    with pytest.raises(ValueError, match="three arms"):
        compare_families(rows, seeds[:2])
    partial = copy.deepcopy(seeds)
    del partial[0]["direct"]
    with pytest.raises(ValueError, match="three arms"):
        compare_families(rows, partial)
    partial = copy.deepcopy(seeds)
    partial[0]["direct"].pop()
    with pytest.raises(ValueError, match="one prediction"):
        compare_families(rows, partial)
    wrong_split = copy.deepcopy(rows)
    wrong_split[0]["split"] = "train"
    with pytest.raises(ValueError, match="dev_eval"):
        compare_families(wrong_split, seeds)
