"""R3 calibration and held-out reporting, not an inference or gold-repair path.

Actions use predictions alone. Distribution scores use the exact R2 referent
pushforward target, which is not an estimate of human confidence. Brier is the
sum, not the mean, of the two name-coordinate squared errors. Float32 probability
sums are checked to 1e-6, but are never silently renormalized.
"""
import math
import random
from collections import Counter
from fractions import Fraction
from numbers import Real

from ..research_data.experiment import SPEC, action_counts, noninferiority_upper


_ARMS = ("top1", "mixture", "direct")


def _distribution(prediction):
    if type(prediction.get("complete")) is not bool:
        raise ValueError("prediction complete must be a boolean")
    if not prediction["complete"]:
        # Failed lexical inventory or search need not produce a name domain.
        return None
    names = prediction.get("names")
    probabilities = prediction.get("probabilities")
    if (not isinstance(names, (list, tuple)) or len(names) != 2
            or any(type(name) is not str or not name for name in names)
            or len(set(names)) != 2):
        raise ValueError("complete prediction requires two distinct names")
    if not isinstance(probabilities, (list, tuple)) or len(probabilities) != 2:
        raise ValueError("complete prediction requires two probabilities")
    if any(isinstance(value, bool) or not isinstance(value, Real)
           or not math.isfinite(value) or not 0 <= value <= 1
           for value in probabilities):
        raise ValueError("probabilities must be finite numbers in [0, 1]")
    if not math.isclose(math.fsum(probabilities), 1, rel_tol=0, abs_tol=1e-6):
        raise ValueError("complete prediction probabilities must sum to one")
    return tuple(names), tuple(float(value) for value in probabilities)


def _gold(row):
    gold = row["gold"]
    names, ratios = gold["names"], gold["probabilities"]
    if (not isinstance(names, (list, tuple)) or not 1 <= len(names) <= 2
            or any(type(name) is not str or not name for name in names)
            or len(set(names)) != len(names)
            or not isinstance(ratios, (list, tuple)) or len(ratios) != len(names)):
        raise ValueError("invalid gold name distribution")
    values = []
    for ratio in ratios:
        if (not isinstance(ratio, (list, tuple)) or len(ratio) != 2
                or any(type(value) is not int or value <= 0 for value in ratio)):
            raise ValueError("gold probabilities require positive integer ratios")
        values.append(Fraction(*ratio))
    if sum(values) != 1:
        raise ValueError("gold probabilities must sum exactly to one")
    return dict(zip(names, values))


def _scores(rows, predictions):
    if not rows or len(rows) != len(predictions):
        raise ValueError("one prediction per nonempty row required")
    result = []
    for row, prediction in zip(rows, predictions):
        gold = _gold(row)
        distribution = _distribution(prediction)
        if distribution is None:
            result.append({"NLL": None, "Brier": None})
            continue
        names, probabilities = distribution
        if not set(gold).issubset(names):
            raise ValueError("predicted name domain does not contain gold support")
        target = [float(gold.get(name, 0)) for name in names]
        nll = 0.0
        for mass, probability in zip(target, probabilities):
            if mass:
                if probability == 0:
                    nll = math.inf
                    break
                nll -= mass * math.log(probability)
        brier = math.fsum((mass - probability) ** 2
                          for mass, probability in zip(target, probabilities))
        result.append({"NLL": nll, "Brier": brier})
    return result


def _mean_score(scores, key):
    values = [score[key] for score in scores if score[key] is not None]
    return math.fsum(values) / len(values) if values else None


def action(prediction, threshold):
    """Choose a name-only experimental action without reading gold or a row.

    An incomplete prediction always stays incomplete. ``None`` means abstain on
    every complete row, and ties use the declared inventory order, not sorting.
    """
    distribution = _distribution(prediction)
    if distribution is None:
        return {"route": "INCOMPLETE", "answer": None}
    if threshold is None:
        return {"route": "CLARIFY", "answer": None}
    if (isinstance(threshold, bool) or not isinstance(threshold, Real)
            or not math.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("threshold must be None or a finite number in [0, 1]")
    names, probabilities = distribution
    best = max(range(len(names)), key=probabilities.__getitem__)
    if probabilities[best] >= threshold:
        return {"route": "ANSWER", "answer": names[best]}
    return {"route": "CLARIFY", "answer": None}


def calibrate(rows, predictions_by_temperature):
    """Select the sealed temperature/threshold grid using dev_tune only.

    Probabilities are already computed by the caller at each temperature; this
    function does not transform, repair, or reweight them. Temperature must not
    change the completion mask or name inventory, hence the scoring denominator.
    """
    spec = SPEC["calibration"]
    if not rows or any(row.get("split") != spec["split"] for row in rows):
        raise ValueError("calibration requires nonempty dev_tune rows")
    temperatures = tuple(spec["temperatures"])
    if (any(isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) for value in predictions_by_temperature)
            or set(predictions_by_temperature) != set(temperatures)):
        raise ValueError("calibration must use the sealed temperature grid")
    scores_by_temperature = {}
    signature = None
    for temperature in temperatures:
        predictions = predictions_by_temperature[temperature]
        scores_by_temperature[temperature] = _scores(rows, predictions)
        current = []
        for prediction in predictions:
            distribution = _distribution(prediction)
            current.append(None if distribution is None else distribution[0])
        if signature is not None and current != signature:
            raise ValueError("temperature changed completion mask or name inventory")
        signature = current
    nlls = {temperature: _mean_score(scores, "NLL")
            for temperature, scores in scores_by_temperature.items()}
    finite = [temperature for temperature in temperatures
              if nlls[temperature] is not None and math.isfinite(nlls[temperature])]
    temperature = (min(finite, key=lambda value: (nlls[value], abs(value - 1), value))
                   if finite else 1)
    predictions = predictions_by_temperature[temperature]
    threshold = None
    best_coverage = -1.0
    threshold_reports = []
    for value in spec["thresholds"]:
        actions = [action(prediction, value) for prediction in predictions]
        counts = action_counts(rows, actions)
        threshold_reports.append({"threshold": value, **counts})
        if (counts["committed"] and
                counts["selective_error"] <= spec["max_empirical_selective_error"]
                and (counts["coverage"] > best_coverage
                     or (counts["coverage"] == best_coverage
                         and (threshold is None or value > threshold)))):
            threshold, best_coverage = value, counts["coverage"]
    return {
        "temperature": temperature, "threshold": threshold,
        "temperature_scores": [
            {"temperature": value, "NLL": nlls[value],
             "applicable_count": sum(score["NLL"] is not None
                                     for score in scores_by_temperature[value]),
             "incomplete_count": sum(score["NLL"] is None
                                     for score in scores_by_temperature[value])}
            for value in temperatures],
        "threshold_scores": threshold_reports,
        "selection": "dev_tune empirical error, not a held-out safety guarantee",
    }


def summarize(rows, predictions):
    """Score flat predictions containing distribution plus route/answer fields.

    Answer accuracy is correct commitments divided by *all* rows; selective
    error uses only commitments. Incomplete rows stay in every action count,
    with null distribution scores and explicit applicable denominators.
    """
    scores = _scores(rows, predictions)
    for prediction in predictions:
        route = prediction.get("route")
        if not prediction["complete"]:
            if route != "INCOMPLETE":
                raise ValueError("incomplete predictions must retain INCOMPLETE")
        elif route not in ("ANSWER", "CLARIFY"):
            raise ValueError("complete predictions require ANSWER or CLARIFY")
        if route == "ANSWER":
            if prediction.get("answer") != action(prediction, 0)["answer"]:
                raise ValueError("ANSWER must use the predicted maximum and inventory tie order")
    counts = action_counts(rows, predictions)
    singleton = sum(len(row["gold"]["names"]) == 1 for row in rows)
    ambiguous = len(rows) - singleton
    incomplete = sum(not prediction["complete"] for prediction in predictions)
    correct = counts["committed"] - counts["wrong"]
    return {
        **counts, "correct": correct, "answer_accuracy": correct / len(rows),
        "answered_accuracy": correct / counts["committed"] if counts["committed"] else None,
        "gold_singleton_count": singleton, "gold_ambiguous_count": ambiguous,
        "unnecessary_clarification_rate": counts["unnecessary_clarification"] / singleton
        if singleton else None,
        "missed_necessary_clarification_rate": counts["missed_necessary_clarification"] / ambiguous
        if ambiguous else None,
        "gold_set_consistent_answers": sum(
            prediction["route"] == "ANSWER" and prediction["answer"] in row["gold"]["names"]
            for row, prediction in zip(rows, predictions)),
        "NLL": _mean_score(scores, "NLL"), "Brier": _mean_score(scores, "Brier"),
        "applicable_count": len(rows) - incomplete, "incomplete_count": incomplete,
        "search_failures": incomplete, "per_row_scores": scores,
    }


def _linear_quantile(ordered, quantile):
    """Linearly interpolated empirical quantile, fixed before evaluation."""
    position = (len(ordered) - 1) * quantile
    low, high = math.floor(position), math.ceil(position)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def compare_families(rows, seed_predictions):
    """Paired 16-family pilot; average 12 rows and all three seeds per family.

    Seeds are repeated measurements, not extra independent worlds. Only the
    mixture-minus-top1 comparison determines the predeclared continuation gate.
    Direct-answer performance is reported descriptively under the same rows.
    """
    spec = SPEC["comparison"]
    if not rows or any(row.get("split") != spec["split"] for row in rows):
        raise ValueError("family comparison requires dev_eval rows")
    if any(type(row.get("family_id")) is not str or not row["family_id"] for row in rows):
        raise ValueError("every comparison row requires a family identifier")
    families = Counter(row["family_id"] for row in rows)
    if (len(families) != spec["independent_families"]
            or set(families.values()) != {spec["rows_per_family"]}):
        raise ValueError("comparison requires all 16 families with 12 rows each")
    if (len(seed_predictions) != len(SPEC["training_seeds"])
            or any(set(seed) != set(_ARMS) for seed in seed_predictions)):
        raise ValueError("comparison requires all three arms for each of three seeds")
    summaries = {arm: [summarize(rows, seed[arm]) for seed in seed_predictions]
                 for arm in _ARMS}
    pooled = {
        arm: summarize(rows * len(seed_predictions),
                       [prediction for seed in seed_predictions for prediction in seed[arm]])
        for arm in _ARMS}
    rates = {arm: [] for arm in _ARMS}
    family_reports = []
    for family in sorted(families):
        indices = [index for index, row in enumerate(rows) if row["family_id"] == family]
        family_rows = [rows[index] for _ in seed_predictions for index in indices]
        report = {"family_id": family, "rows_per_seed": len(indices),
                  "seed_count": len(seed_predictions)}
        for arm in _ARMS:
            predictions = [seed[arm][index] for seed in seed_predictions for index in indices]
            counts = action_counts(family_rows, predictions)
            wrong_rate = counts["wrong"] / counts["rows"]
            commit_rate = counts["coverage"]
            rates[arm].append((wrong_rate, commit_rate))
            report[arm] = {"wrong_per_row": wrong_rate, "committed_per_row": commit_rate}
        family_reports.append(report)
    differences = [mixture[1] - top1[1]
                   for mixture, top1 in zip(rates["mixture"], rates["top1"])]
    count = len(families)
    gain = math.fsum(differences) / count
    rng = random.Random(spec["bootstrap_seed"])
    bootstrap = sorted(math.fsum(differences[rng.randrange(count)] for _ in range(count)) / count
                       for _ in range(spec["bootstrap_replicates"]))
    lower = _linear_quantile(bootstrap, spec["coverage_lower_quantile"])
    upper = noninferiority_upper(rates["mixture"], rates["top1"])
    mixture_error, top1_error = pooled["mixture"]["selective_error"], pooled["top1"]["selective_error"]
    error_difference = (mixture_error - top1_error
                        if mixture_error is not None and top1_error is not None else None)
    reasons = []
    if gain < spec["minimum_coverage_gain"]:
        reasons.append("coverage_gain_below_required_0.05")
    if lower <= 0:
        reasons.append("paired_coverage_improvement_not_supported")
    if upper is None:
        reasons.append("noninferiority_indeterminate")
    elif upper > spec["noninferiority_error_margin"]:
        reasons.append("noninferiority_not_demonstrated")
    if not pooled["mixture"]["committed"] or not pooled["top1"]["committed"]:
        reasons.append("zero_answer_denominator")
    return {
        "decision": "HOLD" if reasons else "CONTINUE", "hold_reasons": reasons,
        "family_count": count, "rows_per_family": spec["rows_per_family"],
        "seed_count": len(seed_predictions), "unit": spec["unit"],
        "coverage_gain": gain, "coverage_gain_lower_95": lower,
        "selective_error_difference": error_difference,
        "noninferiority_upper_95": upper,
        "noninferiority_status": "INDETERMINATE" if upper is None
        else ("PASS" if upper <= spec["noninferiority_error_margin"] else "NOT_DEMONSTRATED"),
        "bootstrap": {"seed": spec["bootstrap_seed"],
                      "replicates": spec["bootstrap_replicates"],
                      "lower_quantile": spec["coverage_lower_quantile"],
                      "quantile_method": "linear", "resampling_unit": "paired_world_family"},
        "error_bound": spec["error_bound"], "pilot_power_warning": spec["pilot_power_warning"],
        "mixture_minus_direct_coverage": pooled["mixture"]["coverage"] - pooled["direct"]["coverage"],
        "families": family_reports,
        "arms": {arm: {"seeds": summaries[arm], "pooled": pooled[arm]} for arm in _ARMS},
    }
