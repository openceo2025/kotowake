"""Post-prediction, slot-invariant R3-I diagnostics."""

from __future__ import annotations

import math
from collections import defaultdict

from ..research_data.experiment import SPEC
from ..research_data.world_reference import evaluate_world
from .input import canonical_decoded_world, canonical_target, target_for_model


def _ratio(numerator: int, denominator: int):
    return numerator / denominator if denominator else None


def score_structure(rows: list[dict], raw_predictions: list[dict], decoded: list[dict],
                    encoded: list) -> dict:
    """Score only persisted predictions; identity comparisons use labels/IDs."""
    if not rows or not (len(rows) == len(raw_predictions) == len(decoded) == len(encoded)):
        raise ValueError("one saved prediction and encoding per nonempty input row required")
    counts = {key: [0, 0] for key in (
        "name_assignment", "edge_binary", "anchor", "focus", "hops",
        "world_exact", "gold_program_reachable")}
    edge_tp = edge_fp = edge_fn = 0
    completed = 0
    per_row = []
    for row, raw, output, item in zip(rows, raw_predictions, decoded, encoded):
        target = canonical_target(row, item)
        target_model = target_for_model(row, item)
        complete = raw.get("complete") is True and output.get("world") is not None
        exact_world = False
        reachable = False
        if complete:
            completed += 1
            predicted = canonical_decoded_world(output, item)
            gold_by_label = {e["label"]: e["name"] for e in row["world"]["entities"]}
            gold_edges = target["edges_by_label"]
            pred_names = predicted["names_by_label"]
            pred_edges = predicted["edges_by_label"]
            name_correct = sum(pred_names.get(label) == name for label, name in gold_by_label.items())
            edge_tp += len(pred_edges & gold_edges)
            edge_fp += len(pred_edges - gold_edges)
            edge_fn += len(gold_edges - pred_edges)
            edge_correct = sum(((a, b) in pred_edges) == ((a, b) in gold_edges)
                               for a in item.labels for b in item.labels if a != b)
            exact_world = name_correct == len(gold_by_label) and pred_edges == gold_edges

            heads = raw["heads"]
            anchor_slot = max(range(len(heads["anchor"])), key=heads["anchor"].__getitem__)
            focus_slot = max(range(len(heads["focus"])), key=heads["focus"].__getitem__)
            hops = max(range(len(heads["hops"])), key=heads["hops"].__getitem__)
            predicted_anchor = item.labels[anchor_slot]
            anchor_label = item.labels[target_model["anchor"]]
            predicted_focus = None if focus_slot == 0 else item.labels[focus_slot - 1]
            focus_label = (None if target_model["focus"] == 0 else
                           item.labels[target_model["focus"] - 1])
            counts["name_assignment"][0] += name_correct
            counts["name_assignment"][1] += len(gold_by_label)
            counts["edge_binary"][0] += edge_correct
            counts["edge_binary"][1] += 30
            counts["anchor"][0] += predicted_anchor == anchor_label
            counts["focus"][0] += predicted_focus == focus_label
            counts["hops"][0] += hops == target_model["hops"]

            reference = evaluate_world(row["world"], row["query"])
            gold_refs = set(reference.refs)
            for candidate in output.get("candidates", ()):
                candidate_anchor = item.labels[candidate["anchor"]]
                candidate_refs = {item.labels[index] for index in candidate["refs"]}
                ids_by_label = {e["label"]: e["id"] for e in row["world"]["entities"]}
                if (candidate_anchor == anchor_label and candidate["hops"] == target_model["hops"]
                        and {ids_by_label[label] for label in candidate_refs} == gold_refs):
                    reachable = True
                    break
        else:
            counts["name_assignment"][1] += 6
            # An incomplete prediction contributes no edges: every gold edge is
            # a false negative, while known absent edges remain true negatives.
            edge_fn += len(target["edges_by_id"])
            counts["edge_binary"][0] += 30 - len(target["edges_by_id"])
            counts["edge_binary"][1] += 30

        counts["anchor"][1] += 1
        counts["focus"][1] += 1
        counts["hops"][1] += 1
        counts["world_exact"][0] += exact_world
        counts["world_exact"][1] += 1
        counts["gold_program_reachable"][0] += reachable
        counts["gold_program_reachable"][1] += 1
        per_row.append({"family_id": row["family_id"], "row_id": row["row_id"],
                        "complete": complete, "world_exact": exact_world,
                        "gold_program_reachable": reachable})

    tp, fp, fn = edge_tp, edge_fp, edge_fn
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else 0.0)
    return {
        "row_count": len(rows), "inventory_complete": completed,
        "inventory_completion_rate": completed / len(rows),
        "edge_precision": precision, "edge_recall": recall, "edge_f1": f1,
        "edge_tp": tp, "edge_fp": fp, "edge_fn": fn,
        "scores": {key: {"correct": value[0], "total": value[1],
                         "accuracy": _ratio(value[0], value[1])}
                   for key, value in counts.items()},
        "per_row": per_row,
    }


def family_world_exact(rows: list[dict], score: dict) -> dict:
    """Return equal-family world-exact rates and the preregistered contrast."""
    if len(rows) != len(score["per_row"]):
        raise ValueError("score rows do not match dataset")
    grouped = defaultdict(list)
    for row, result in zip(rows, score["per_row"]):
        grouped[row["family_id"]].append(bool(result["world_exact"]))
    if not grouped or any(len(values) != 12 for values in grouped.values()):
        raise ValueError("dev_tune comparison requires 12 rows per family")
    return {family: sum(values) / len(values) for family, values in sorted(grouped.items())}


def paired_response_diagnostics(rows: list[dict], predictions: list[dict]) -> dict:
    """Report preregistered paired variants after predictions have been saved."""
    if len(rows) != len(predictions) or not rows:
        raise ValueError("one saved response per nonempty row required")
    groups = defaultdict(dict)
    for row, prediction in zip(rows, predictions):
        variant = row.get("variant")
        family = row.get("family_id")
        if type(variant) is not str or type(family) is not str:
            raise ValueError("paired diagnostic rows require family and variant")
        if variant in groups[family]:
            raise ValueError("duplicate variant in a family")
        groups[family][variant] = (row, prediction)

    invariant_names = ("fact_order", "source_replay", "renamed", "irrelevant_name")
    intervention_bases = {"context_b": "context_a", "name_intervention": "context_a",
                          "anchor_intervention": "ambiguous_different_answers"}
    ambiguity_variant = "ambiguous_same_answer"
    required = (set(invariant_names) | {"context_a", "ambiguous_different_answers",
                                        ambiguity_variant, "depth", "direct"}
                | set(intervention_bases))
    invariance, interventions = [], []

    def correct(row, prediction):
        if not prediction["complete"]:
            return False
        gold_names = row["gold"]["names"]
        if len(gold_names) > 1:
            return prediction["route"] == "CLARIFY"
        return (prediction["route"] == "ANSWER"
                and prediction.get("answer") == gold_names[0])

    for family, variants in sorted(groups.items()):
        missing = required - set(variants)
        extra = set(variants) - required
        if missing or extra or len(variants) != 12:
            raise ValueError(f"family {family} has an invalid variant set; missing={sorted(missing)}, extra={sorted(extra)}")
        base_row, base = variants["ambiguous_different_answers"]
        for variant_name in invariant_names:
            row, prediction = variants[variant_name]
            left = dict(zip(base.get("names", ()), base.get("probabilities") or ()))
            right = dict(zip(prediction.get("names", ()), prediction.get("probabilities") or ()))
            l1 = (math.fsum(abs(left.get(name, 0) - right.get(name, 0))
                            for name in left.keys() | right.keys())
                  if base["complete"] and prediction["complete"] else None)
            invariance.append({"family_id": family, "variant": variant_name,
                               "same_action": (base["route"], base.get("answer")) ==
                               (prediction["route"], prediction.get("answer")),
                               "probability_l1": l1,
                               "both_correct": correct(base_row, base) and correct(row, prediction)})
        same_row, same_prediction = variants[ambiguity_variant]
        interventions.append({"family_id": family, "variant": ambiguity_variant,
                              "kind": "ambiguity_collapse", "gold_changed":
                              base_row["gold"]["names"] != same_row["gold"]["names"],
                              "both_correct": correct(base_row, base)
                              and correct(same_row, same_prediction)})
        for variant_name, base_name in intervention_bases.items():
            left_row, left_prediction = variants[base_name]
            row, prediction = variants[variant_name]
            interventions.append({"family_id": family, "variant": variant_name,
                                  "kind": "counterfactual", "gold_changed":
                                  left_row["gold"]["names"] != row["gold"]["names"],
                                  "both_correct": correct(left_row, left_prediction)
                                  and correct(row, prediction)})
    return {"invariance_pairs": invariance, "counterfactual_pairs": interventions,
            "invariance_pair_count": len(invariance),
            "counterfactual_pair_count": len(interventions)}


def primary_screen(raw_family_rates: dict[int, dict[str, dict[str, float]]],
                   action_scores: dict[int, dict[str, dict[str, dict]]]) -> dict:
    """Apply the sole exploratory gate; no substitute endpoint is permitted."""
    from .input import Arm

    candidate = Arm.OPAQUE_LENGTH_PRESERVING.value
    baseline = Arm.RAW_FIRST_SEEN.value
    expected_seeds = set(SPEC["training_seeds"])
    if set(raw_family_rates) != expected_seeds or set(action_scores) != expected_seeds:
        raise ValueError("primary screen requires the complete registered seed set")
    seeds = sorted(raw_family_rates)
    per_seed = {}
    advance = bool(seeds)
    for seed in seeds:
        candidate_families = raw_family_rates[seed][candidate]
        baseline_families = raw_family_rates[seed][baseline]
        if set(candidate_families) != set(baseline_families) or len(candidate_families) != 8:
            raise ValueError("primary comparison requires the same eight dev_tune families")
        deltas = {family: candidate_families[family] - baseline_families[family]
                  for family in sorted(baseline_families)}
        mean_delta = math.fsum(deltas.values()) / len(deltas)
        route_reports = {}
        action_veto = False
        for route in ("direct", "top1", "mixture"):
            c_action = action_scores[seed][candidate][route]
            b_action = action_scores[seed][baseline][route]
            route_veto = (
                c_action["committed"] == 0 or b_action["committed"] == 0
                or c_action["coverage"] < b_action["coverage"]
                or c_action["selective_error"] is None or b_action["selective_error"] is None
                or c_action["selective_error"] > b_action["selective_error"]
            )
            fields = ("committed", "wrong", "coverage", "selective_error", "answer_accuracy")
            route_reports[route] = {
                "baseline": {key: b_action.get(key) for key in fields},
                "candidate": {key: c_action.get(key) for key in fields},
                "veto": route_veto,
            }
            action_veto = action_veto or route_veto
        seed_pass = mean_delta > 0 and not action_veto
        advance = advance and seed_pass
        per_seed[seed] = {
            "family_deltas": deltas, "equal_family_mean_world_exact_delta": mean_delta,
            "routes": route_reports,
            "action_veto": action_veto, "exploratory_seed_pass": seed_pass,
        }
    return {
        "decision": "ADVANCE_TO_NEW_REVIEWED_CONTRACT" if advance else "HOLD",
        "meaning": "exploratory_screen_only_not_confirmation_or_adoption",
        "primary_arm": candidate, "baseline_arm": baseline,
        "primary_metric": "equal_family_mean_world_exact_delta",
        "requires_positive_family_mean_for_every_seed": True,
        "action_veto_routes": ["direct", "top1", "mixture"],
        "requires_per_seed_non_decreased_coverage_and_non_increased_selective_error_all_routes": True,
        "seeds": per_seed,
    }
