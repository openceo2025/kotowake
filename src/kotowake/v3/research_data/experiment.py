"""Pre-measurement comparison constants and conservative action accounting."""
import math

SPEC = {
    "version": "r2-comparison.1", "generation_seed": 20260912, "training_seeds": [0, 1, 2],
    "encoder": {"version": "r2-byte-transformer.1", "external_weights": None, "vocab": 259,
                "d_model": 128, "layers": 2, "heads": 4, "feedforward": 256, "dropout": .1,
                "max_bytes_including_bos_eos": 2048, "pooling": "masked_mean", "position": "learned"},
    "training": {"optimizer": "AdamW", "lr": .0003, "weight_decay": .01, "batch": 8,
                 "max_updates": 500, "gradient_clip_norm": 1, "dtype": "float32",
                 "wall_seconds_per_seed_arm": 1800, "max_vram_bytes": 8 * 1024**3},
    "inference": {"max_candidates": 64, "assignments_per_candidate": 65536,
                  "assignments_total": 4194304, "wall_seconds_per_question": 30,
                  "gold_must_not_control_route": True, "preserve_unsearched_mass": True},
    "arms": ["direct_answer_with_shared_structure_auxiliary", "top1_interpretation", "answer_mixture", "gold_program_diagnostic_only"],
    "same_checkpoint_for_top1_and_mixture": True,
    "evaluation_input": "text_and_shared_type_schema_only",
    "forbidden_evaluation_inputs": ["gold", "world", "query", "proposal_refs", "family_id", "variant"],
    "calibration": {"split": "dev_tune", "temperatures": [.5, 1, 2],
                    "temperature_objective": "NLL; tie nearest 1", "thresholds": [.5, .75, .9, .95, .99, 1],
                    "max_empirical_selective_error": .01, "selection": "max coverage; tie higher threshold; otherwise abstain"},
    "comparison": {"split": "dev_eval", "independent_families": 16, "rows_per_family": 12,
                   "minimum_coverage_gain": .05, "noninferiority_error_margin": .01,
                   "bootstrap_seed": 20260913, "bootstrap_replicates": 10000, "coverage_lower_quantile": .05,
                   "unit": "family means over 12 rows and all 3 seeds, paired by family",
                   "error_bound": "Hoeffding rectangle, 4 one-sided tails delta=.0125 each; ratio bounds",
                   "zero_denominator": "INDETERMINATE", "pilot_power_warning": True},
    "gold_distribution": "uniform_over_admissible_referents_pushforward_to_name_not_human_confidence",
    "action_error": "ANSWER on non-singleton gold names or ANSWER unequal to unique gold name",
    "required_metrics": ["coverage", "selective_error", "answer_accuracy", "unnecessary_clarification",
                         "missed_necessary_clarification", "NLL", "Brier", "oracle_reachability",
                         "search_failures", "retained_mass_status", "counterfactual_consistency",
                         "invariance_consistency", "wall_seconds", "peak_ram", "peak_vram", "latency"],
}


def action_counts(rows, predictions):
    """No predictions are repaired using gold, even on search failure."""
    if len(rows) != len(predictions) or not rows:
        raise ValueError("one prediction per nonempty row required")
    committed = wrong = unnecessary = missed = 0
    for row, prediction in zip(rows, predictions):
        route = prediction["route"]
        if route not in ("ANSWER", "CLARIFY", "INCOMPLETE"):
            raise ValueError("unsupported action in this name-only experiment")
        names = row["gold"]["names"]
        if route == "ANSWER":
            if type(prediction.get("answer")) is not str:
                raise ValueError("ANSWER requires a typed name value")
            committed += 1
            wrong += len(names) != 1 or prediction["answer"] != names[0]
        elif prediction.get("answer") is not None:
            raise ValueError("non-answer route must not assert a name")
        unnecessary += route == "CLARIFY" and len(names) == 1
        missed += route == "ANSWER" and len(names) > 1
    return {"rows": len(rows), "committed": committed, "wrong": wrong,
            "coverage": committed / len(rows), "selective_error": wrong / committed if committed else None,
            "unnecessary_clarification": unnecessary, "missed_necessary_clarification": missed}


def noninferiority_upper(mixture_families, top1_families):
    """Inputs are paired (wrong/all, committed/all) family means over all seeds.

    Fixed Hoeffding rectangle retains uncertainty even when all observed wrong
    rates vanish. It is deliberately conservative for this small pilot.
    """
    if len(mixture_families) != len(top1_families) or not mixture_families:
        raise ValueError("paired nonempty families required")
    for wrong, committed in list(mixture_families) + list(top1_families):
        if not 0 <= wrong <= committed <= 1:
            raise ValueError("invalid family rates")
    n = len(mixture_families)
    width = math.sqrt(math.log(80) / (2 * n))
    am = sum(v[0] for v in mixture_families) / n
    cm = sum(v[1] for v in mixture_families) / n
    at = sum(v[0] for v in top1_families) / n
    ct = sum(v[1] for v in top1_families) / n
    lower_commit = max(0, cm - width)
    if lower_commit <= 0 or ct <= 0:
        return None
    upper_mixture = min(1, min(1, am + width) / lower_commit)
    lower_top1 = max(0, at - width) / min(1, ct + width)
    return upper_mixture - lower_top1
