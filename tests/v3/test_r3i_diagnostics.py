import pytest

from kotowake.v3.r3i.diagnostics import (
    family_world_exact, paired_response_diagnostics, primary_screen, score_structure,
)
from kotowake.v3.r3i.input import Arm, encode_for_arm, target_for_model


LABELS = ("丙", "甲", "乙", "丁", "戊", "己")
TEXT = "名前『春』『夏』。関係" + "、".join(f"『{value}』" for value in LABELS)


def _row():
    entities = [{"id": f"e{i}", "label": label,
                 "name": "春" if i % 2 == 0 else "夏"}
                for i, label in enumerate(LABELS)]
    return {
        "row_id": "synthetic-row", "family_id": "synthetic-family", "split": "dev_tune",
        "text": TEXT,
        "world": {"entities": entities,
                  "edges": [["e0", "e1"], ["e1", "e2"], ["e2", "e3"],
                            ["e3", "e4"], ["e4", "e5"]]},
        "query": {"anchor": "e0", "focus": "e3", "hops": 3},
        "gold": {"names": ["夏"], "probabilities": [[1, 1]]},
    }


def test_family_world_exact_uses_equal_weighted_families():
    rows = []
    per_row = []
    for family, exact in (("a", [True] * 12), ("b", [False] * 12)):
        for index, value in enumerate(exact):
            rows.append({"family_id": family})
            per_row.append({"world_exact": value})
    result = family_world_exact(rows, {"per_row": per_row})
    assert result == {"a": 1.0, "b": 0.0}
    with pytest.raises(ValueError, match="12 rows"):
        family_world_exact(rows[:-1], {"per_row": per_row[:-1]})


def _actions(coverage=0.5, error=0.0):
    return {"committed": int(coverage * 96), "coverage": coverage,
            "selective_error": error}


def _rates(candidate_mean=0.125):
    return {
        seed: {
            "RAW_FIRST_SEEN": {f"f{i}": 0.25 for i in range(8)},
            "OPAQUE_LENGTH_PRESERVING": {
                f"f{i}": 0.25 + candidate_mean for i in range(8)},
        }
        for seed in range(3)
    }


def _action_scores():
    return {
        seed: {
            arm: {route: _actions() for route in ("direct", "top1", "mixture")}
            for arm in ("RAW_FIRST_SEEN", "OPAQUE_LENGTH_PRESERVING")
        }
        for seed in range(3)
    }


@pytest.mark.parametrize("route", ["direct", "top1", "mixture"])
def test_primary_screen_requires_all_seed_world_gain_and_all_route_vetoes(route):
    result = primary_screen(_rates(), _action_scores())
    assert result["decision"] == "ADVANCE_TO_NEW_REVIEWED_CONTRACT"
    assert set(result["action_veto_routes"]) == {"direct", "top1", "mixture"}
    assert all(result["seeds"][seed]["exploratory_seed_pass"] for seed in range(3))

    vetoed = _action_scores()
    vetoed[1]["OPAQUE_LENGTH_PRESERVING"][route] = _actions(coverage=0.4)
    assert primary_screen(_rates(), vetoed)["decision"] == "HOLD"


def test_primary_screen_rejects_missing_registered_seed():
    rates = _rates()
    actions = _action_scores()
    del rates[2]
    del actions[2]
    with pytest.raises(ValueError, match="complete registered seed set"):
        primary_screen(rates, actions)


def test_primary_screen_never_uses_secondary_endpoint_to_replace_primary():
    no_primary_gain = primary_screen(_rates(candidate_mean=0.0), _action_scores())
    assert no_primary_gain["decision"] == "HOLD"
    assert no_primary_gain["primary_metric"] == "equal_family_mean_world_exact_delta"


def test_structural_metrics_are_invariant_to_arm_specific_slot_permutations():
    row = _row()
    reports = []
    for arm in Arm:
        encoded = encode_for_arm(TEXT, arm)
        target = target_for_model(row, encoded)
        name_logits = [[10.0 if index == target_index else -10.0
                        for index in range(2)]
                       for target_index in target["name"]]
        edge_logits = [[10.0 if value else -10.0 for value in values]
                       for values in target["edge"]]
        anchor = [10.0 if index == target["anchor"] else -10.0 for index in range(6)]
        focus = [10.0 if index == target["focus"] else -10.0 for index in range(7)]
        hops = [10.0 if index == target["hops"] else -10.0 for index in range(4)]
        direct = [10.0 if index == 1 else -10.0 for index in range(2)]
        raw = {"complete": True, "heads": {"name": name_logits, "edge": edge_logits,
                "anchor": anchor, "focus": focus, "hops": hops, "direct": direct}}
        edges = [[left, right] for left, values in enumerate(target["edge"])
                 for right, value in enumerate(values) if value]
        decoded = {"world": {"labels": list(encoded.labels),
                              "name_indices": list(target["name"]), "edges": edges},
                   "focus": target["focus"] - 1,
                   "candidates": [{"anchor": target["anchor"], "hops": target["hops"],
                                   "refs": [target["focus"] - 1]}]}
        reports.append(score_structure([row], [raw], [decoded], [encoded])["scores"])
    assert all(report == reports[0] for report in reports[1:])
    assert reports[0]["world_exact"] == {"correct": 1, "total": 1, "accuracy": 1.0}
    assert reports[0]["gold_program_reachable"] == {
        "correct": 1, "total": 1, "accuracy": 1.0}


def test_paired_response_diagnostics_requires_and_reports_all_variants():
    variants = (
        "context_a", "context_b", "ambiguous_same_answer", "ambiguous_different_answers",
        "name_intervention", "depth", "direct", "fact_order", "source_replay", "renamed",
        "anchor_intervention", "irrelevant_name",
    )
    rows, predictions = [], []
    for variant in variants:
        ambiguous = variant == "ambiguous_different_answers"
        gold = ["春", "夏"] if ambiguous else ["春"]
        rows.append({"family_id": "family", "variant": variant,
                     "gold": {"names": gold}})
        predictions.append({"complete": True, "names": ["春", "夏"],
                            "probabilities": [0.5, 0.5],
                            "route": "CLARIFY" if ambiguous else "ANSWER",
                            "answer": None if ambiguous else "春"})
    result = paired_response_diagnostics(rows, predictions)
    assert result["invariance_pair_count"] == 4
    assert result["counterfactual_pair_count"] == 4
    assert all(item["both_correct"] for item in result["invariance_pairs"])
    assert any(item["variant"] == "ambiguous_same_answer"
               for item in result["counterfactual_pairs"])
