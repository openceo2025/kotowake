"""Train/evaluate the selector on train+tune only; never opens a holdout.

This is a redesign diagnostic.  It reports whether the shared input-evidence
gate can produce a break-free threshold on selector-tune for every arm/seed.
It deliberately writes checkpoints outside the repository and emits no M3
receipt or holdout report.
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import torch

import p4_107_role_selector_v3 as selector
from kotowake.v2.p4_100 import evaluate_arm
from kotowake.v2.p4_100.scorers import CandidateScorer
from kotowake.v2.dataset_roles import require_policy
from kotowake.v2.eval_policy import resolve


class MarginScorer(CandidateScorer):
    """Diagnostic-only scorer that requires a probability margin.

    It shares the selector's input-evidence and candidate-role logic but adds
    an abstention condition when the best supported candidate is too close to
    the runner-up.  This is deliberately kept out of the one-shot runner until
    the train/tune diagnostic shows that it is safe.
    """

    name = "diagnostic-margin-scorer"

    def __init__(self, probabilities_by_input, candidate_roles, threshold, margin):
        self.probabilities_by_input = probabilities_by_input
        self.candidate_roles = candidate_roles
        self.threshold = threshold
        self.margin = margin

    def score(self, sentence, candidates):
        probabilities = self.probabilities_by_input.get(sentence)
        role_sets = self.candidate_roles.get(sentence, [])
        if probabilities is None:
            return [1.0] + [0.0] * (len(candidates) - 1)
        supported = selector._input_supported_roles(sentence)
        candidate_scores = [
            max(
                (probabilities[selector.LABELS[role]] for role in roles if role in selector.LABELS and role in supported),
                default=0.0,
            )
            for roles in role_sets
        ]
        if len(candidate_scores) <= 1:
            return [1.0] + [0.0] * (len(candidates) - 1)
        ranked = sorted(candidate_scores[1:], reverse=True)
        best, second = ranked[0], ranked[1] if len(ranked) > 1 else 0.0
        if best < self.threshold or best - second < self.margin:
            return [1.0] + [0.0] * (len(candidates) - 1)
        best_index = 1 + max(range(len(candidate_scores) - 1), key=lambda i: candidate_scores[i + 1])
        scores = [0.0] * len(candidates)
        scores[best_index] = candidate_scores[best_index]
        return scores


def _margin_metrics(rows, sets, probabilities, threshold, margin):
    by_input = {str(row["input"]): values for row, values in zip(rows, probabilities)}
    by_candidates = {item.sentence: selector._candidate_role_map(item) for item in sets}
    scorer = MarginScorer(by_input, by_candidates, threshold, margin)
    return evaluate_arm("diagnostic-margin", rows, sets, scorer)


def main() -> int:
    selector.CHECKPOINT_DIR = Path("/tmp/kotowake-m3-tune-diagnostic")
    train_policy = resolve(selector.TRAIN_POLICY)
    tune_policy = resolve(selector.TUNE_POLICY)
    require_policy(train_policy)
    require_policy(tune_policy)
    train_rows = selector._read_rows(train_policy.resolved_dataset())
    tune_rows = selector._read_rows(tune_policy.resolved_dataset())
    train_sets = selector._candidate_sets(train_rows)
    tune_sets = selector._candidate_sets(tune_rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"train={len(train_rows)} tune={len(tune_rows)} device={device}")
    arms = (os.environ.get("M3_DIAG_ARM"),) if os.environ.get("M3_DIAG_ARM") else ("A", "B")
    seeds = (int(os.environ["M3_DIAG_SEED"]),) if os.environ.get("M3_DIAG_SEED") else selector.SEEDS
    for arm in arms:
        for seed in seeds:
            model, _ = selector._train_model(arm, seed, train_rows, device)
            _predicted, probabilities = selector._predict_roles(model, tune_rows, device)
            grid = []
            for threshold in selector.THRESHOLDS:
                content, broke = selector._threshold_metrics(tune_rows, tune_sets, probabilities, threshold)
                grid.append({"threshold": threshold, "content": content, "break": broke})
            safe = [item for item in grid if item["break"] == 0]
            if safe:
                selected = max(safe, key=lambda item: (item["content"], item["threshold"]))
                status = f"threshold={selected['threshold']} tune_content={selected['content']:.4f} tune_break=0"
            else:
                best = max(grid, key=lambda item: (item["content"], -item["break"], item["threshold"]))
                minimum_break = min(item["break"] for item in grid)
                status = f"NO_SAFE_THRESHOLD best_content={best['content']:.4f} best_break={best['break']} minimum_break={minimum_break}"
            print(f"{arm} seed={seed} {status}")
            margin_grid = []
            for margin in (0.00, 0.05, 0.10, 0.15, 0.20, 0.30):
                for threshold in (0.30, 0.50, 0.70, 0.90, 0.98, 0.9999):
                    metrics = _margin_metrics(tune_rows, tune_sets, probabilities, threshold, margin)
                    margin_grid.append({"margin": margin, "threshold": threshold, "content": metrics.top1_content_match, "break": metrics.broke})
            safe_margin = [item for item in margin_grid if item["break"] == 0]
            if safe_margin:
                selected_margin = max(safe_margin, key=lambda item: (item["content"], item["threshold"], item["margin"]))
                print(f"{arm} seed={seed} margin_gate threshold={selected_margin['threshold']} margin={selected_margin['margin']:.2f} tune_content={selected_margin['content']:.4f} tune_break=0")
            else:
                best_margin = max(margin_grid, key=lambda item: (item["content"], -item["break"], item["threshold"], item["margin"]))
                print(f"{arm} seed={seed} NO_SAFE_MARGIN best_content={best_margin['content']:.4f} best_break={best_margin['break']} threshold={best_margin['threshold']} margin={best_margin['margin']:.2f}")
            if arm == "B" and seed == 0:
                from kotowake.v2.p4_100.harness import _content_match

                threshold = 0.98
                by_input = {str(row["input"]): values for row, values in zip(tune_rows, probabilities)}
                by_candidates = {item.sentence: selector._candidate_role_map(item) for item in tune_sets}
                scorer = selector.NeuralRoleScorer(by_input, by_candidates, threshold)
                for index, (row, item) in enumerate(zip(tune_rows, tune_sets)):
                    scores = list(scorer.score(item.sentence, item.jirs))
                    chosen = max(range(len(scores)), key=lambda candidate_index: scores[candidate_index])
                    if chosen != 0 and not _content_match(row["target_jir"], item.jirs[chosen]):
                        supported = sorted(selector._input_supported_roles(item.sentence))
                        roles = sorted(selector._candidate_role_map(item)[chosen])
                        print(f"B seed=0 wrong index={index} id={row['id']} gold_role={selector._row_role(row)} supported={supported} chosen_roles={roles} score={scores[chosen]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
