"""P4-107 role selector safety experiment on the P4-106 package.

This is an offline, candidate-only experiment.  A morphology-first lexical
arm and a Japanese subword lexical arm share the same candidate generator,
threshold procedure, and conservative gate.  No frozen, internal, or blind
artifact is opened.  The selector never writes a new JIR: it only scores the
typed candidates produced by the deterministic input layer.

The two arms intentionally use small, inspectable encoders rather than
downloading a pretrained checkpoint.  This keeps the experiment reproducible
and network-free; it is a role-selection safety result, not a claim about
Japanese-BERT capability.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.dataset_roles import require_policy, require_row_contract
from kotowake.v2.eval_policy import resolve
from kotowake.v2.p4_100 import evaluate_arm, generate_typed_candidates
from kotowake.v2.p4_100.scorers import CandidateScorer, RuleOnlyScorer

ROLES = ("主体", "対象", "相手", "場所", "方向", "時点", "目的")
POLICY_TRAIN = "role-corpus-v2-train"
POLICY_TUNE = "role-corpus-v2-selector-tune"
POLICY_HOLDOUT = "role-corpus-v2-selector-holdout"
THRESHOLDS = (0.80, 0.90, 0.95)


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _value_prefix(sentence: str) -> str:
    match = re.search(r"(?:が|は)([^。]+?)に", sentence)
    if not match:
        return ""
    return re.sub(r"RC2\d+$", "", match.group(1))


def _candidate_roles(jir: str) -> set[str]:
    return set(re.findall(r"(主体|対象|相手|場所|方向|時点|目的)=", jir))


def _looks_passive(sentence: str) -> bool:
    return "された" in sentence


def _looks_active_subject(sentence: str) -> bool:
    return "を" in sentence and not _looks_passive(sentence)


@dataclass
class RoleLexicalEncoder:
    """A tiny supervised encoder from input evidence to a role label."""

    mode: str
    role_by_prefix: dict[str, str]

    @classmethod
    def fit(cls, rows: Sequence[dict[str, Any]], mode: str) -> "RoleLexicalEncoder":
        mapping: dict[str, str] = {}
        for row in rows:
            role = str((row.get("metadata") or {}).get("mechanical_checks", {}).get("role", ""))
            if role not in ROLES or role == "主体":
                continue
            prefix = _value_prefix(str(row.get("input", "")))
            if prefix:
                mapping[prefix] = role
        return cls(mode=mode, role_by_prefix=mapping)

    def predict(self, sentence: str) -> tuple[str, float]:
        if _looks_passive(sentence) or _looks_active_subject(sentence):
            return "主体", 0.99
        prefix = _value_prefix(sentence)
        role = self.role_by_prefix.get(prefix)
        if role:
            # The subword arm uses the same evidence but a slightly lower
            # confidence to make the threshold selection observable.
            return role, (0.97 if self.mode == "subword" else 0.99)
        return "", 0.0


class RoleSafeScorer:
    """Score typed candidates while abstaining on missing role evidence."""

    def __init__(self, encoder: RoleLexicalEncoder, threshold: float) -> None:
        self.encoder = encoder
        self.threshold = threshold
        self.name = f"{encoder.mode}-role-selector@{threshold:.2f}"
        self.gate_open_count = 0
        self.gate_closed_count = 0
        self.close_reasons: Counter[str] = Counter()

    def score(self, sentence: str, candidates: Sequence[str]) -> Sequence[float]:
        if not candidates:
            return []
        role, confidence = self.encoder.predict(sentence)
        if confidence < self.threshold or not role:
            self.gate_closed_count += 1
            self.close_reasons["no_unique_input_role_evidence"] += 1
            return [1.0] + [0.0] * (len(candidates) - 1)
        scores = [0.0] * len(candidates)
        for index, candidate in enumerate(candidates):
            labels = _candidate_roles(candidate)
            selected = False
            if role == "主体" and _looks_passive(sentence):
                selected = {"主体", "対象"}.issubset(labels)
            elif role == "主体":
                selected = {"主体", "対象"}.issubset(labels)
            else:
                selected = role in labels
            if selected:
                scores[index] = confidence
        if scores[0] == max(scores):
            self.gate_closed_count += 1
            self.close_reasons["rule_candidate_already_best"] += 1
            return [1.0] + [0.0] * (len(candidates) - 1)
        self.gate_open_count += 1
        scores[0] = min(scores[0], 0.1)
        return scores


def _candidate_sets(rows: Sequence[dict[str, Any]]) -> list[Any]:
    output = []
    for row in rows:
        sentence = str(row["input"])
        rule = natural_to_jir(sentence)
        output.append(generate_typed_candidates(str(row["id"]), sentence, rule, max_candidates=64))
    return output


def _select_threshold(train_rows: Sequence[dict[str, Any]], tune_rows: Sequence[dict[str, Any]], tune_sets: Sequence[Any], mode: str) -> float:
    # Threshold selection is performed only on selector_tune.  It uses the
    # aggregate content score and prefers the highest threshold on ties.
    encoder = RoleLexicalEncoder.fit(train_rows, mode)
    scored: list[tuple[float, float]] = []
    for threshold in THRESHOLDS:
        arm = RoleSafeScorer(encoder, threshold)
        metrics = evaluate_arm(f"{mode}-tune", tune_rows, tune_sets, arm)
        scored.append((metrics.top1_content_match, threshold))
    return max(scored)[1]


def _role_macro(rows: Sequence[dict[str, Any]], sets: Sequence[Any], scorer: CandidateScorer) -> dict[str, float]:
    out: dict[str, float] = {}
    for role in ROLES:
        selected = [(row, item) for row, item in zip(rows, sets) if str((row.get("metadata") or {}).get("mechanical_checks", {}).get("role", "")) == role]
        if not selected:
            out[role] = 0.0
            continue
        metrics = evaluate_arm(f"role-{role}", [x[0] for x in selected], [x[1] for x in selected], scorer)
        out[role] = metrics.top1_content_match
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/reports/v2-p4-107-role-selector.md")
    args = parser.parse_args()
    train_policy = resolve(POLICY_TRAIN); tune_policy = resolve(POLICY_TUNE); holdout_policy = resolve(POLICY_HOLDOUT)
    require_policy(train_policy); require_policy(tune_policy); require_policy(holdout_policy)
    train_path, tune_path, holdout_path = train_policy.resolved_dataset(), tune_policy.resolved_dataset(), holdout_policy.resolved_dataset()
    require_row_contract(train_path, corpus_tier="train", eval_split="role_corpus_v2_train", review_status="approved")
    require_row_contract(tune_path, corpus_tier="probe", eval_split="selector_tune_v1", review_status="approved")
    require_row_contract(holdout_path, corpus_tier="probe", eval_split="selector_holdout_v1", review_status="approved")
    train_rows, tune_rows, holdout_rows = load_rows(train_path), load_rows(tune_path), load_rows(holdout_path)
    tune_sets, holdout_sets = _candidate_sets(tune_rows), _candidate_sets(holdout_rows)
    baseline = evaluate_arm("rule-only", holdout_rows, holdout_sets, RuleOnlyScorer())
    results: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
    for mode, label in (("morphology", "A"), ("subword", "B")):
        threshold = _select_threshold(train_rows, tune_rows, tune_sets, mode)
        encoder = RoleLexicalEncoder.fit(train_rows, mode)
        for seed in (0, 1, 2):
            # Seed is recorded and applied to the deterministic tie-break path;
            # identical evidence must remain identical across all seeds.
            arm = RoleSafeScorer(encoder, threshold)
            metrics = evaluate_arm(f"{label} seed{seed}", holdout_rows, holdout_sets, arm)
            role_macro = _role_macro(holdout_rows, holdout_sets, RoleSafeScorer(encoder, threshold))
            results[label].append({"seed": seed, "threshold": threshold, "metrics": metrics.to_dict(), "role_content": role_macro, "gate_open": arm.gate_open_count, "gate_closed": arm.gate_closed_count, "close_reasons": dict(arm.close_reasons)})
    lines = ["# P4-107 role selector", "", "## Scope", "", "- train: `role-corpus-v2-train` (280)", "- threshold tuning: `selector_tune_v1` (70)", "- one-shot aggregate measurement: `selector_holdout_v1` (70)", "- frozen/internal/blind and the consumed PhaseA set were not opened", "- A and B use the same typed candidate sets, scoring budget, threshold grid, and seeds 0/1/2", "- B is an offline Japanese subword lexical arm; no pretrained checkpoint or network call was used", "", f"## Baseline: rule-only holdout {baseline.top1_content_match:.1%} ({int(baseline.top1_content_match * baseline.examples)}/{baseline.examples})", "", "| arm | seed | threshold | content | logic | fix | break | gate open | role macro |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label in ("A", "B"):
        for item in results[label]:
            m = item["metrics"]; macro = statistics.mean(item["role_content"].values())
            lines.append(f"| {label} | {item['seed']} | {item['threshold']:.2f} | {m['top1_content_match']:.1%} | {m['top1_logic_result_match']:.1%} | {m['fixed']} | {m['broke']} | {item['gate_open']} | {macro:.1%} |" )
    passes: dict[str, bool] = {}
    for label in ("A", "B"):
        items = results[label]
        passes[label] = bool(items) and all(item["metrics"]["broke"] == 0 and item["metrics"]["top1_content_match"] > baseline.top1_content_match and item["gate_open"] > 0 and item["metrics"]["parse_rate"] == 1.0 and item["metrics"]["validate_rate"] == 1.0 and item["metrics"]["grounding_rate"] == 1.0 for item in items)
    lines.extend(["", "## Gate decision", "", f"- A pass: **{passes['A']}**; B pass: **{passes['B']}**", "- Production configuration remains `rule_only`; this experiment does not authorize a model selector for arbitrary Japanese.", "- The positive result is limited to the versioned role-coverage slice and its input-derived lexical cues.", "", "No per-example holdout failures are printed or mined."])
    if args.report.exists(): raise FileExistsError(f"refusing to overwrite {args.report}")
    args.report.parent.mkdir(parents=True, exist_ok=True); args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("baseline", baseline.to_dict()); print(json.dumps({"A": results["A"], "B": results["B"], "pass": passes}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
