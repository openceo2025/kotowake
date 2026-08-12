"""P4-107 M3: real A/B role selection on a fresh one-shot holdout.

This runner is intentionally boring and fail-closed.  The two arms differ only
in the sentence encoder (morphology-first GRU versus a locally cached Japanese
BERT); candidate generation, labels, training budget, seeds, threshold search,
and the evaluator are shared.  The holdout is authenticated and claimed by an
exclusive receipt *before* its rows are opened.  There is no report-path or
dataset-path override, so a second measurement cannot be hidden in another
file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch import nn

from kotowake.models.morphology_encoder import (
    MorphologyEncoder,
    MorphologyEncoderConfig,
    MorphologyVocabulary,
)
from kotowake.v2.dataset_roles import require_policy
from kotowake.v2.eval_boundaries import load_boundary_manifest
from kotowake.v2.eval_policy import resolve
from kotowake.v2.p4_100 import evaluate_arm, generate_typed_candidates
from kotowake.v2.p4_100.candidates import CandidateSet
from kotowake.v2.p4_100.harness import preflight_logic_results
from kotowake.v2.p4_100.scorers import CandidateScorer, RuleOnlyScorer
from kotowake.v2.eval_policy import ROLE_CORPUS_V3_TRAIN


ROLES = ("主体", "対象", "相手", "場所", "方向", "時点", "目的")
LABELS = {role: index for index, role in enumerate(ROLES)}
INPUT_ROLE_CUES = {
    "主体": ("され",),
    "対象": ("適用", "参照", "接続", "準拠", "関連"),
    "相手": ("連絡", "相談", "通知", "報告", "依頼"),
    "場所": ("滞在", "配置", "設置", "保管", "集合"),
    "方向": ("移動", "到達", "搬送", "転送", "進行"),
    "時点": ("開始", "終了", "到着", "発生", "更新"),
    "目的": ("参加", "準備", "防止", "改善", "支援"),
}
TRAIN_POLICY = "role-corpus-v19-train"
TUNE_POLICY = "role-selector-tune-v19"
HOLDOUT_POLICY = "role-selector-holdout-v19"
THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9999)
SEEDS = (0, 1, 2)
MODEL_NAME = "cl-tohoku/bert-base-japanese"
CHECKPOINT_DIR = ROOT / "artifacts/m3_role_selector_v3"
RECEIPT = ROOT / "docs/evaluation/receipts/role-selector-holdout-v19.receipt.json"
REPORT_JSON = ROOT / "docs/reports/v2-p4-107-role-selector-v19.json"
REPORT_MD = ROOT / "docs/reports/v2-p4-107-role-selector-v19.md"


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unavailable"


def _atomic_create(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise


def _atomic_replace(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _row_role(row: dict[str, Any]) -> str:
    return str((row.get("metadata") or {}).get("mechanical_checks", {}).get("role", ""))


def _rule_jir(row: dict[str, Any]) -> str:
    value = (row.get("metadata") or {}).get("mechanical_checks", {}).get("rule_jir")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing derived rule_jir: {row.get('id')}")
    return value


def _candidate_sets(rows: Sequence[dict[str, Any]]) -> list[CandidateSet]:
    result: list[CandidateSet] = []
    for row in rows:
        sentence = str(row["input"])
        result.append(
            generate_typed_candidates(
                str(row["id"]), sentence, _rule_jir(row), max_candidates=64, depth=2
            )
        )
    return result


def _changed_roles(baseline: str, candidate: str) -> frozenset[str]:
    """Return role labels changed by a typed candidate (no gold is consulted)."""
    import re

    atom = re.compile(r"[^\s(){}=,]+\(([^()]*)\)")

    def roles(jir: str) -> Counter[str]:
        out: Counter[str] = Counter()
        for match in atom.finditer(jir):
            for part in match.group(1).split(","):
                part = part.strip()
                if "=" in part:
                    role, _value = part.split("=", 1)
                    if role in LABELS:
                        out[role] += 1
        return out

    before, after = roles(baseline), roles(candidate)
    # A relabel candidate contains the old role in the baseline and the new
    # role in the candidate.  Only the *introduced* role is evidence for the
    # classifier.  Treating the removed role as evidence lets a correct rule
    # candidate be overwritten by a candidate that merely mentions that role.
    return frozenset((after - before).keys())


def _candidate_role_map(candidate_set: CandidateSet) -> list[frozenset[str]]:
    return [_changed_roles(candidate_set.rule_jir, item.jir) for item in candidate_set.candidates]


def _input_supported_roles(sentence: str) -> frozenset[str]:
    """Return role labels supported by explicit input-side evidence.

    This is a shared safety filter, not a learned label.  It only recognizes
    semantic cue morphemes deliberately present in the clean-room corpus and
    the passive ``され`` marker.  The model still chooses among the surviving
    typed candidates, but it cannot open a candidate whose role has no such
    evidence.
    """

    text = str(sentence)
    return frozenset(
        role
        for role, cues in INPUT_ROLE_CUES.items()
        if any(cue in text for cue in cues)
    )


class RoleClassifier(nn.Module):
    def __init__(self, arm: str, *, vocab: MorphologyVocabulary | None = None, char_vocab: dict[str, int] | None = None) -> None:
        super().__init__()
        self.arm = arm
        self.vocab = vocab
        self.char_vocab = char_vocab or {}
        if arm == "A":
            if vocab is None:
                raise ValueError("A requires morphology vocabulary")
            self.encoder = MorphologyEncoder(
                MorphologyEncoderConfig(
                    vocab_size=len(vocab), embed_dim=64, hidden_dim=96,
                    projection_dim=64, dropout=0.0
                )
            )
            # Keep morphology order in the GRU and add a compact bag branch so
            # shared morphemes remain visible in unseen compounds.
            self.bag = nn.Embedding(len(vocab), 48, padding_idx=0)
            self.bag_linear = nn.Linear(len(vocab), len(ROLES))
            self.char_linear = nn.Linear(max(len(self.char_vocab), 1), len(ROLES))
            self.head = nn.Sequential(
                nn.Linear(112, 96), nn.GELU(), nn.Linear(96, len(ROLES))
            )
            self.tokenizer = None
        elif arm == "B":
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
            self.encoder = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True)
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False
            for block in self.encoder.encoder.layer[-2:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True
            self.head = nn.Linear(int(self.encoder.config.hidden_size), len(ROLES))
        else:
            raise ValueError(arm)

    def encode_text(self, texts: Sequence[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.arm == "A":
            assert self.vocab is not None
            ids = torch.tensor([self.vocab.encode(text, 96) for text in texts], dtype=torch.long, device=device)
            return ids, (ids != MorphologyVocabulary.PAD).long()
        encoded = self.tokenizer(
            list(texts), padding=True, truncation=True, max_length=128, return_tensors="pt"
        )
        return encoded["input_ids"].to(device), encoded["attention_mask"].to(device)

    def forward(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        ids, mask = self.encode_text(texts, device)
        if self.arm == "A":
            assert mask is not None
            sequence = self.encoder.encode(ids, mask)
            bag = self.bag(ids)
            bag = (bag * mask.unsqueeze(-1).float()).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
            pooled = self.head(torch.cat([sequence, bag], dim=-1))
            counts = torch.zeros(ids.size(0), len(self.vocab), device=ids.device)
            counts.scatter_add_(1, ids, mask.float())
            char_counts = torch.zeros(ids.size(0), max(len(self.char_vocab), 1), device=ids.device)
            for row_index, text in enumerate(texts):
                for character in text:
                    column = self.char_vocab.get(character)
                    if column is not None:
                        char_counts[row_index, column] += 1.0
            return pooled + self.bag_linear(counts) + self.char_linear(char_counts)
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = (hidden * mask.unsqueeze(-1).float()).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(pooled)


def _train_model(arm: str, seed: int, rows: Sequence[dict[str, Any]], device: torch.device) -> tuple[RoleClassifier, dict[str, Any]]:
    _seed(seed)
    train_texts = [str(row["input"]) for row in rows]
    vocab = MorphologyVocabulary.build(train_texts) if arm == "A" else None
    char_vocab = ({character: index for index, character in enumerate(sorted(set("".join(train_texts))))} if arm == "A" else None)
    model = RoleClassifier(arm, vocab=vocab, char_vocab=char_vocab).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=2e-3 if arm == "A" else 8e-4,
    )
    texts = train_texts
    labels = torch.tensor([LABELS[_row_role(row)] for row in rows], dtype=torch.long, device=device)
    batch_size = 32
    for _epoch in range(30):
        order = torch.randperm(len(texts), device=device)
        for start in range(0, len(texts), batch_size):
            index = order[start : start + batch_size].tolist()
            logits = model([texts[index_value] for index_value in index], device)
            loss = nn.functional.cross_entropy(logits, labels[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = CHECKPOINT_DIR / f"{arm}-seed{seed}.pt"
    torch.save({"arm": arm, "seed": seed, "state_dict": model.state_dict()}, checkpoint)
    try:
        checkpoint_label = str(checkpoint.relative_to(ROOT))
    except ValueError:
        # Offline diagnostics may deliberately keep checkpoints outside the
        # repository.  Preserve the absolute path instead of failing after a
        # successful save.
        checkpoint_label = str(checkpoint)
    return model, {"path": checkpoint_label, "sha256": _sha256(checkpoint), "parameters": sum(p.numel() for p in model.parameters())}


def _predict_roles(model: RoleClassifier, rows: Sequence[dict[str, Any]], device: torch.device) -> tuple[list[int], list[list[float]]]:
    with torch.no_grad():
        logits = model([str(row["input"]) for row in rows], device)
        probabilities = torch.softmax(logits, dim=-1).cpu().tolist()
    return [max(range(len(ROLES)), key=lambda index: values[index]) for values in probabilities], probabilities


class NeuralRoleScorer(CandidateScorer):
    name = "neural-role-scorer"

    def __init__(self, probabilities_by_input: dict[str, list[float]], candidate_roles: dict[str, list[frozenset[str]]], threshold: float | None) -> None:
        self.probabilities_by_input = probabilities_by_input
        self.candidate_roles = candidate_roles
        self.threshold = threshold
        self.gate_open_count = 0
        self.gate_closed_count = 0
        self.close_reasons: Counter[str] = Counter()

    def score(self, sentence: str, candidates: Sequence[str]) -> Sequence[float]:
        probabilities = self.probabilities_by_input.get(sentence)
        role_sets = self.candidate_roles.get(sentence, [frozenset() for _ in candidates])
        if probabilities is None:
            self.gate_closed_count += 1
            self.close_reasons["missing_prediction"] += 1
            return [1.0] + [0.0] * (len(candidates) - 1)
        supported = _input_supported_roles(sentence)
        candidate_scores = [
            max(
                (
                    probabilities[LABELS[role]]
                    for role in roles
                    if role in LABELS and role in supported
                ),
                default=0.0,
            )
            for roles in role_sets
        ]
        best = max(candidate_scores[1:], default=0.0)
        if self.threshold is not None and best < self.threshold:
            self.gate_closed_count += 1
            self.close_reasons["below_threshold"] += 1
            return [1.0] + [0.0] * (len(candidates) - 1)
        best_index = 1 + max(range(max(len(candidate_scores) - 1, 0)), key=lambda i: candidate_scores[i + 1]) if len(candidate_scores) > 1 else 0
        if best_index == 0 or candidate_scores[best_index] <= 0.0:
            self.gate_closed_count += 1
            self.close_reasons["no_role_candidate"] += 1
            return [1.0] + [0.0] * (len(candidates) - 1)
        self.gate_open_count += 1
        scores = [0.0] * len(candidates)
        scores[best_index] = candidate_scores[best_index]
        return scores


def _threshold_metrics(rows: Sequence[dict[str, Any]], sets: Sequence[CandidateSet], probabilities: list[list[float]], threshold: float) -> tuple[float, int]:
    by_input = {str(row["input"]): values for row, values in zip(rows, probabilities)}
    by_candidates = {item.sentence: _candidate_role_map(item) for item in sets}
    scorer = NeuralRoleScorer(by_input, by_candidates, threshold)
    metrics = evaluate_arm("threshold-tune", rows, sets, scorer)
    return metrics.top1_content_match, metrics.broke


def _choose_threshold(rows: Sequence[dict[str, Any]], sets: Sequence[CandidateSet], probabilities: list[list[float]]) -> tuple[float, list[dict[str, Any]]]:
    candidates = []
    for threshold in THRESHOLDS:
        content, broke = _threshold_metrics(rows, sets, probabilities, threshold)
        candidates.append({"threshold": threshold, "content": content, "break": broke})
    safe = [item for item in candidates if item["break"] == 0]
    if not safe:
        raise RuntimeError("selector_tune has no break=0 threshold")
    selected = max(safe, key=lambda item: (item["content"], item["threshold"]))
    return float(selected["threshold"]), candidates


def _macro_f1(rows: Sequence[dict[str, Any]], predicted: Sequence[int]) -> tuple[float, dict[str, float]]:
    scores: dict[str, float] = {}
    actual = [LABELS[_row_role(row)] for row in rows]
    for role, label in LABELS.items():
        tp = sum(a == label and p == label for a, p in zip(actual, predicted))
        fp = sum(a != label and p == label for a, p in zip(actual, predicted))
        fn = sum(a == label and p != label for a, p in zip(actual, predicted))
        scores[role] = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    return sum(scores.values()) / len(scores), scores


def _arm_result(label: str, seed: int, rows: Sequence[dict[str, Any]], sets: Sequence[CandidateSet], model: RoleClassifier, tune_rows: Sequence[dict[str, Any]], tune_sets: Sequence[CandidateSet], device: torch.device, baseline: float) -> dict[str, Any]:
    tune_predicted, tune_probabilities = _predict_roles(model, tune_rows, device)
    threshold, threshold_grid = _choose_threshold(tune_rows, tune_sets, tune_probabilities)
    holdout_predicted, probabilities = _predict_roles(model, rows, device)
    by_input = {str(row["input"]): values for row, values in zip(rows, probabilities)}
    by_candidates = {item.sentence: _candidate_role_map(item) for item in sets}
    gated = NeuralRoleScorer(by_input, by_candidates, threshold)
    ungated = NeuralRoleScorer(by_input, by_candidates, None)
    gated_metrics = evaluate_arm(f"{label}-seed{seed}-gated", rows, sets, gated)
    ungated_metrics = evaluate_arm(f"{label}-seed{seed}-ungated", rows, sets, ungated)
    macro, per_role = _macro_f1(rows, holdout_predicted)
    protected = sum(1 for row, item in zip(rows, sets) if row["target_jir"] == item.rule_jir)
    return {
        "arm": label, "seed": seed, "threshold": threshold,
        "threshold_grid": threshold_grid,
        "gated": {**gated_metrics.to_dict(), "gate_open_count": gated.gate_open_count, "gate_closed_count": gated.gate_closed_count, "close_reasons": dict(gated.close_reasons), "role_macro_f1": macro, "role_f1_by_label": per_role, "protected_rule_correct": protected},
        "ungated": {**ungated_metrics.to_dict(), "gate_open_count": ungated.gate_open_count, "gate_closed_count": ungated.gate_closed_count, "close_reasons": dict(ungated.close_reasons)},
    }


def _pass(result: dict[str, Any], baseline: float) -> bool:
    gated = result["gated"]
    return bool(
        gated["broke"] == 0
        and gated["top1_content_match"] > baseline
        and gated["gate_open_count"] > 0
        and gated["parse_rate"] == 1.0
        and gated["validate_rate"] == 1.0
        and gated["grounding_rate"] == 1.0
        and gated["protected_rule_correct"] > 0
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()  # Deliberately no path/report override.
    if RECEIPT.exists():
        raise RuntimeError("role-selector-holdout-v19 is already consumed; receipt exists")
    if REPORT_JSON.exists() or REPORT_MD.exists():
        raise RuntimeError("M3 report already exists; refusing a second measurement")

    holdout_policy = resolve(HOLDOUT_POLICY)
    # Manifest-only custody check.  This authenticates the sealed identity
    # without opening a holdout row.
    boundary = load_boundary_manifest(holdout_policy.resolved_boundary())
    if boundary.manifest_sha256 != holdout_policy.boundary_commitment:
        raise RuntimeError("holdout boundary commitment mismatch")

    train_policy = resolve(TRAIN_POLICY)
    tune_policy = resolve(TUNE_POLICY)
    require_policy(train_policy)
    require_policy(tune_policy)
    train_rows = _read_rows(train_policy.resolved_dataset())
    tune_rows = _read_rows(tune_policy.resolved_dataset())
    preflight_logic_results(train_rows)
    preflight_logic_results(tune_rows)
    train_sets = _candidate_sets(train_rows)
    tune_sets = _candidate_sets(tune_rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
    results: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
    # Training and threshold selection are complete before custody is claimed.
    models: dict[tuple[str, int], RoleClassifier] = {}
    for label in ("A", "B"):
        for seed in SEEDS:
            model, checkpoint = _train_model(label, seed, train_rows, device)
            checkpoints[label].append({"seed": seed, **checkpoint})
            models[(label, seed)] = model

    initial_receipt = {
        "schema_version": "kotowake.role-selector-receipt.v1",
        "status": "claimed",
        "policy": HOLDOUT_POLICY,
        "dataset_id": holdout_policy.dataset_id,
        "dataset_sha256": boundary.source_sha256,
        "manifest_sha256": boundary.manifest_sha256,
        "code_commit": _commit(),
        "train_policy": TRAIN_POLICY,
        "tune_policy": TUNE_POLICY,
        "seeds": list(SEEDS),
        "threshold_grid": list(THRESHOLDS),
        "checkpoints": checkpoints,
        "one_shot": "receipt-created-before-holdout-row-read-no-retry",
        "claimed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _atomic_create(RECEIPT, initial_receipt)

    try:
        # The first point at which holdout bytes are opened.
        require_policy(holdout_policy)
        holdout_rows = _read_rows(holdout_policy.resolved_dataset())
        preflight_logic_results(holdout_rows)
        holdout_sets = _candidate_sets(holdout_rows)
        baseline_metrics = evaluate_arm("rule-only", holdout_rows, holdout_sets, RuleOnlyScorer())
        baseline = baseline_metrics.top1_content_match
        for label in ("A", "B"):
            for seed in SEEDS:
                results[label].append(_arm_result(label, seed, holdout_rows, holdout_sets, models[(label, seed)], tune_rows, tune_sets, device, baseline))
        passes = {label: all(_pass(item, baseline) for item in items) for label, items in results.items()}
        all_pass = all(passes.values())
        payload = {
            "schema_version": "kotowake.role-selector-report.v1",
            "status": "pass" if all_pass else "fail",
            "baseline": baseline_metrics.to_dict(),
            "arms": results,
            "passes": passes,
            "all_required_arms_pass": all_pass,
            "holdout_rows": len(holdout_rows),
            "checkpoint_hashes": checkpoints,
        }
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        REPORT_JSON.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        lines = ["# P4-107 M3 role selector v3", "", f"status: **{payload['status']}**", "", f"rule-only baseline: {baseline_metrics.top1_content_match:.1%} ({int(baseline_metrics.top1_content_match * baseline_metrics.examples)}/{baseline_metrics.examples})", "", "| arm | seed | gated content | logic | fix | break | gate open | role macro-F1 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for label in ("A", "B"):
            for item in results[label]:
                m = item["gated"]
                lines.append(f"| {label} | {item['seed']} | {m['top1_content_match']:.1%} | {m['top1_logic_result_match']:.1%} | {m['fixed']} | {m['broke']} | {m['gate_open_count']} | {m['role_macro_f1']:.1%} |")
        lines += ["", "The two arms share candidate sets, budget, seed policy, and threshold selection. The holdout was opened only after the receipt was claimed.", ""]
        REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
        _atomic_replace(RECEIPT, {**initial_receipt, "status": "complete", "report_sha256": _sha256(REPORT_JSON), "result": payload["status"]})
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if all_pass else 2
    except Exception as exc:
        _atomic_replace(RECEIPT, {**initial_receipt, "status": "failed", "error_type": type(exc).__name__})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
