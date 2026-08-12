"""P4-109/M4: one-shot bounded structural candidate selector evaluation."""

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
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch import nn

from kotowake.models.morphology_encoder import MorphologyEncoder, MorphologyEncoderConfig, MorphologyVocabulary
from kotowake.v2.dataset_roles import require_policy
from kotowake.v2.eval_boundaries import load_boundary_manifest
from kotowake.v2.eval_policy import resolve
from kotowake.v2.p4_100 import evaluate_arm
from kotowake.v2.p4_100.candidates import Candidate, CandidateSet
from kotowake.v2.p4_100.harness import preflight_logic_results
from kotowake.v2.p4_100.scorers import CandidateScorer, RuleOnlyScorer
from kotowake.v2.structural_candidates import generate_structural_candidates


OPS = ("exception_priority", "quantification")
LABELS = {name: index for index, name in enumerate(OPS)}
TRAIN_POLICY = "structural-corpus-v2-train"
TUNE_POLICY = "structural-selector-tune-v2"
HOLDOUT_POLICY = "structural-selector-holdout-v2"
THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999)
SEEDS = (0, 1, 2)
MODEL_NAME = "cl-tohoku/bert-base-japanese"
CHECKPOINT_DIR = ROOT / "artifacts/m4_structural_selector_v1"
RECEIPT = ROOT / "docs/evaluation/receipts/structural-selector-holdout-v2.receipt.json"
REPORT_JSON = ROOT / "docs/reports/v2-p4-109-structural-selector-v2.json"
REPORT_MD = ROOT / "docs/reports/v2-p4-109-structural-selector-v2.md"


def _read_rows(policy_name: str) -> list[dict[str, Any]]:
    path = resolve(policy_name).resolved_dataset()
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unavailable"


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_create(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o644)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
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
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _candidate_sets(rows: Sequence[dict[str, Any]]) -> list[CandidateSet]:
    result: list[CandidateSet] = []
    for row in rows:
        rule = str(row["metadata"]["mechanical_checks"]["rule_jir"])
        generated = generate_structural_candidates(str(row["id"]), str(row["input"]), rule)
        candidates = tuple(Candidate(item.jir, item.operation) for item in generated.candidates)
        result.append(CandidateSet(str(row["id"]), str(row["input"]), rule, candidates, tuple()))
    return result


def _candidate_operations(candidate_set: CandidateSet) -> list[str]:
    return [str(candidate.origin).removeprefix("typed:") for candidate in candidate_set.candidates]


class StructuralClassifier(nn.Module):
    def __init__(self, arm: str, *, vocab: MorphologyVocabulary | None = None) -> None:
        super().__init__()
        self.arm = arm
        self.vocab = vocab
        if arm == "A":
            if vocab is None:
                raise ValueError("A requires morphology vocabulary")
            self.encoder = MorphologyEncoder(MorphologyEncoderConfig(
                vocab_size=len(vocab), embed_dim=64, hidden_dim=96,
                projection_dim=64, dropout=0.0
            ))
            self.head = nn.Sequential(nn.Linear(64, 48), nn.GELU(), nn.Linear(48, len(OPS)))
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
            self.head = nn.Linear(int(self.encoder.config.hidden_size), len(OPS))
        else:
            raise ValueError(arm)

    def forward(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        if self.arm == "A":
            assert self.vocab is not None
            ids = torch.tensor([self.vocab.encode(text, 128) for text in texts], dtype=torch.long, device=device)
            mask = (ids != MorphologyVocabulary.PAD).long()
            encoded = self.encoder.encode(ids, mask)
            return self.head(encoded)
        encoded = self.tokenizer(list(texts), padding=True, truncation=True, max_length=128, return_tensors="pt")
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = (hidden * attention_mask.unsqueeze(-1).float()).sum(1) / attention_mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(pooled)


def _train_model(arm: str, seed: int, rows: Sequence[dict[str, Any]], device: torch.device) -> tuple[StructuralClassifier, dict[str, Any]]:
    _seed(seed)
    texts = [str(row["input"]) for row in rows]
    vocab = MorphologyVocabulary.build(texts) if arm == "A" else None
    model = StructuralClassifier(arm, vocab=vocab).to(device)
    labels = torch.tensor([LABELS[str(row["metadata"]["mechanical_checks"]["operation"])] for row in rows], dtype=torch.long, device=device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-3 if arm == "A" else 8e-4)
    model.train()
    for _epoch in range(30):
        order = torch.randperm(len(texts), device=device)
        for start in range(0, len(texts), 32):
            indices = order[start : start + 32].tolist()
            logits = model([texts[index] for index in indices], device)
            loss = nn.functional.cross_entropy(logits, labels[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = CHECKPOINT_DIR / f"{arm}-seed{seed}.pt"
    torch.save({"arm": arm, "seed": seed, "state_dict": model.state_dict()}, checkpoint)
    return model, {"path": str(checkpoint.relative_to(ROOT)), "sha256": _sha256(checkpoint), "parameters": sum(p.numel() for p in model.parameters())}


def _predict(model: StructuralClassifier, rows: Sequence[dict[str, Any]], device: torch.device) -> list[list[float]]:
    with torch.no_grad():
        return torch.softmax(model([str(row["input"]) for row in rows], device), dim=-1).cpu().tolist()


class StructuralScorer(CandidateScorer):
    name = "neural-structural-scorer"

    def __init__(self, probabilities: dict[str, list[float]], operations: dict[str, list[str]], threshold: float) -> None:
        self.probabilities = probabilities
        self.operations = operations
        self.threshold = threshold
        self.gate_open_count = 0
        self.gate_closed_count = 0
        self.close_reasons: Counter[str] = Counter()

    def score(self, sentence: str, candidates: Sequence[str]) -> Sequence[float]:
        probs = self.probabilities.get(sentence)
        ops = self.operations.get(sentence, ["rule"] * len(candidates))
        if probs is None:
            self.gate_closed_count += 1
            self.close_reasons["missing_prediction"] += 1
            return [1.0] + [0.0] * (len(candidates) - 1)
        scored = [(index, probs[LABELS[op]]) for index, op in enumerate(ops) if op in LABELS]
        if not scored:
            self.gate_closed_count += 1
            self.close_reasons["no_structural_candidate"] += 1
            return [1.0] + [0.0] * (len(candidates) - 1)
        index, score = max(scored, key=lambda item: (item[1], -item[0]))
        if score < self.threshold:
            self.gate_closed_count += 1
            self.close_reasons["below_threshold"] += 1
            return [1.0] + [0.0] * (len(candidates) - 1)
        self.gate_open_count += 1
        result = [0.0] * len(candidates)
        result[index] = score
        return result


def _threshold_metrics(rows: Sequence[dict[str, Any]], sets: Sequence[CandidateSet], probabilities: list[list[float]], threshold: float) -> tuple[float, int]:
    by_input = {str(row["input"]): values for row, values in zip(rows, probabilities)}
    operations = {item.sentence: _candidate_operations(item) for item in sets}
    metrics = evaluate_arm("structural-tune", rows, sets, StructuralScorer(by_input, operations, threshold))
    return metrics.top1_content_match, metrics.broke


def _choose_threshold(rows: Sequence[dict[str, Any]], sets: Sequence[CandidateSet], probabilities: list[list[float]]) -> tuple[float, list[dict[str, Any]]]:
    grid = []
    for threshold in THRESHOLDS:
        content, broke = _threshold_metrics(rows, sets, probabilities, threshold)
        grid.append({"threshold": threshold, "content": content, "break": broke})
    safe = [item for item in grid if item["break"] == 0]
    if not safe:
        raise RuntimeError("structural selector tune has no break=0 threshold")
    selected = max(safe, key=lambda item: (item["content"], item["threshold"]))
    return float(selected["threshold"]), grid


def _evaluate(label: str, seed: int, rows: Sequence[dict[str, Any]], sets: Sequence[CandidateSet], model: StructuralClassifier, tune_rows: Sequence[dict[str, Any]], tune_sets: Sequence[CandidateSet], device: torch.device, baseline: float) -> dict[str, Any]:
    tune_probabilities = _predict(model, tune_rows, device)
    threshold, threshold_grid = _choose_threshold(tune_rows, tune_sets, tune_probabilities)
    probabilities = _predict(model, rows, device)
    by_input = {str(row["input"]): values for row, values in zip(rows, probabilities)}
    operations = {item.sentence: _candidate_operations(item) for item in sets}
    scorer = StructuralScorer(by_input, operations, threshold)
    metrics = evaluate_arm(f"{label}-seed{seed}-gated", rows, sets, scorer)
    protected = sum(1 for row, item in zip(rows, sets) if row["target_jir"] == item.rule_jir)
    return {
        "arm": label,
        "seed": seed,
        "threshold": threshold,
        "threshold_grid": threshold_grid,
        "gated": {
            **metrics.to_dict(),
            "gate_open_count": scorer.gate_open_count,
            "gate_closed_count": scorer.gate_closed_count,
            "close_reasons": dict(scorer.close_reasons),
            "protected_rule_correct": protected,
        },
    }


def _pass(item: dict[str, Any], baseline: float) -> bool:
    metrics = item["gated"]
    return bool(
        metrics["broke"] == 0
        and metrics["fixed"] > 0
        and metrics["top1_content_match"] > baseline
        and metrics["gate_open_count"] > 0
        and metrics["parse_rate"] == 1.0
        and metrics["validate_rate"] == 1.0
        and metrics["grounding_rate"] == 1.0
        and metrics["protected_rule_correct"] > 0
    )


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    if RECEIPT.exists() or REPORT_JSON.exists() or REPORT_MD.exists():
        raise RuntimeError("structural M4 artifacts already exist; refusing retry")
    holdout_policy = resolve(HOLDOUT_POLICY)
    boundary = load_boundary_manifest(holdout_policy.resolved_boundary())
    if boundary.manifest_sha256 != holdout_policy.boundary_commitment:
        raise RuntimeError("structural holdout boundary commitment mismatch")
    train_policy = resolve(TRAIN_POLICY)
    tune_policy = resolve(TUNE_POLICY)
    require_policy(train_policy)
    require_policy(tune_policy)
    train_rows = _read_rows(TRAIN_POLICY)
    tune_rows = _read_rows(TUNE_POLICY)
    preflight_logic_results(train_rows)
    preflight_logic_results(tune_rows)
    train_sets = _candidate_sets(train_rows)
    tune_sets = _candidate_sets(tune_rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models: dict[tuple[str, int], StructuralClassifier] = {}
    checkpoints: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
    for arm in ("A", "B"):
        for seed in SEEDS:
            model, checkpoint = _train_model(arm, seed, train_rows, device)
            models[(arm, seed)] = model
            checkpoints[arm].append({"seed": seed, **checkpoint})
    initial = {
        "schema_version": "kotowake.structural-selector-receipt.v1",
        "status": "claimed",
        "policy": HOLDOUT_POLICY,
        "dataset_id": holdout_policy.dataset_id,
        "dataset_sha256": boundary.source_sha256,
        "manifest_sha256": boundary.manifest_sha256,
        "code_commit": _commit(),
        "train_policy": TRAIN_POLICY,
        "tune_policy": TUNE_POLICY,
        "seeds": list(SEEDS),
        "one_shot": "receipt-created-before-holdout-row-read-no-retry",
        "checkpoints": checkpoints,
        "claimed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _atomic_create(RECEIPT, initial)
    try:
        require_policy(holdout_policy)
        holdout_rows = _read_rows(HOLDOUT_POLICY)
        preflight_logic_results(holdout_rows)
        holdout_sets = _candidate_sets(holdout_rows)
        baseline_metrics = evaluate_arm("rule-only", holdout_rows, holdout_sets, RuleOnlyScorer())
        baseline = baseline_metrics.top1_content_match
        results: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
        for arm in ("A", "B"):
            for seed in SEEDS:
                results[arm].append(_evaluate(arm, seed, holdout_rows, holdout_sets, models[(arm, seed)], tune_rows, tune_sets, device, baseline))
        passes = {arm: all(_pass(item, baseline) for item in values) for arm, values in results.items()}
        status = "pass" if all(passes.values()) else "fail"
        payload = {
            "schema_version": "kotowake.structural-selector-report.v1",
            "status": status,
            "baseline": baseline_metrics.to_dict(),
            "arms": results,
            "passes": passes,
            "all_required_arms_pass": all(passes.values()),
            "holdout_rows": len(holdout_rows),
            "checkpoint_hashes": checkpoints,
        }
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        REPORT_JSON.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        lines = ["# P4-109 structural selector v2", "", f"status: **{status}**", "", f"rule-only baseline: {baseline:.1%}", "", "| arm | seed | content | fix | break | gate open |", "|---|---:|---:|---:|---:|---:|"]
        for arm in ("A", "B"):
            for item in results[arm]:
                m = item["gated"]
                lines.append(f"| {arm} | {item['seed']} | {m['top1_content_match']:.1%} | {m['fixed']} | {m['broke']} | {m['gate_open_count']} |")
        REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _atomic_replace(RECEIPT, {**initial, "status": "complete", "result": status, "report_sha256": _sha256(REPORT_JSON)})
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if status == "pass" else 2
    except Exception as exc:
        _atomic_replace(RECEIPT, {**initial, "status": "failed", "error_type": type(exc).__name__})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
