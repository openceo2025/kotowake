"""One-shot R3-I runner; only authenticated R2 train/dev_tune are loaded."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import random
import resource
import sys
import time
from collections import Counter

import torch

from ..learning.execution import execute_heads
from ..learning.metrics import action, calibrate, summarize
from ..learning.model import MeaningModel, batch_inputs, objective
from ..research_data.experiment import SPEC
from ..research_data.seal import load_split, write_new
from .diagnostics import (family_world_exact, paired_response_diagnostics,
                          primary_screen, score_structure)
from .input import ARMS, Arm, encode_for_arm, target_for_model


CONTRACT = "r3i-input-representation.1"
RUN_ID = f"{CONTRACT}/run-1"
MANIFEST_SHA256 = "6fcb0aa7e5350de85198106a3244cf6149c4cdaddc46c1cc79f5f12bf88ad214"
JOB_ORDER = {
    0: (Arm.RAW_FIRST_SEEN, Arm.OPAQUE_LENGTH_PRESERVING, Arm.OPAQUE_SHORT, Arm.LEGACY_RAW_SORTED),
    1: (Arm.OPAQUE_LENGTH_PRESERVING, Arm.OPAQUE_SHORT, Arm.LEGACY_RAW_SORTED, Arm.RAW_FIRST_SEEN),
    2: (Arm.OPAQUE_SHORT, Arm.LEGACY_RAW_SORTED, Arm.RAW_FIRST_SEEN, Arm.OPAQUE_LENGTH_PRESERVING),
}
LIMITS = {
    "wall_seconds_per_job": 1800,
    "aggregate_training_seconds": 21600,
    "peak_rss_bytes": 8 * 1024**3,
    "peak_vram_reserved_bytes": 8 * 1024**3,
    "wall_seconds_per_input": 30,
    "aggregate_inference_seconds": 1800,
    "total_wall_seconds": 28800,
}
RESPONSE_ROUTES = ("direct", "top1", "mixture")


class BoundedRunStop(RuntimeError):
    """A fixed resource limit or incomplete job ended the one-shot run."""


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else "NaN"
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


def _save(path: Path, value) -> bytes:
    data = (json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True,
                       indent=2, allow_nan=False) + "\n").encode("utf-8")
    write_new(path, data)
    return data


def _hash_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _hash_json(value) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")).hexdigest()


def _state_hash(model) -> str:
    digest = sha256()
    for key, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(bytes(value.numpy().tobytes()))
    return digest.hexdigest()


def _peak_rss_bytes() -> int:
    # R3-I runs in the pinned Linux/WSL environment; ru_maxrss is KiB there.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _check_total_deadline(started: float):
    if time.monotonic() - started >= LIMITS["total_wall_seconds"]:
        raise BoundedRunStop("total wall-clock limit")


def _check_ram():
    peak = _peak_rss_bytes()
    if peak > LIMITS["peak_rss_bytes"]:
        raise BoundedRunStop("host RSS limit")
    return peak


def _score_with_rss_guard(function, *args):
    """Guard memory-intensive scoring and reporting computations."""
    _check_ram()
    result = function(*args)
    _check_ram()
    return result


def _batch_sequence(seed: int, row_count: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [rng.sample(range(row_count), SPEC["training"]["batch"])
            for _ in range(SPEC["training"]["max_updates"])]


def _checkpoint_barrier(records: list[dict], expected: int = 12) -> None:
    if len(records) != expected or any(not record.get("checkpoint_sha256") for record in records):
        raise RuntimeError("checkpoint barrier not satisfied")
    jobs = {(record.get("seed"), record.get("arm")) for record in records}
    expected_jobs = {(seed, arm.value) for seed in SPEC["training_seeds"] for arm in ARMS}
    if jobs != expected_jobs:
        raise RuntimeError("checkpoint barrier has duplicate or missing seed/arm jobs")
    if any(record.get("stop") != "max_updates" for record in records):
        raise RuntimeError("incomplete checkpoint set cannot enter prediction phase")


def _load_development_rows(root: Path):
    directory = root / "data/v3/r2/v2"
    train_rows = load_split(directory, manifest_sha256=MANIFEST_SHA256,
                            split="train", purpose="training")
    tune_rows = load_split(directory, manifest_sha256=MANIFEST_SHA256,
                           split="dev_tune", purpose="calibration")
    if len(train_rows) != 480 or len(tune_rows) != 96:
        raise ValueError("authenticated development row counts differ from the contract")
    return train_rows, tune_rows


def _postprediction_split_audit(train_rows: list[dict], tune_rows: list[dict]) -> dict:
    """Only inspect family/variant metadata after every prediction is durable."""
    import unicodedata

    def values(rows, key):
        return {row[key] for row in rows}

    report = {}
    for key in ("row_id", "root_id", "family_id"):
        train_values, tune_values = values(train_rows, key), values(tune_rows, key)
        overlap = train_values & tune_values
        if overlap:
            raise ValueError(f"post-prediction split overlap in {key}")
        report[f"{key}_overlap_count"] = 0
        report[f"train_unique_{key}"] = len(train_values)
        report[f"dev_tune_unique_{key}"] = len(tune_values)
    family_counts = Counter(row["family_id"] for row in tune_rows)
    if len(family_counts) != 8 or set(family_counts.values()) != {12}:
        raise ValueError("dev_tune must contain eight independent families with 12 rows each")
    train_family_counts = Counter(row["family_id"] for row in train_rows)
    if len(train_family_counts) != 40 or set(train_family_counts.values()) != {12}:
        raise ValueError("train must contain 40 independent families with 12 rows each")
    train_inputs = {unicodedata.normalize("NFKC", " ".join(row["text"].split()))
                    for row in train_rows}
    tune_inputs = {unicodedata.normalize("NFKC", " ".join(row["text"].split()))
                   for row in tune_rows}
    if train_inputs & tune_inputs:
        raise ValueError("post-prediction normalized input overlap")
    report["dev_tune_rows_per_family"] = dict(sorted(family_counts.items()))
    report["train_families"] = len(train_family_counts)
    report["train_normalized_input_overlap_count"] = 0
    return report


def _source_manifest(root: Path) -> dict:
    relative_paths = (
        "src/kotowake/v3/r3i/input.py",
        "src/kotowake/v3/r3i/diagnostics.py",
        "src/kotowake/v3/r3i/runner.py",
        "src/kotowake/v3/learning/text.py",
        "src/kotowake/v3/learning/model.py",
        "src/kotowake/v3/learning/execution.py",
        "src/kotowake/v3/learning/metrics.py",
        "src/kotowake/v3/research_data/experiment.py",
        "src/kotowake/v3/research_data/seal.py",
        "src/kotowake/v3/research_data/world_reference.py",
        "scripts/r3i_run.py",
        "docs/v3/tasks/R3-I-input-representation-diagnostic.md",
        "tests/v3/test_r3i_input.py",
        "tests/v3/test_r3i_diagnostics.py",
        "tests/v3/test_r3i_runner.py",
    )
    result = {}
    for relative in relative_paths:
        data = (root / relative).read_bytes().replace(b"\r\n", b"\n")
        result[relative] = sha256(data).hexdigest()
    return result


def _train_job(rows: list[dict], arm: Arm, seed: int, sequence: list[list[int]],
               output: Path, total_started: float) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = MeaningModel().cuda()
    initial_hash = _state_hash(model)
    items = [encode_for_arm(row["text"], arm).text_input for row in rows]
    targets = [target_for_model(row, encode_for_arm(row["text"], arm)) for row in rows]
    if any(len(item.tokens) > 2048 for item in items):
        raise ValueError("encoded training input exceeds sealed maximum length")
    optimizer = torch.optim.AdamW(model.parameters(), lr=SPEC["training"]["lr"],
                                 weight_decay=SPEC["training"]["weight_decay"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    updates = 0
    stop = "max_updates"
    progress = []
    model.train()
    try:
        for step, indices in enumerate(sequence):
            _check_total_deadline(total_started)
            if time.monotonic() - started >= LIMITS["wall_seconds_per_job"]:
                stop = "per_job_wall_limit"
                break
            optimizer.zero_grad(set_to_none=True)
            heads = model(*batch_inputs([items[index] for index in indices], "cuda"))
            loss = objective(heads, [targets[index] for index in indices])
            if not torch.isfinite(loss):
                stop = "nonfinite_loss"
                break
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), SPEC["training"]["gradient_clip_norm"])
            if not torch.isfinite(norm):
                stop = "nonfinite_gradient"
                break
            optimizer.step()
            torch.cuda.synchronize()
            updates = step + 1
            if torch.cuda.max_memory_reserved() > LIMITS["peak_vram_reserved_bytes"]:
                stop = "vram_limit"
                break
            if _peak_rss_bytes() > LIMITS["peak_rss_bytes"]:
                stop = "host_rss_limit"
                break
            if updates == 1 or updates % 50 == 0:
                entry = {"updates": updates, "loss": float(loss.detach()),
                         "seconds": time.monotonic() - started}
                progress.append(entry)
                _save(output / f"progress-{updates:04d}.json", entry)
    except torch.cuda.OutOfMemoryError:
        stop = "cuda_oom"
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    elapsed_before_save = time.monotonic() - started
    if elapsed_before_save > LIMITS["wall_seconds_per_job"]:
        stop = "per_job_wall_limit"
    payload = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "updates": updates, "seed": seed, "arm": arm.value,
        "initial_state_sha256": initial_hash,
    }
    buffer = BytesIO()
    torch.save(payload, buffer)
    checkpoint_bytes = buffer.getvalue()
    write_new(output / "checkpoint.pt", checkpoint_bytes)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    if _peak_rss_bytes() > LIMITS["peak_rss_bytes"]:
        stop = "host_rss_limit"
    if elapsed > LIMITS["wall_seconds_per_job"]:
        stop = "per_job_wall_limit"
    record = {
        "seed": seed, "arm": arm.value, "updates": updates, "stop": stop,
        "seconds_including_checkpoint_write": elapsed,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "initial_state_sha256": initial_hash,
        "batch_indices_sha256": _hash_json(sequence),
        "batch_order": "same seed sequence for all four arms",
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "peak_rss_bytes": _peak_rss_bytes(),
        "checkpoint_sha256": sha256(checkpoint_bytes).hexdigest(),
        "progress": progress,
    }
    _save(output / "training.json", record)
    del optimizer, model
    torch.cuda.empty_cache()
    if stop != "max_updates":
        raise BoundedRunStop(f"{arm.value}/seed-{seed} stopped: {stop}")
    return record


class TextPredictor:
    """Inference receives a text string and arm only; no row/gold is callable input."""

    def __init__(self, model, arm: Arm, device: str = "cuda"):
        self.model = model.eval()
        self.arm = arm
        self.device = device

    def __call__(self, text: str) -> dict:
        started = time.monotonic()
        try:
            encoded = encode_for_arm(text, self.arm)
        except (TypeError, ValueError) as exc:
            return {"complete": False, "reason": str(exc),
                    "seconds": time.monotonic() - started, "arm": self.arm.value}
        try:
            if self.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                heads = self.model(*batch_inputs([encoded.text_input], self.device))
            if self.device == "cuda":
                torch.cuda.synchronize()
            if any(not torch.isfinite(value).all() for value in heads.values()):
                return {"complete": False, "reason": "nonfinite_model_head",
                        "seconds": time.monotonic() - started, "arm": self.arm.value}
            result = {
                "complete": True, "arm": self.arm.value,
                "labels": list(encoded.labels), "names": list(encoded.names),
                "input_token_count": len(encoded.text_input.tokens),
                "heads": {key: value[0].detach().cpu().tolist()
                          for key, value in heads.items()},
                "seconds": time.monotonic() - started,
            }
            if self.device == "cuda":
                result["peak_vram_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
                if result["peak_vram_reserved_bytes"] > LIMITS["peak_vram_reserved_bytes"]:
                    result.update(complete=False, reason="vram_limit", heads=None)
            if result["seconds"] > LIMITS["wall_seconds_per_input"]:
                result.update(complete=False, reason="per_input_wall_limit", heads=None)
            return result
        except torch.cuda.OutOfMemoryError:
            if self.device == "cuda":
                torch.cuda.empty_cache()
            return {"complete": False, "reason": "cuda_oom", "input_token_count": None,
                    "seconds": time.monotonic() - started, "arm": self.arm.value}


def _save_prediction_partition(directory: Path, split: str, arm: Arm,
                               rows: list[dict], raw: list[dict], decoded: list[dict],
                               *, stop_reason: str | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    count = len(raw)
    _save(directory / f"predictions-{split}.json", {
        "run_id": RUN_ID, "split": split, "arm": arm.value,
        "row_ids": [row["row_id"] for row in rows[:count]],
        "expected_row_count": len(rows), "saved_row_count": count,
        "partition_complete": count == len(rows) and stop_reason is None,
        "stop_reason": stop_reason,
        "raw": raw, "decoded": decoded,
    })


def _predict_partition(model, rows: list[dict], arm: Arm, directory: Path,
                       split: str, inference_started: float, total_started: float) -> tuple[list, list]:
    predictor = TextPredictor(model, arm)
    raw, decoded = [], []

    def stop_with_partial(reason: str) -> None:
        if raw:
            _save_prediction_partition(directory, split, arm, rows, raw, decoded,
                                       stop_reason=reason)
        raise BoundedRunStop(reason)

    for row in rows:
        try:
            _check_total_deadline(total_started)
            _check_ram()
        except BoundedRunStop as exc:
            stop_with_partial(str(exc))
        item_started = time.monotonic()
        prediction = predictor(row["text"])
        output = ({"world": None, "focus": None, "candidates": []}
                  if not prediction["complete"] else
                  execute_heads(tuple(prediction["labels"]), tuple(prediction["names"]),
                                prediction["heads"]))
        if time.monotonic() - item_started > LIMITS["wall_seconds_per_input"]:
            prediction.update(complete=False, reason="per_input_wall_limit", heads=None)
            output = {"world": None, "focus": None, "candidates": []}
        # Persist only structural decoded outputs; full trace detail is not needed here.
        decoded.append({"world": output["world"], "focus": output["focus"],
                        "candidates": output["candidates"]})
        raw.append(prediction)
        if not prediction["complete"]:
            reason = prediction.get("reason", "incomplete_prediction")
            stop_with_partial(f"{split} inference stopped on incomplete prediction: {reason}")
        try:
            _check_ram()
            _check_total_deadline(total_started)
        except BoundedRunStop as exc:
            stop_with_partial(str(exc))
        elapsed = time.monotonic() - inference_started
        if elapsed > LIMITS["aggregate_inference_seconds"]:
            stop_with_partial("aggregate inference wall-clock limit")
    _save_prediction_partition(directory, split, arm, rows, raw, decoded)
    if time.monotonic() - inference_started > LIMITS["aggregate_inference_seconds"]:
        raise BoundedRunStop("aggregate inference wall-clock limit")
    return raw, decoded


def _load_model(checkpoint: Path):
    model = MeaningModel().cuda()
    saved = torch.load(checkpoint, map_location="cuda", weights_only=False)
    model.load_state_dict(saved["model"])
    return model.eval()


def _response_reports(rows: list[dict], raw: list[dict], total_started: float) -> tuple[dict, dict, dict]:
    by_temperature = {}
    for temperature in SPEC["calibration"]["temperatures"]:
        results = []
        for prediction in raw:
            _check_total_deadline(total_started)
            results.append(_distribution_outputs(prediction, temperature))
        by_temperature[temperature] = results
    calibration, actions, summaries = {}, {}, {}
    for arm in ("direct", "top1", "mixture"):
        _check_total_deadline(total_started)
        calibration[arm] = calibrate(
            rows, {temperature: [result[arm] for result in outputs]
                   for temperature, outputs in by_temperature.items()})
        selected = calibration[arm]["temperature"]
        threshold = calibration[arm]["threshold"]
        route_predictions = []
        for result in by_temperature[selected]:
            distribution = result[arm]
            route_predictions.append({**distribution, **action(distribution, threshold)})
        actions[arm] = route_predictions
        summary = summarize(rows, route_predictions)
        retained = [1.0 - float(prediction.get("unresolved_mass", 1.0))
                    for prediction in route_predictions if prediction["complete"]]
        summary["retained_mass_mean"] = (math.fsum(retained) / len(retained)
                                         if retained else None)
        summary["retained_mass_min"] = min(retained) if retained else None
        summary["paired_diagnostics"] = paired_response_diagnostics(rows, route_predictions)
        summaries[arm] = summary
    return calibration, actions, summaries


def _distribution_outputs(raw: dict, temperature: float) -> dict:
    """Decode stored model logits without importing the protected-split R3 runner."""
    if not raw["complete"]:
        return {route: {"names": [], "probabilities": None, "complete": False,
                        "reason": raw["reason"], "seconds": raw["seconds"]}
                for route in RESPONSE_ROUTES}
    started = time.monotonic()
    result = execute_heads(tuple(raw["labels"]), tuple(raw["names"]), raw["heads"], temperature)
    elapsed = time.monotonic() - started + raw["seconds"]
    for route in RESPONSE_ROUTES:
        result[route]["names"] = raw["names"]
        result[route]["seconds"] = elapsed
        if elapsed > LIMITS["wall_seconds_per_input"]:
            result[route].update(complete=False, probabilities=None, unresolved_mass=1.0,
                                 reason="end_to_end_time_limit")
    return result


def _assert_job_fairness(records: list[dict]):
    for seed in SPEC["training_seeds"]:
        subset = [record for record in records if record["seed"] == seed]
        if len(subset) != len(ARMS):
            raise RuntimeError("seed is missing a training arm")
        if {record["arm"] for record in subset} != {arm.value for arm in ARMS}:
            raise RuntimeError("seed has a duplicate or missing training arm")
        if len({record["initial_state_sha256"] for record in subset}) != 1:
            raise RuntimeError("same-seed arms did not share model initialization")
        if len({record["batch_indices_sha256"] for record in subset}) != 1:
            raise RuntimeError("same-seed arms did not share batch sequence")


def _artifact_hashes(directory: Path, exclude: tuple[str, ...] = ()) -> dict:
    return {str(path.relative_to(directory)).replace("\\", "/"): _hash_file(path)
            for path in sorted(directory.rglob("*"))
            if path.is_file() and str(path.relative_to(directory)).replace("\\", "/") not in exclude}


def _prediction_cost(raw: list[dict]) -> dict:
    elapsed = [float(item["seconds"]) for item in raw]
    token_counts = [item["input_token_count"] for item in raw
                    if type(item.get("input_token_count")) is int]
    vram = [item["peak_vram_reserved_bytes"] for item in raw
            if type(item.get("peak_vram_reserved_bytes")) is int]
    return {
        "input_count": len(raw), "input_token_count": sum(token_counts),
        "inputs_without_token_count": len(raw) - len(token_counts),
        "mean_seconds_per_input": math.fsum(elapsed) / len(elapsed) if elapsed else None,
        "max_seconds_per_input": max(elapsed) if elapsed else None,
        "peak_vram_reserved_bytes": max(vram) if vram else None,
    }


def run(root: Path, output: Path) -> dict:
    """Execute one fixed R3-I run. An existing path is never resumed or reused."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("R3-I run-1 already exists; do not resume or rerun")
    total_started = time.monotonic()
    phase = "authentication"
    opened = False
    try:
        train_rows, tune_rows = _load_development_rows(root)
        directory = root / "data/v3/r2/v2"
        dataset_hashes = {
            "manifest.json": _hash_file(directory / "manifest.json"),
            "train.jsonl": _hash_file(directory / "train.jsonl"),
            "dev_tune.jsonl": _hash_file(directory / "dev_tune.jsonl"),
        }
        if dataset_hashes["manifest.json"] != MANIFEST_SHA256:
            raise ValueError("caller-pinned R2 manifest hash mismatch")
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for split in ("train", "dev_tune"):
            entry = manifest["splits"][split]
            if (dataset_hashes[f"{split}.jsonl"] != entry["sha256"]
                    or (directory / f"{split}.jsonl").stat().st_size != entry["bytes"]):
                raise ValueError(f"authenticated {split} bytes changed after load")
        if not torch.cuda.is_available():
            raise RuntimeError("R3-I requires the sealed CUDA environment; no CPU fallback")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        output.mkdir(parents=True, exist_ok=False)
        opened = True
        settings = {
            "contract": CONTRACT, "run_id": RUN_ID,
            "manifest_sha256": MANIFEST_SHA256, "dataset_sha256": dataset_hashes,
            "spec": SPEC, "limits": LIMITS,
            "job_order": {str(seed): [arm.value for arm in JOB_ORDER[seed]]
                          for seed in sorted(JOB_ORDER)},
            "source_sha256": _source_manifest(root),
            "torch_version": torch.__version__,
            "python_version": sys.version,
            "cuda_version": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(),
            "allowed_splits": ["train", "dev_tune"],
            "claim_scope": "fixed R2 synthetic input-representation diagnostic",
        }
        settings["identity_sha256"] = _hash_json(settings)
        _save(output / "settings.json", settings)
        sequences = {seed: _batch_sequence(seed, len(train_rows))
                     for seed in SPEC["training_seeds"]}
        for seed, sequence in sequences.items():
            _save(output / f"batch-sequence-seed-{seed}.json", {
                "seed": seed, "indices": sequence,
                "sha256": _hash_json(sequence),
            })

        phase = "training"
        training_records = []
        aggregate_training = 0.0
        for seed in SPEC["training_seeds"]:
            for arm in JOB_ORDER[seed]:
                _check_total_deadline(total_started)
                record = _train_job(train_rows, arm, seed, sequences[seed],
                                    output / f"seed-{seed}" / arm.value, total_started)
                aggregate_training += record["seconds_including_checkpoint_write"]
                if aggregate_training > LIMITS["aggregate_training_seconds"]:
                    raise BoundedRunStop("aggregate training wall-clock limit")
                training_records.append(record)
        _assert_job_fairness(training_records)
        _checkpoint_barrier(training_records)
        _save(output / "checkpoint-index.json", {
            "identity_sha256": settings["identity_sha256"],
            "checkpoints": training_records,
            "barrier_satisfied_before_any_prediction": True,
        })

        phase = "prediction"
        inference_started = time.monotonic()
        saved_predictions = {}
        checkpoint_records = {(record["seed"], record["arm"]): record
                              for record in training_records}
        for seed in SPEC["training_seeds"]:
            for arm in JOB_ORDER[seed]:
                checkpoint = output / f"seed-{seed}" / arm.value / "checkpoint.pt"
                expected_checkpoint = checkpoint_records[(seed, arm.value)]["checkpoint_sha256"]
                if (not checkpoint.is_file()
                        or _hash_file(checkpoint) != expected_checkpoint):
                    raise RuntimeError("checkpoint barrier artifact is missing")
                model = _load_model(checkpoint)
                train_raw, train_decoded = _predict_partition(
                    model, train_rows, arm, output / f"seed-{seed}" / arm.value,
                    "train", inference_started, total_started)
                tune_raw, tune_decoded = _predict_partition(
                    model, tune_rows, arm, output / f"seed-{seed}" / arm.value,
                    "dev_tune", inference_started, total_started)
                saved_predictions[(seed, arm.value)] = {
                    "train_raw": train_raw, "train_decoded": train_decoded,
                    "tune_raw": tune_raw, "tune_decoded": tune_decoded,
                }
                del model
                torch.cuda.empty_cache()
        inference_elapsed = time.monotonic() - inference_started
        if inference_elapsed > LIMITS["aggregate_inference_seconds"]:
            raise BoundedRunStop("aggregate inference wall-clock limit")

        phase = "scoring"
        # Every train and dev_tune prediction file is durable before this point.
        _check_ram()
        split_audit = _postprediction_split_audit(train_rows, tune_rows)
        _check_ram()
        per_seed = {}
        family_rates = {}
        action_scores = {}
        aggregate_report = {"training_records": training_records,
                            "aggregate_training_seconds": aggregate_training,
                            "aggregate_inference_seconds": inference_elapsed,
                            "seeds": {}}
        for seed in SPEC["training_seeds"]:
            _check_total_deadline(total_started)
            per_seed[seed] = {}
            family_rates[seed] = {}
            action_scores[seed] = {}
            for arm in ARMS:
                _check_total_deadline(total_started)
                bundle = saved_predictions[(seed, arm.value)]
                train_structure = _score_with_rss_guard(score_structure,
                    train_rows, bundle["train_raw"], bundle["train_decoded"],
                    [encode_for_arm(row["text"], arm) for row in train_rows])
                train_structure["interpretation"] = "in_sample_training_diagnostic_only"
                tune_structure = _score_with_rss_guard(score_structure,
                    tune_rows, bundle["tune_raw"], bundle["tune_decoded"],
                    [encode_for_arm(row["text"], arm) for row in tune_rows])
                tune_structure["interpretation"] = "dev_tune_calibration_diagnostic_not_held_out"
                calibration, route_predictions, route_summaries = _score_with_rss_guard(
                    _response_reports,
                    tune_rows, bundle["tune_raw"], total_started)
                family_rates[seed][arm.value] = _score_with_rss_guard(
                    family_world_exact, tune_rows, tune_structure)
                action_scores[seed][arm.value] = route_summaries
                _check_ram()
                _save(output / f"seed-{seed}" / arm.value / "post-prediction-scores.json", {
                    "identity_sha256": settings["identity_sha256"],
                    "train_structure": train_structure,
                    "dev_tune_structure": tune_structure,
                    "calibration": calibration,
                    "dev_tune_response": route_summaries,
                    "dev_tune_actions": route_predictions,
                })
                per_seed[seed][arm.value] = {
                    "train_structure": train_structure,
                    "dev_tune_structure": tune_structure,
                    "calibration": calibration,
                    "dev_tune_response": route_summaries,
                    "cost": {
                        "train": _prediction_cost(bundle["train_raw"]),
                        "dev_tune": _prediction_cost(bundle["tune_raw"]),
                    },
                }
        screen = primary_screen(family_rates, action_scores)
        aggregate_report.update({"primary_screen": screen, "seeds": per_seed,
                                 "postprediction_split_audit": split_audit,
                                 "peak_process_rss_bytes": _peak_rss_bytes(),
                                 "total_wall_seconds_before_report": time.monotonic() - total_started,
                                  "scope_warning": (
                                      "dev_tune exploratory result; eight world families; "
                                      "not an independent generalization estimate")})
        _check_ram()
        aggregate_report["prediction_artifact_sha256"] = {
            relative: digest for relative, digest in _artifact_hashes(output).items()
            if relative.endswith("predictions-train.json") or relative.endswith("predictions-dev_tune.json")
        }
        report_bytes = _save(output / "result.json", aggregate_report)
        _check_ram()
        _check_total_deadline(total_started)
        _save(output / "result-index.json", {
            "identity_sha256": settings["identity_sha256"],
            "result_sha256": sha256(report_bytes).hexdigest(),
            "artifact_sha256": _artifact_hashes(output, exclude=("result-index.json",)),
            "protected_splits_loaded": [],
            "train_loaded": True, "dev_tune_loaded": True,
            "elapsed_through_index_seconds": time.monotonic() - total_started,
        })
        _check_total_deadline(total_started)
        return aggregate_report
    except BaseException as exc:
        if opened:
            try:
                _save(output / "failure.json", {
                    "run_id": RUN_ID, "phase": phase,
                    "error_type": type(exc).__name__, "error": str(exc),
                    "elapsed_seconds": time.monotonic() - total_started,
                    "run_is_not_resumable": True,
                })
            except BaseException:
                pass
        raise
