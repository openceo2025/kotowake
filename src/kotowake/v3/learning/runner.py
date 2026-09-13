"""Bounded, resumable-after-training R3 pilot. Never trains from evaluation rows."""
from hashlib import sha256
from collections import Counter
import json
import math
from pathlib import Path
import random
import resource
import time

import torch

from .text import encode_text
from .model import MeaningModel, batch_inputs, objective, training_target
from .execution import execute_heads
from .metrics import action, calibrate, summarize, compare_families
from ..research_data.experiment import SPEC
from ..research_data.seal import load_split, write_new

MANIFEST_SHA = "6fcb0aa7e5350de85198106a3244cf6149c4cdaddc46c1cc79f5f12bf88ad214"
ARMS = ("direct", "top1", "mixture")


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else "NaN"
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def save(path, value):
    write_new(path, (json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False) + "\n").encode())


def fingerprint(root):
    paths = sorted((root / "src/kotowake/v3/learning").glob("*.py"))
    paths += [root / "docs/v3/tasks/R3-learning.md", root / "scripts/r3_run.py"]
    return {str(p.relative_to(root)): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


class TextPredictor:
    """Public runtime boundary accepts only one text, never a dataset row."""
    def __init__(self, model, device):
        self.model, self.device = model.eval(), device

    def __call__(self, text: str):
        start = time.perf_counter()
        try:
            item = encode_text(text)
        except (TypeError, ValueError) as exc:
            return {"complete": False, "reason": str(exc), "seconds": time.perf_counter() - start}
        try:
            return self._infer(item, start)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return {"complete": False, "reason": "encoder CUDA OOM", "seconds": time.perf_counter() - start}

    def _infer(self, item, start):
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            heads = self.model(*batch_inputs([item], self.device))
        if self.device == "cuda":
            torch.cuda.synchronize()
        if any(not torch.isfinite(value).all() for value in heads.values()):
            return {"complete": False, "reason": "nonfinite model heads", "seconds": time.perf_counter() - start}
        serial_heads = {k: v[0].cpu().tolist() for k, v in heads.items()}
        elapsed = time.perf_counter() - start
        if self.device == "cuda" and torch.cuda.max_memory_reserved() > SPEC["training"]["max_vram_bytes"]:
            return {"complete": False, "reason": "encoder VRAM limit", "seconds": elapsed}
        if elapsed > SPEC["inference"]["wall_seconds_per_question"]:
            return {"complete": False, "reason": "encoder time limit", "seconds": elapsed}
        return {"complete": True, "labels": list(item.labels), "names": list(item.names),
                "heads": serial_heads, "seconds": elapsed,
                "peak_vram_reserved": torch.cuda.max_memory_reserved() if self.device == "cuda" else None}


def train(rows, seed, directory, identity):
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "checkpoint.pt"
    torch.manual_seed(seed)
    random.seed(seed)
    model = MeaningModel().cuda()
    if checkpoint.exists():
        # Local checkpoint produced here, authenticated by its separate digest.
        record = json.loads((directory / "training.json").read_text())
        if record["identity"] != identity or sha256(checkpoint.read_bytes()).hexdigest() != record["checkpoint_sha256"]:
            raise ValueError("checkpoint identity mismatch")
        model.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=False)["model"])
        return model, record
    if (directory / "started.json").exists():
        raise RuntimeError("interrupted training has no final checkpoint; do not reset its budget")
    save(directory / "started.json", {"identity": identity, "seed": seed})
    items = [encode_text(row["text"]) for row in rows]
    targets = [training_target(row, item) for row, item in zip(rows, items)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=SPEC["training"]["lr"],
                                 weight_decay=SPEC["training"]["weight_decay"])
    rng = random.Random(seed)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    progress = []
    updates = 0
    stop = "max_updates"
    model.train()
    try:
        for step in range(SPEC["training"]["max_updates"]):
            if time.perf_counter() - started >= SPEC["training"]["wall_seconds_per_seed_arm"]:
                stop = "wall_limit"
                break
            indices = rng.sample(range(len(rows)), SPEC["training"]["batch"])
            optimizer.zero_grad(set_to_none=True)
            heads = model(*batch_inputs([items[i] for i in indices], "cuda"))
            loss = objective(heads, [targets[i] for i in indices])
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
            if torch.cuda.max_memory_reserved() > SPEC["training"]["max_vram_bytes"]:
                stop = "vram_limit"
                break
            if updates == 1 or updates % 50 == 0:
                entry = {"updates": updates, "loss": float(loss.detach()), "seconds": time.perf_counter() - started}
                progress.append(entry)
                save(directory / f"progress-{updates:04d}.json", entry)
                print(json.dumps({"seed": seed, **entry}), flush=True)
    except torch.cuda.OutOfMemoryError:
        stop = "cuda_oom"
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    elapsed = time.perf_counter() - started
    if elapsed > SPEC["training"]["wall_seconds_per_seed_arm"]:
        stop = "wall_limit"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(), "updates": updates,
                "elapsed": elapsed, "identity": identity}, checkpoint)
    record = {"seed": seed, "identity": identity, "updates": updates, "stop": stop,
              "seconds": elapsed, "parameters": sum(p.numel() for p in model.parameters()),
              "peak_vram_allocated": torch.cuda.max_memory_allocated(),
              "peak_vram_reserved": torch.cuda.max_memory_reserved(),
              "peak_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(), "progress": progress}
    save(directory / "training.json", record)
    return model.eval(), record


def distributions(raw, temperature):
    if not raw["complete"]:
        return {arm: {"names": [], "probabilities": None, "complete": False,
                      "reason": raw["reason"], "seconds": raw["seconds"]} for arm in ARMS}
    start = time.perf_counter()
    result = execute_heads(tuple(raw["labels"]), tuple(raw["names"]), raw["heads"], temperature)
    elapsed = time.perf_counter() - start + raw["seconds"]
    for arm in ARMS:
        result[arm]["names"] = raw["names"]
        result[arm]["seconds"] = elapsed  # Shared execution upper bound, not marginal arm cost.
        if elapsed > SPEC["inference"]["wall_seconds_per_question"]:
            result[arm].update(complete=False, probabilities=None, unresolved_mass=1., reason="end-to-end time limit")
    return result


def score_diagnostics(rows, raw, decoded):
    """Gold is consulted only after predictions have been saved."""
    totals = {key: [0, 0] for key in ("name", "edge", "anchor", "focus", "hops", "world_exact", "program_oracle")}
    for row, prediction, output in zip(rows, raw, decoded):
        if not prediction["complete"] or output.get("world") is None:
            for key in totals:
                totals[key][1] += 6 if key == "name" else 30 if key == "edge" else 1
            continue
        target = training_target(row, encode_text(row["text"]))
        world = output["world"]
        pred_edges = {tuple(e) for e in world["edges"]}
        gold_edges = {(a, b) for a in range(6) for b in range(6) if target["edge"][a][b]}
        names_ok = list(world["name_indices"]) == target["name"]
        edges_ok = pred_edges == gold_edges
        heads = prediction["heads"]
        for key in ("anchor", "focus", "hops"):
            got = max(range(len(heads[key])), key=lambda i: heads[key][i])
            totals[key][0] += got == target[key]
            totals[key][1] += 1
        totals["name"][0] += sum(a == b for a, b in zip(world["name_indices"], target["name"]))
        totals["name"][1] += 6
        totals["edge"][0] += sum(((a, b) in pred_edges) == ((a, b) in gold_edges) for a in range(6) for b in range(6) if a != b)
        totals["edge"][1] += 30
        totals["world_exact"][0] += names_ok and edges_ok
        totals["world_exact"][1] += 1
        focus = None if target["focus"] == 0 else target["focus"] - 1
        reachable = names_ok and edges_ok and output["focus"] == focus and any(
            c["anchor"] == target["anchor"] and c["hops"] == target["hops"] for c in output["candidates"])
        totals["program_oracle"][0] += reachable
        totals["program_oracle"][1] += 1
    return totals


def paired_diagnostics(rows, predictions):
    groups = {}
    for row, prediction in zip(rows, predictions):
        groups.setdefault(row["family_id"], {})[row["variant"]] = (row, prediction)
    invariance, interventions = [], []
    for group in groups.values():
        base_row, base = group["ambiguous_different_answers"]
        def correct(row, pred):
            return (pred["route"] == "CLARIFY" if len(row["gold"]["names"]) > 1 else
                    pred["route"] == "ANSWER" and pred["answer"] == row["gold"]["names"][0])
        for variant in ("fact_order", "source_replay", "renamed", "irrelevant_name"):
            row, other = group[variant]
            l1 = None
            if base["complete"] and other["complete"]:
                a = dict(zip(base["names"], base["probabilities"]))
                b = dict(zip(other["names"], other["probabilities"]))
                l1 = sum(abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys())
            invariance.append({"variant": variant, "same_action": (base["route"], base.get("answer")) ==
                               (other["route"], other.get("answer")), "probability_l1": l1,
                               "both_correct": correct(base_row, base) and correct(row, other)})
        for variant in ("context_b", "name_intervention", "anchor_intervention"):
            baseline = "ambiguous_different_answers" if variant == "anchor_intervention" else "context_a"
            base_row, base = group[baseline]
            row, other = group[variant]
            interventions.append({"variant": variant, "gold_answer_changed": base_row["gold"]["names"] != row["gold"]["names"],
                                  "both_correct": correct(base_row, base) and correct(row, other)})
    return {"invariance_pairs": invariance, "intervention_pairs": interventions}


def gold_program_diagnostic(rows):
    # This is an upper-bound diagnostic AFTER model predictions, not inference input.
    from ..research_data.world_reference import evaluate_world
    matched = 0
    for row in rows:
        item = encode_text(row["text"])
        target = training_target(row, item)
        heads = {"name": [[10. if n == value else -10. for n in range(2)] for value in target["name"]],
                 "edge": [[10. if v else -10. for v in line] for line in target["edge"]],
                 "direct": [0., 0.]}
        for key, size in (("anchor", 6), ("focus", 7), ("hops", 4)):
            heads[key] = [10. if i == target[key] else -10. for i in range(size)]
        result = execute_heads(item.labels, item.names, heads)["top1"]
        reference = evaluate_world(row["world"], row["query"])
        expected = dict(zip(reference.names, reference.probabilities))
        matched += result["complete"] and all(abs(p - float(expected.get(n, 0))) < 1e-12
                         for n, p in zip(item.names, result["probabilities"]))
    return {"matched": matched, "rows": len(rows), "not_learned_performance": True}


def execution_summary(predictions):
    latencies = sorted(p["seconds"] for p in predictions)
    return {"latency_seconds_mean": sum(latencies) / len(latencies),
            "latency_seconds_max": max(latencies),
            "latency_scope": "encoder_plus_shared_three_arm_execution_upper_bound",
            "raw_route_counts": dict(Counter(p.get("raw_route", "NOT_EXECUTED") for p in predictions)),
            "complete_count": sum(p["complete"] for p in predictions),
            "conditional_retained_mass_mean": sum(1 - p.get("unresolved_mass", 1.) for p in predictions) / len(predictions),
            "world_uncertainty_integrated": False}


def run(root: Path, output: Path):
    # Authenticate development artifacts before model construction/CUDA setup.
    directory = root / "data/v3/r2/v2"
    train_rows = load_split(directory, manifest_sha256=MANIFEST_SHA, split="train", purpose="training")
    tune_rows = load_split(directory, manifest_sha256=MANIFEST_SHA, split="dev_tune", purpose="calibration")
    if not torch.cuda.is_available():
        raise RuntimeError("sealed CUDA experiment requires GPU; no CPU fallback")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = fingerprint(root)
    settings = {"contract": "r3-learning.1", "manifest_sha256": MANIFEST_SHA, "spec": SPEC,
                "source": source, "torch": torch.__version__, "device": torch.cuda.get_device_name(),
                "scope": "fixed_greedy_world_conditional_query_mixture", "training_shared": True}
    identity = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    save(output / "settings.json", settings)
    if (output / "metrics.json").exists():
        print("Existing completed run verified; no remeasurement.", flush=True)
        return
    for seed in SPEC["training_seeds"]:
        seed_dir = output / f"seed-{seed}"
        model, _ = train(train_rows, seed, seed_dir, identity)
        if not (seed_dir / "calibration.json").exists():
            heads_path = seed_dir / "tune-heads.json"
            if heads_path.exists():
                raw = json.loads(heads_path.read_text())
            else:
                raw = [TextPredictor(model, "cuda")(row["text"]) for row in tune_rows]
                save(heads_path, raw)
            by_temp = {t: [distributions(pred, t) for pred in raw] for t in SPEC["calibration"]["temperatures"]}
            calibration = {arm: calibrate(tune_rows, {t: [r[arm] for r in results] for t, results in by_temp.items()}) for arm in ARMS}
            save(seed_dir / "calibration.json", {"identity": identity, "arms": calibration})
        del model
        torch.cuda.empty_cache()
    # No evaluation rows are loaded until every seed's calibration is sealed.
    eval_rows = load_split(directory, manifest_sha256=MANIFEST_SHA, split="dev_eval", purpose="evaluation")
    all_predictions, per_seed = [], []
    for seed in SPEC["training_seeds"]:
        seed_dir = output / f"seed-{seed}"
        calibration_record = json.loads((seed_dir / "calibration.json").read_text())
        if calibration_record["identity"] != identity:
            raise ValueError("calibration identity mismatch")
        calibration = calibration_record["arms"]
        if (seed_dir / "predictions.json").exists():
            bundle = json.loads((seed_dir / "predictions.json").read_text())
        else:
            model, _ = train(train_rows, seed, seed_dir, identity)
            predictor = TextPredictor(model, "cuda")
            raw = [predictor(row["text"]) for row in eval_rows]
            predictions = {arm: [] for arm in ARMS}
            decoded = []
            for pred in raw:
                outputs = {t: distributions(pred, t) for t in set(c["temperature"] for c in calibration.values())}
                decoded.append(outputs[calibration["mixture"]["temperature"]])
                for arm in ARMS:
                    dist = outputs[calibration[arm]["temperature"]][arm]
                    predictions[arm].append({**dist, **action(dist, calibration[arm]["threshold"])})
            bundle = {"identity": identity, "row_ids": [r["row_id"] for r in eval_rows],
                      "raw": raw, "decoded": decoded, "predictions": predictions}
            save(seed_dir / "predictions.json", bundle)
            del model
            torch.cuda.empty_cache()
        if bundle["identity"] != identity or bundle["row_ids"] != [r["row_id"] for r in eval_rows]:
            raise ValueError("prediction identity mismatch")
        all_predictions.append(bundle["predictions"])
        per_seed.append({"seed": seed, "arms": {a: {**summarize(eval_rows, bundle["predictions"][a]),
                                                    "execution": execution_summary(bundle["predictions"][a])} for a in ARMS},
                         "training": json.loads((seed_dir / "training.json").read_text()),
                         "diagnostics": score_diagnostics(eval_rows, bundle["raw"], bundle["decoded"]),
                         "pairs": {a: paired_diagnostics(eval_rows, bundle["predictions"][a]) for a in ARMS}})
    report = {"identity": identity, "seeds": per_seed, "comparison": compare_families(eval_rows, all_predictions),
              "gold_program": gold_program_diagnostic(eval_rows)}
    save(output / "metrics.json", report)
    print(json.dumps(json_safe(report), ensure_ascii=False), flush=True)
