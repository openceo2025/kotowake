"""R3-J exploratory run: model x training schedule, ablations, unseen families.

Only the authenticated R2 ``train`` and ``dev_tune`` splits are loaded. The
unseen-family tests are generated here from structures R2 never used; they are
not ``dev_eval`` and nothing in this module can load it.

Phases are separated on disk. Every job saves raw head logits before any gold
is consulted, and scoring reads only those saved predictions, so a scoring
defect can be fixed without retraining and without touching a prediction.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys
import time
import unicodedata

import torch

from ..learning.execution import execute_heads
from ..learning.metrics import action, calibrate, summarize
from ..learning.model import MeaningModel, batch_inputs, objective, training_target
from ..research_data.experiment import SPEC
from ..research_data.seal import load_split, write_new
from .input import Tokenizer, encode_slots
from .model import SlotBindingModel, collate, learning_rate
from .worlds import (HOLDOUT_NAMES, R2_FAMILIES, holdout_structures, r2_structure_keys,
                     random_query_rows, recipe_rows, train_structures)


CONTRACT = "r3j-slot-binding.1"
MANIFEST_SHA256 = "6fcb0aa7e5350de85198106a3244cf6149c4cdaddc46c1cc79f5f12bf88ad214"
SEEDS = (0, 1, 2)
BATCH = SPEC["training"]["batch"]
WEIGHT_DECAY = SPEC["training"]["weight_decay"]
CLIP = SPEC["training"]["gradient_clip_norm"]
SCHEDULES = {
    # The sealed R2 budget that R3, R3-B..R3-I all trained under.
    "r3": {"updates": SPEC["training"]["max_updates"], "lr": SPEC["training"]["lr"],
           "warmup": 0, "cosine": False},
    # Fixed here before the run; six times the updates, warmup and cosine decay.
    "long": {"updates": 3000, "lr": 1e-3, "warmup": 100, "cosine": True},
}
ARMS = {
    "r3i_opaque_short": {"family": "legacy", "schedule": "r3"},
    "r3i_opaque_short__long": {"family": "legacy", "schedule": "long"},
    "slot_binding__r3_schedule": {"family": "slot", "schedule": "r3"},
    "slot_binding": {"family": "slot", "schedule": "long"},
    "slot_binding__no_identity": {"family": "slot", "schedule": "long", "identity": False},
    "slot_binding__mean_pool": {"family": "slot", "schedule": "long", "attention_pool": False},
    "slot_binding__augmented": {"family": "slot", "schedule": "long", "augment": True},
    # Added after run-1 was scored, to fill the cell run-1 left unmeasured.
    "r3i_opaque_short__long__augmented": {"family": "legacy", "schedule": "long",
                                          "augment": True, "post_hoc": True},
}
AUGMENT = {"per_family": 24, "seed": 20261115}
HOLDOUT_RANDOM = {"per_family": 12, "seed": 20261116}
EVALUATION_SPLITS = ("dev_tune", "holdout_recipe", "holdout_random")
ROUTES = ("direct", "top1", "mixture")
WALL_SECONDS_PER_JOB = 900
SOURCES = (
    "src/kotowake/v3/r3j/input.py", "src/kotowake/v3/r3j/model.py",
    "src/kotowake/v3/r3j/worlds.py", "src/kotowake/v3/r3j/runner.py",
    "src/kotowake/v3/r3i/input.py", "src/kotowake/v3/learning/model.py",
    "src/kotowake/v3/learning/execution.py", "src/kotowake/v3/learning/metrics.py",
    "src/kotowake/v3/research_data/generate.py",
    "src/kotowake/v3/research_data/world_reference.py",
    "src/kotowake/v3/research_data/experiment.py", "scripts/r3j_run.py",
)


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else "NaN"
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


def _dump(value) -> bytes:
    return (json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True, indent=1,
                       allow_nan=False) + "\n").encode("utf-8")


def _save(path: Path, value) -> None:
    write_new(path, _dump(value))


def _jsonl(rows: list[dict]) -> bytes:
    return b"".join(json.dumps(row, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":")).encode("utf-8") + b"\n" for row in rows)


class ArmAdapter:
    """One arm's text encoding, model and batching behind a text-only boundary."""

    def __init__(self, name: str, training_texts: list[str]):
        if name not in ARMS:
            raise ValueError(f"unknown arm: {name}")
        self.name = name
        self.options = {"identity": True, "attention_pool": True, "augment": False, **ARMS[name]}
        self.schedule = SCHEDULES[self.options["schedule"]]
        self.legacy = self.options["family"] == "legacy"
        self.tokenizer = None if self.legacy else Tokenizer.fit("chars", training_texts)

    def encode(self, text: str):
        if self.legacy:
            from ..r3i.input import Arm, encode_for_arm
            return encode_for_arm(text, Arm.OPAQUE_SHORT).text_input
        return encode_slots(text, self.tokenizer)

    def build_model(self):
        if self.legacy:
            return MeaningModel()
        return SlotBindingModel(self.tokenizer.vocabulary_size,
                                attention_pool=self.options["attention_pool"])

    def batch(self, items, device, rng=None):
        if self.legacy:
            return batch_inputs(items, device)
        return collate(items, device, identity=self.options["identity"], rng=rng)

    def describe(self) -> dict:
        return {"options": self.options, "schedule": self.schedule,
                "tokenizer": None if self.legacy else self.tokenizer.to_json()}


def build_datasets(train_rows: list[dict], tune_rows: list[dict]) -> dict:
    """Generate augmentation and unseen-family tests, then audit their separation."""
    names = train_rows[0]["world"]["name_domain"]
    augmentation = random_query_rows(train_structures(train_rows), names,
                                     AUGMENT["per_family"], AUGMENT["seed"], "train_augmented")
    structures = holdout_structures()
    recipe = [row for offset, edges in enumerate(structures)
              for row in recipe_rows(edges, R2_FAMILIES + offset, HOLDOUT_NAMES, "holdout_recipe")]
    randomized = random_query_rows(structures, HOLDOUT_NAMES, HOLDOUT_RANDOM["per_family"],
                                   HOLDOUT_RANDOM["seed"], "holdout_random")
    train_families = {row["family_id"] for row in train_rows}
    tune_families = {row["family_id"] for row in tune_rows}
    holdout_families = {row["family_id"] for row in recipe} | {row["family_id"] for row in randomized}
    if {row["family_id"] for row in augmentation} - train_families:
        raise ValueError("augmentation left the training families")
    if holdout_families & (r2_structure_keys() | train_families | tune_families):
        raise ValueError("a held-out family overlaps an R2 split")
    if len(holdout_families) != len(structures):
        raise ValueError("held-out families are not distinct structures")

    def normal(rows):
        return {unicodedata.normalize("NFKC", " ".join(row["text"].split())) for row in rows}

    seen = normal(train_rows) | normal(augmentation)
    if (normal(recipe) | normal(randomized) | normal(tune_rows)) & seen:
        raise ValueError("an evaluation input also appears in training")
    used_names = set(names) | set(tune_rows[0]["world"]["name_domain"])
    if used_names & set(HOLDOUT_NAMES):
        raise ValueError("held-out names must be unseen")
    return {"train_augmented": augmentation, "holdout_recipe": recipe, "holdout_random": randomized}


def train_job(adapter: ArmAdapter, rows: list[dict], seed: int, device: str,
              wall_seconds: float = WALL_SECONDS_PER_JOB):
    """Train one arm/seed. Returns ``(model, record)``; a stalled job stops cleanly."""
    schedule = adapter.schedule
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    model = adapter.build_model().to(device)
    torch.manual_seed(seed)  # as R3-I: dropout stream does not depend on the model's size
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    items = [adapter.encode(row["text"]) for row in rows]
    targets = [training_target(row, item) for row, item in zip(rows, items)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=schedule["lr"], weight_decay=WEIGHT_DECAY)
    batch_rng = random.Random(seed)
    key_rng = None if adapter.legacy else random.Random(1_000_003 + seed)
    started = time.monotonic()
    updates, stop, progress = 0, "max_updates", []
    model.train()
    for step in range(schedule["updates"]):
        if time.monotonic() - started >= wall_seconds:
            stop = "wall_limit"
            break
        indices = batch_rng.sample(range(len(rows)), BATCH)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, schedule)
        optimizer.zero_grad(set_to_none=True)
        heads = model(*adapter.batch([items[i] for i in indices], device, key_rng))
        loss = objective(heads, [targets[i] for i in indices])
        if not torch.isfinite(loss):
            stop = "nonfinite_loss"
            break
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        if not torch.isfinite(norm):
            stop = "nonfinite_gradient"
            break
        optimizer.step()
        updates = step + 1
        if updates == 1 or updates % 250 == 0:
            progress.append({"updates": updates, "loss": float(loss.detach()),
                             "seconds": time.monotonic() - started})
    if device == "cuda":
        torch.cuda.synchronize()
    record = {
        "arm": adapter.name, "seed": seed, "updates": updates, "stop": stop,
        "seconds": time.monotonic() - started, "training_rows": len(rows),
        "parameters": sum(p.numel() for p in model.parameters()),
        "max_input_tokens": max(len(item.tokens) for item in items),
        "peak_vram_reserved_bytes": (int(torch.cuda.max_memory_reserved())
                                     if device == "cuda" else None),
        "progress": progress,
    }
    return model.eval(), record


def predict_text(model, adapter: ArmAdapter, text: str, device: str) -> dict:
    """Runtime boundary: one text string in, raw head logits out. No row, no gold."""
    started = time.monotonic()
    try:
        item = adapter.encode(text)
    except (TypeError, ValueError) as error:
        return {"complete": False, "reason": str(error), "seconds": time.monotonic() - started}
    with torch.inference_mode():
        heads = model(*adapter.batch([item], device))
    if any(not torch.isfinite(value).all() for value in heads.values()):
        return {"complete": False, "reason": "nonfinite_model_head",
                "seconds": time.monotonic() - started}
    return {"complete": True, "labels": list(item.labels), "names": list(item.names),
            "unknown_tokens": getattr(item, "unknown_tokens", 0),
            "input_tokens": len(item.tokens),
            "heads": {key: value[0].cpu().tolist() for key, value in heads.items()},
            "seconds": time.monotonic() - started}


def _argmax(values) -> int:
    return max(range(len(values)), key=values.__getitem__)


def score_structure(rows: list[dict], raw: list[dict]) -> dict:
    """Compare the decoded world and query with gold by label, never by slot."""
    keys = ("name", "edge_set", "world_exact", "anchor", "focus", "hops", "program_exact")
    correct = Counter()
    hops_by_depth = {depth: [0, 0] for depth in range(4)}
    for row, prediction in zip(rows, raw):
        gold_depth = row["query"]["hops"]
        hops_by_depth[gold_depth][1] += 1
        if not prediction["complete"]:
            continue
        labels, names, heads = prediction["labels"], prediction["names"], prediction["heads"]
        world = execute_heads(tuple(labels), tuple(names), heads)["world"]
        label_of = {entity["id"]: entity["label"] for entity in row["world"]["entities"]}
        query = row["query"]
        anchor_ok = labels[_argmax(heads["anchor"])] == label_of[query["anchor"]]
        focus_slot = _argmax(heads["focus"])
        focus_ok = ((None if focus_slot == 0 else labels[focus_slot - 1])
                    == (None if query["focus"] is None else label_of[query["focus"]]))
        hops_ok = _argmax(heads["hops"]) == gold_depth
        correct["anchor"] += anchor_ok
        correct["focus"] += focus_ok
        correct["hops"] += hops_ok
        hops_by_depth[gold_depth][0] += hops_ok
        if world is None:
            continue
        gold_names = {entity["label"]: entity["name"] for entity in row["world"]["entities"]}
        predicted_names = {labels[i]: names[index] for i, index in enumerate(world["name_indices"])}
        matched = sum(predicted_names[label] == name for label, name in gold_names.items())
        gold_edges = {(label_of[a], label_of[b]) for a, b in row["world"]["edges"]}
        edges_ok = {(labels[a], labels[b]) for a, b in world["edges"]} == gold_edges
        world_ok = matched == len(gold_names) and edges_ok
        correct["name"] += matched
        correct["edge_set"] += edges_ok
        correct["world_exact"] += world_ok
        correct["program_exact"] += world_ok and anchor_ok and focus_ok and hops_ok
    totals = {key: len(rows) * (6 if key == "name" else 1) for key in keys}
    return {"rows": len(rows),
            "scores": {key: {"correct": correct[key], "total": totals[key]} for key in keys},
            "hops_by_gold_depth": {str(depth): {"correct": value[0], "total": value[1]}
                                   for depth, value in hops_by_depth.items()},
            "incomplete": sum(not prediction["complete"] for prediction in raw),
            "unknown_tokens": sum(prediction.get("unknown_tokens", 0) for prediction in raw)}


def _distributions(prediction: dict, temperature: float) -> dict:
    if not prediction["complete"]:
        return {route: {"names": [], "probabilities": None, "complete": False,
                        "reason": prediction["reason"]} for route in ROUTES}
    result = execute_heads(tuple(prediction["labels"]), tuple(prediction["names"]),
                           prediction["heads"], temperature)
    return {route: {**result[route], "names": prediction["names"]} for route in ROUTES}


def _ideal(row: dict, prediction: dict) -> bool:
    """Answer correctly when one name is determined; ask when it is not."""
    names = row["gold"]["names"]
    if len(names) == 1:
        return prediction["route"] == "ANSWER" and prediction["answer"] == names[0]
    return prediction["route"] == "CLARIFY"


def score_responses(rows_by_split: dict, raw_by_split: dict) -> dict:
    """Calibrate on dev_tune only, then apply that fixed choice to every split."""
    temperatures = SPEC["calibration"]["temperatures"]
    outputs = {split: {t: [_distributions(p, t) for p in raw_by_split[split]] for t in temperatures}
               for split in EVALUATION_SPLITS}
    report = {"calibration": {}, "splits": {split: {} for split in EVALUATION_SPLITS}}
    for route in ROUTES:
        chosen = calibrate(rows_by_split["dev_tune"],
                           {t: [o[route] for o in outputs["dev_tune"][t]] for t in temperatures})
        report["calibration"][route] = {"temperature": chosen["temperature"],
                                        "threshold": chosen["threshold"],
                                        "threshold_scores": chosen["threshold_scores"]}
        for split in EVALUATION_SPLITS:
            rows = rows_by_split[split]
            predictions = [{**o[route], **action(o[route], chosen["threshold"])}
                           for o in outputs[split][chosen["temperature"]]]
            summary = summarize(rows, predictions)
            summary.pop("per_row_scores")
            ideal = [_ideal(row, prediction) for row, prediction in zip(rows, predictions)]
            families = {}
            for row, ok in zip(rows, ideal):
                families.setdefault(row["family_id"], []).append(ok)
            summary["ideal_behavior"] = sum(ideal)
            summary["families"] = len(families)
            summary["families_all_ideal"] = sum(all(values) for values in families.values())
            misses = Counter("random" if row["variant"].startswith("random_") else row["variant"]
                             for row, ok in zip(rows, ideal) if not ok)
            summary["not_ideal_by_variant"] = dict(sorted(misses.items()))
            report["splits"][split][route] = summary
    return report


def _source_hashes(root: Path) -> dict:
    return {relative: sha256((root / relative).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for relative in SOURCES}


def _load_r2(root: Path):
    directory = root / "data/v3/r2/v2"
    train_rows = load_split(directory, manifest_sha256=MANIFEST_SHA256,
                            split="train", purpose="training")
    tune_rows = load_split(directory, manifest_sha256=MANIFEST_SHA256,
                           split="dev_tune", purpose="calibration")
    return train_rows, tune_rows


def run(root: Path, output: Path, *, device: str = "cuda", arms=None, seeds=SEEDS,
        wall_seconds: float = WALL_SECONDS_PER_JOB) -> dict:
    """Train, predict and score.

    A job whose predictions exist is never retrained. A job that hit the wall
    limit measured nothing; its record is kept as ``stalled-N.json`` and a later
    invocation may attempt it again.
    """
    root, output = Path(root).resolve(), Path(output).resolve()
    arms = tuple(ARMS) if arms is None else tuple(arms)
    train_rows, tune_rows = _load_r2(root)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    generated = build_datasets(train_rows, tune_rows)
    settings = {
        "contract": CONTRACT, "manifest_sha256": MANIFEST_SHA256, "arms": {a: ARMS[a] for a in arms},
        "schedules": SCHEDULES, "seeds": list(seeds), "batch": BATCH,
        "weight_decay": WEIGHT_DECAY, "gradient_clip_norm": CLIP, "augment": AUGMENT,
        "holdout_random": HOLDOUT_RANDOM, "holdout_names": list(HOLDOUT_NAMES),
        "allowed_r2_splits": ["train", "dev_tune"], "source_sha256": _source_hashes(root),
        "generated_sha256": {name: sha256(_jsonl(rows)).hexdigest()
                             for name, rows in generated.items()},
        "generated_rows": {name: len(rows) for name, rows in generated.items()},
        "generated_families": {name: len({row["family_id"] for row in rows})
                               for name, rows in generated.items()},
        "torch_version": torch.__version__, "python_version": sys.version,
        "scope": "exploratory; dev_tune was used during design; dev_eval never loaded",
    }
    _save(output / "settings.json", settings)
    for name, rows in generated.items():
        write_new(output / f"{name}.jsonl", _jsonl(rows))
    prediction_rows = {"train": train_rows, "dev_tune": tune_rows,
                       "holdout_recipe": generated["holdout_recipe"],
                       "holdout_random": generated["holdout_random"]}
    training_texts = [row["text"] for row in train_rows + generated["train_augmented"]]
    for seed in seeds:
        for arm in arms:
            directory = output / f"seed-{seed}" / arm
            if (directory / "predictions.json").exists():
                continue
            adapter = ArmAdapter(arm, training_texts)
            rows = train_rows + (generated["train_augmented"] if adapter.options["augment"] else [])
            model, record = train_job(adapter, rows, seed, device, wall_seconds)
            record["adapter"] = adapter.describe()
            record["device"] = device
            directory.mkdir(parents=True, exist_ok=True)
            print(json.dumps({"arm": arm, "seed": seed, "stop": record["stop"],
                              "seconds": round(record["seconds"], 1)}), flush=True)
            if record["stop"] == "max_updates":
                started = time.monotonic()
                predictions = {split: [predict_text(model, adapter, row["text"], device)
                                       for row in split_rows]
                               for split, split_rows in prediction_rows.items()}
                record["prediction_seconds"] = time.monotonic() - started
                torch.save({"model": model.state_dict(), "adapter": record["adapter"]},
                           directory / "checkpoint.pt")
                _save(directory / "training.json", record)
                _save(directory / "predictions.json",
                      {"arm": arm, "seed": seed,
                       "row_ids": {split: [row["row_id"] for row in split_rows]
                                   for split, split_rows in prediction_rows.items()},
                       "raw": predictions})
            else:
                attempt = len(list(directory.glob("stalled-*.json"))) + 1
                _save(directory / f"stalled-{attempt}.json", record)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
    return score_run(root, output, arms=arms, seeds=seeds)


def score_run(root: Path, output: Path, *, arms=None, seeds=SEEDS,
              result_name: str = "result.json") -> dict:
    """Score saved predictions only. Needs no GPU and changes no prediction."""
    root, output = Path(root).resolve(), Path(output).resolve()
    arms = tuple(ARMS) if arms is None else tuple(arms)
    train_rows, tune_rows = _load_r2(root)
    generated = build_datasets(train_rows, tune_rows)
    rows_by_split = {"train": train_rows, "dev_tune": tune_rows,
                     "holdout_recipe": generated["holdout_recipe"],
                     "holdout_random": generated["holdout_random"]}
    report = {"contract": CONTRACT, "arms": {}}
    for arm in arms:
        report["arms"][arm] = {}
        for seed in seeds:
            directory = output / f"seed-{seed}" / arm
            measured = (directory / "predictions.json").exists()
            stalled = sorted(directory.glob("stalled-*.json"))
            if measured:
                training = json.loads((directory / "training.json").read_text(encoding="utf-8"))
            elif stalled:
                training = json.loads(stalled[-1].read_text(encoding="utf-8"))
            else:
                training = {"stop": "not_run"}
            entry = {"measured": measured, "stalled_attempts": len(stalled),
                     "training": {key: training.get(key) for key in (
                         "updates", "stop", "seconds", "training_rows", "parameters",
                         "max_input_tokens", "peak_vram_reserved_bytes")}}
            if measured:
                bundle = json.loads((directory / "predictions.json").read_text(encoding="utf-8"))
                for split, rows in rows_by_split.items():
                    if bundle["row_ids"][split] != [row["row_id"] for row in rows]:
                        raise ValueError("saved predictions do not match the dataset rows")
                entry["prediction_seconds"] = training.get("prediction_seconds")
                entry["structure"] = {split: score_structure(rows_by_split[split], bundle["raw"][split])
                                      for split in rows_by_split}
                entry["response"] = score_responses(rows_by_split, bundle["raw"])
            report["arms"][arm][str(seed)] = entry
    _save(output / result_name, report)
    return report


def summary_lines(report: dict) -> list[str]:
    """Compact per-arm table: world/depth reading and mixture behaviour per split."""
    lines = []
    for arm, seeds in report["arms"].items():
        lines.append(arm)
        for split in EVALUATION_SPLITS:
            cells = []
            for seed, entry in seeds.items():
                if not entry["measured"]:
                    cells.append(f"s{seed}: not measured ({entry['training']['stop']})")
                    continue
                scores = entry["structure"][split]["scores"]
                mixture = entry["response"]["splits"][split]["mixture"]
                top1 = entry["response"]["splits"][split]["top1"]
                cells.append(
                    f"s{seed}: world {scores['world_exact']['correct']}/{scores['world_exact']['total']}"
                    f" hops {scores['hops']['correct']}/{scores['hops']['total']}"
                    f" mix ans {mixture['committed']}/{mixture['gold_singleton_count']} wrong {mixture['wrong']}"
                    f" ideal {mixture['ideal_behavior']}/{mixture['rows']}"
                    f" | top1 ideal {top1['ideal_behavior']}/{top1['rows']}")
            lines.append(f"  {split:15s} " + " ; ".join(cells))
    return lines


__all__ = ["ARMS", "ArmAdapter", "CONTRACT", "EVALUATION_SPLITS", "SCHEDULES", "SEEDS",
           "build_datasets", "predict_text", "run", "score_responses", "score_run",
           "score_structure", "summary_lines", "train_job"]
