"""Diagnostic orchestration. Only the CLI's authenticated train/tune inputs."""
import gzip
from hashlib import sha256
import json
import math

import torch

from .engine import propose, diagnose_gold_names
from .auth import authenticate, IDENTITY, CHECKPOINTS, MANIFEST, TUNE
from ..learning.runner import TextPredictor, save, json_safe
from ..learning.model import MeaningModel, training_target
from ..learning.text import encode_text
from ..learning.metrics import action, calibrate, summarize
from ..research_data.seal import write_new

TEMPERATURES = (.5, 1., 2.)


def compressed(path, value):
    payload = json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    write_new(path, gzip.compress(payload, mtime=0))


def score(rows, predictions, threshold):
    result = summarize(rows, [dict(p, **action(p, threshold)) for p in predictions])
    result["zero_gold_support_count"] = sum(s["NLL"] == math.inf for s in result["per_row_scores"])
    return result


def head_fit(rows, raw, proposals):
    result = dict(rows=len(rows), applicable=0, name_correct=0, anchor_correct=0,
                  focus_correct=0, edge_set_exact=0, world_exact=0, reversed_edges=0,
                  tp=0, fp=0, fn=0, hops_confusion=[[0]*4 for _ in range(4)])
    for row, values, proposal in zip(rows, raw, proposals):
        common = proposal["common"]
        if not values["complete"] or not common.get("complete"):
            continue
        target = training_target(row, encode_text(row["text"]))
        result["applicable"] += 1
        predicted = common["world"]
        correct_names = sum(a == b for a, b in zip(predicted["name_indices"], target["name"]))
        result["name_correct"] += correct_names
        expected = {(a,b) for a in range(6) for b in range(6) if target["edge"][a][b]}
        actual = {tuple(edge) for edge in predicted["edges"]}
        result["tp"] += len(actual & expected)
        result["fp"] += len(actual - expected)
        result["fn"] += len(expected - actual)
        result["reversed_edges"] += sum((b,a) in expected for a,b in actual - expected)
        result["edge_set_exact"] += actual == expected
        result["world_exact"] += actual == expected and correct_names == 6
        heads = values["heads"]
        best = lambda key: max(range(len(heads[key])), key=heads[key].__getitem__)
        result["anchor_correct"] += best("anchor") == target["anchor"]
        result["focus_correct"] += best("focus") == target["focus"]
        result["hops_confusion"][target["hops"]][best("hops")] += 1
    for key, denominator in (("precision", result["tp"]+result["fp"]),
                             ("recall", result["tp"]+result["fn"])):
        result["edge_"+key] = result["tp"] / denominator if denominator else None
    denominator = 2*result["tp"]+result["fp"]+result["fn"]
    result["edge_f1"] = 2*result["tp"]/denominator if denominator else None
    result["name_denominator"] = 6*result["applicable"]
    return result


def run(root):
    # Do not expose an entry point accepting unauthenticated caller-supplied rows.
    rows, tune_caches = authenticate(root)
    # Match the original R3 numerical backend, without changing any weights.
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if set(rows) != {"train", "dev_tune"} or any(
            row["split"] != split for split, values in rows.items() for row in values):
        raise ValueError("R3-B accepts only train/dev_tune")
    directory = root / "data/v3/r3b/run-1"
    if (directory / "started.json").exists():
        raise ValueError("existing diagnostic run: inspect it; no silent retry")
    sources = list((root / "src/kotowake/v3/r3b").glob("*.py")) + [root / "scripts/r3b_run.py", root / "docs/v3/tasks/R3-B-diagnostic.md"]
    save(directory / "settings.json", {"prior_identity": IDENTITY, "checkpoints": CHECKPOINTS,
         "manifest_sha256": MANIFEST, "tune_heads_sha256": TUNE,
         "row_ids": {split: [row["row_id"] for row in values] for split, values in rows.items()},
         "numerics": {"threads": 4, "matmul_tf32": False, "cudnn_tf32": False},
         "source": {str(p.relative_to(root)): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sources},
         "scope": "train/dev_tune diagnostic only; no optimization; C is gold-name diagnostic"})
    # Never silently repeat a partially run diagnostic with different timing/output.
    write_new(directory / "started.json", b'{"started":true}\n')
    for seed in range(3):
        checkpoint = root / f"data/v3/r3/run-1/seed-{seed}/checkpoint.pt"
        # Recheck immediately before loading even after the CLI's all-seed preflight.
        if sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINTS[seed]:
            raise ValueError("checkpoint changed after preflight")
        model = MeaningModel()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
        predictor = TextPredictor(model.cuda(), "cuda")
        train_raw = []
        for index, row in enumerate(rows["train"], 1):
            train_raw.append(predictor(row["text"]))
            if index % 120 == 0:
                print(f"seed {seed}: train inference {index}/480", flush=True)
        folder = directory / f"seed-{seed}"
        compressed(folder / "train-heads.json.gz", train_raw)
        raw_by_split = {"train": train_raw, "dev_tune": tune_caches[seed]}
        proposals = {}
        for split, raw in raw_by_split.items():
            proposals[split] = {}
            for temperature in TEMPERATURES:
                proposals[split][temperature] = [propose(value, temperature) for value in raw]
                print(f"seed {seed}: A/B {split} T={temperature}", flush=True)
        # This durable boundary is intentionally BEFORE any C target extraction.
        compressed(folder / "ab.json.gz", proposals)
        predictions = {split: {arm: {t: [p[arm] for p in values] for t, values in temps.items()}
                                for arm in ("A", "B")} for split, temps in proposals.items()}
        for split, temps in proposals.items():
            assignments = [training_target(row, encode_text(row["text"]))["name"] for row in rows[split]]
            predictions[split]["C"] = {
                t: [dict(diagnose_gold_names(p["common"], names), names=raw.get("names"))
                    for p, names, raw in zip(values, assignments, raw_by_split[split])]
                for t, values in temps.items()}
        compressed(folder / "c.json.gz", {s: p["C"] for s,p in predictions.items()})
        calibration = {arm: calibrate(rows["dev_tune"], predictions["dev_tune"][arm]) for arm in ("A", "B", "C")}
        report = {"seed": seed, "calibration": calibration, "splits": {}}
        for split, arms in predictions.items():
            output = {"head_fit": head_fit(rows[split], raw_by_split[split], proposals[split][1.]), "arms": {}}
            paired = [i for i in range(len(rows[split])) if all(arms[a][1.][i]["complete"] for a in arms)]
            output["paired_temperature1_count"] = len(paired)
            for arm, temps in arms.items():
                selected = calibration[arm]
                output["arms"][arm] = {
                    "temperature1": score(rows[split], temps[1.], None),
                    "calibrated": score(rows[split], temps[selected["temperature"]], selected["threshold"]),
                    "paired_temperature1": score([rows[split][i] for i in paired], [temps[1.][i] for i in paired], None) if paired else None}
            report["splits"][split] = output
        save(folder / "report.json", report)
        print(f"seed {seed} diagnostic saved", flush=True)
        del predictor, model
        torch.cuda.empty_cache()
