"""Fixed-budget matched RAW/OPAQUE R3-F experiment; no automatic retries."""
from hashlib import sha256
import json
import math
from pathlib import Path
import resource
import time

from .auth import (E_HASHES, R2_MANIFEST_SHA256, authenticate_inputs, file_sha, payload,
                  source_fingerprints, verify_run_review)
from .data import save
from .input import CANDIDATE_KEYS, encode, restore, tensors


SEEDS = (0, 1, 2)
UPDATES = 2000
CURVE = (0, 100, 250, 500, 1000, 2000)
LIMIT = 300.0
MEMORY_LIMIT = 8 * 1024**3


def _memory(torch) -> tuple[int, int, int]:
    ram = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    allocated = int(torch.cuda.max_memory_allocated())
    reserved = int(torch.cuda.max_memory_reserved())
    return ram, allocated, reserved


def _guard(torch, start: float | None = None) -> tuple[int, int, int]:
    ram, allocated, reserved = _memory(torch)
    if ram > MEMORY_LIMIT or reserved > MEMORY_LIMIT:
        raise RuntimeError("8GiB process-RAM or CUDA-reserved-memory limit exceeded")
    if start is not None and time.perf_counter() - start > LIMIT:
        raise RuntimeError("300-second per-seed/per-arm limit exceeded")
    return ram, allocated, reserved


def _require_checkpoint_set(output: Path) -> dict[str, dict[str, str]]:
    """Require all six immutable checkpoints before any held-out inference."""
    digests = {arm: {} for arm in ("raw", "opaque")}
    for arm in ("raw", "opaque"):
        for seed in SEEDS:
            path = output / arm / f"seed-{seed}/checkpoint.pt"
            if not path.is_file():
                raise ValueError(f"missing checkpoint before evaluation: {arm}/seed-{seed}")
            digests[arm][str(seed)] = file_sha(path)
    return digests


def _state_digest(state) -> str:
    digest = sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _prediction(model, texts: list[str], *, opaque: bool, torch, start: float | None = None):
    import torch.nn.functional as functional

    model.eval()
    outputs = []
    with torch.no_grad():
        for start_index in range(0, len(texts), 16):
            encoded = [encode(text, opaque=opaque) for text in texts[start_index:start_index + 16]]
            outputs.append(model(*tensors(encoded, "cuda")).detach().cpu())
            _guard(torch, start)
    if not outputs:
        raise ValueError("empty prediction request")
    logits = torch.cat(outputs)
    if not torch.isfinite(logits).all():
        raise RuntimeError("nonfinite logits")
    return logits


def _measure_train(torch, model, rows: list[dict], *, opaque: bool, start: float) -> dict:
    logits = _prediction(model, [row["text"] for row in rows], opaque=opaque, torch=torch, start=start)
    targets = torch.tensor([row["gold_index"] for row in rows], dtype=torch.long)
    predictions = logits.argmax(-1)
    ties = logits.eq(logits.max(-1, keepdim=True).values).sum(-1) > 1
    correct = predictions.eq(targets) & ~ties
    return {
        "count": len(rows),
        "unique_correct": int(correct.sum()),
        "unique_accuracy": float(correct.sum()) / len(rows),
        "ties": int(ties.sum()),
        "predicate_correct": int(((predictions // 2) == (targets // 2)).sum()),
        "occurrence_role_correct": int(((predictions % 2) == (targets % 2)).sum()),
        "nll": float(torch.nn.functional.cross_entropy(logits, targets)),
    }


def _train_one(torch, model_type, arm: str, seed: int, train_rows: list[dict], batches: list,
               expected_report: dict, output: Path, expected_initial: str | None):
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = model_type().cuda()
    initial = _state_digest(model.state_dict())
    if initial != expected_report.get("initial_state"):
        raise ValueError(f"seed-{seed} initial state differs from authenticated R3-E")
    if expected_initial is not None and initial != expected_initial:
        raise ValueError(f"seed-{seed} RAW/OPAQUE initial states differ")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9, .999),
                                  eps=1e-8, weight_decay=.01)
    curves = []
    last_gradient_norm = None
    final_measurement = None
    for step in range(UPDATES + 1):
        if step in CURVE:
            final_measurement = _measure_train(torch, model, train_rows, opaque=arm == "opaque", start=started)
            curves.append({"step": step, **final_measurement})
            save(output / f"curve-{step}.json", curves[-1])
            print(f"{arm} seed {seed} step {step}: {final_measurement['unique_correct']}/{len(train_rows)}; ties={final_measurement['ties']}", flush=True)
        if step == UPDATES:
            break
        indices = batches[step]
        selected = [train_rows[index] for index in indices]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        encoded = [encode(row["text"], opaque=arm == "opaque") for row in selected]
        logits = model(*tensors(encoded, "cuda"))
        if not torch.isfinite(logits).all():
            raise RuntimeError("nonfinite training logits")
        target = torch.tensor([row["gold_index"] for row in selected], dtype=torch.long, device="cuda")
        loss = torch.nn.functional.cross_entropy(logits, target)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training loss")
        loss.backward()
        last_gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        _guard(torch, started)

    final_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if any(not torch.isfinite(value).all() for value in final_state.values()):
        raise RuntimeError("nonfinite final state")
    checkpoint = output / "checkpoint.pt"
    with checkpoint.open("xb") as handle:
        torch.save(final_state, handle)
    report = {
        "arm": arm,
        "seed": seed,
        "updates": UPDATES,
        "initial_state_sha256": initial,
        "final_state_sha256": _state_digest(final_state),
        "train_curve": curves,
        "final_train": final_measurement,
        "last_preclip_gradient_norm": float(last_gradient_norm),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_sha256": file_sha(checkpoint),
        "batch_sha256": sha256(payload(batches)).hexdigest(),
    }
    save(output / "training.json", report)
    elapsed = time.perf_counter() - started
    ram, allocated, reserved = _guard(torch, started)
    model.cpu()
    del model, optimizer
    torch.cuda.empty_cache()
    return {**report, "seconds_including_checkpoint_and_report": elapsed,
            "peak_process_rss_bytes": ram, "peak_cuda_allocated_bytes": allocated,
            "peak_cuda_reserved_bytes": reserved}


def _records(model, rows: list[dict], *, arm: str, torch, start: float) -> list[dict]:
    logits = _prediction(model, [row["text"] for row in rows], opaque=arm == "opaque", torch=torch, start=start)
    result = []
    for row, score in zip(rows, logits):
        encoded = encode(row["text"], opaque=arm == "opaque")
        values = score.tolist()
        probabilities = score.softmax(-1).tolist()
        best = int(score.argmax())
        tie = int(score.eq(score.max()).sum()) > 1
        candidate_probs = {"|".join(map(str, key)): float(value)
                           for key, value in zip(CANDIDATE_KEYS, probabilities)}
        result.append({
            "row_id": row["row_id"],
            "source_row_id": row.get("source_row_id", row["row_id"]),
            "text": row["text"],
            "model_text": encoded.model_text,
            "candidate_keys": [list(key) for key in CANDIDATE_KEYS],
            "logits": values,
            "probabilities": probabilities,
            "probability_by_key": candidate_probs,
            "prediction_index": best,
            "prediction_key": list(CANDIDATE_KEYS[best]),
            "unique_top1": not tie,
            "prediction": list(restore(CANDIDATE_KEYS[best], encoded)),
            "fact": list(restore(CANDIDATE_KEYS[best], encoded)),
        })
    return result


def _score_saved(path: Path, rows: list[dict]) -> dict:
    """Read saved predictions first; only now consult the gold labels."""
    records = json.loads(path.read_bytes())
    if [record["row_id"] for record in records] != [row["row_id"] for row in rows]:
        raise ValueError("prediction rows differ from the pinned evaluation order")
    if any(record.get("candidate_keys") != [list(key) for key in CANDIDATE_KEYS]
           for record in records):
        raise ValueError("saved prediction candidate order mismatch")
    matrix = [[0] * 4 for _ in range(4)]
    unique_correct = predicate_correct = role_correct = ties = 0
    nll_total = 0.0
    for record, row in zip(records, rows):
        target = row["gold_index"]
        logits = record["logits"]
        if (len(logits) != len(CANDIDATE_KEYS)
                or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                       or not math.isfinite(value) for value in logits)):
            raise ValueError("malformed saved logits")
        best_value = max(logits)
        winners = [index for index, value in enumerate(logits) if value == best_value]
        prediction = winners[0]
        if (record.get("prediction_index") != prediction
                or record.get("prediction_key") != list(CANDIDATE_KEYS[prediction])
                or record.get("unique_top1") != (len(winners) == 1)):
            raise ValueError("saved prediction summary does not match its logits")
        if not 0 <= target < len(CANDIDATE_KEYS):
            raise ValueError("gold candidate index is outside the fixed candidate set")
        matrix[target][prediction] += 1
        if len(winners) > 1:
            ties += 1
        else:
            unique_correct += int(prediction == target)
        predicate_correct += int(prediction // 2 == target // 2)
        role_correct += int(prediction % 2 == target % 2)
        maximum = max(logits)
        log_sum_exp = maximum + __import__("math").log(sum(__import__("math").exp(value - maximum) for value in logits))
        nll_total += log_sum_exp - logits[target]
    count = len(rows)
    return {
        "count": count,
        "unique_correct": unique_correct,
        "unique_correct_over_all": unique_correct / count if count else 0.0,
        "unique_accuracy": unique_correct / (count - ties) if count > ties else None,
        "ties": ties,
        "predicate_correct_diagnostic": predicate_correct,
        "occurrence_role_correct_diagnostic": role_correct,
        "nll": nll_total / count if count else None,
        "confusion_argmax_tie_first_diagnostic": matrix,
        "prediction_sha256": file_sha(path),
    }


def _invariance(dev_path: Path, intervention_path: Path, rows: list[dict], interventions: list[dict]) -> dict:
    dev = {record["row_id"]: record for record in json.loads(dev_path.read_bytes())}
    variants = json.loads(intervention_path.read_bytes())
    if len(variants) != len(interventions):
        raise ValueError("intervention prediction count mismatch")
    max_difference = 0.0
    top1_changes = 0
    for record, row in zip(variants, interventions):
        base = dev.get(row["source_row_id"])
        if base is None:
            raise ValueError("intervention has no pinned dev parent")
        base_probs = base["probability_by_key"]
        changed_probs = record["probability_by_key"]
        if set(base_probs) != set(changed_probs):
            raise ValueError("candidate keys differ across a renaming")
        max_difference = max(max_difference,
                             *(abs(base_probs[key] - changed_probs[key]) for key in base_probs))
        if base["prediction_key"] != record["prediction_key"]:
            top1_changes += 1
    return {"pairs": len(variants), "max_absolute_probability_difference": max_difference,
            "top1_changes": top1_changes}


def _paired(raw_path: Path, opaque_path: Path, rows: list[dict]) -> dict:
    raw = json.loads(raw_path.read_bytes())
    opaque = json.loads(opaque_path.read_bytes())
    if [r["row_id"] for r in raw] != [r["row_id"] for r in opaque]:
        raise ValueError("paired arms have different row order")
    if [r["row_id"] for r in raw] != [row["row_id"] for row in rows]:
        raise ValueError("paired predictions differ from the pinned row order")
    fixes = breaks = both_correct = both_wrong = 0
    raw_tie = opaque_tie = both_tie = 0
    paired = 0
    for left, right, row in zip(raw, opaque, rows):
        if not left["unique_top1"] and not right["unique_top1"]:
            both_tie += 1
            continue
        if not left["unique_top1"]:
            raw_tie += 1
            continue
        if not right["unique_top1"]:
            opaque_tie += 1
            continue
        paired += 1
        left_ok = left["prediction_key"] == row["gold_key"]
        right_ok = right["prediction_key"] == row["gold_key"]
        fixes += int(not left_ok and right_ok)
        breaks += int(left_ok and not right_ok)
        both_correct += int(left_ok and right_ok)
        both_wrong += int(not left_ok and not right_ok)
    return {"paired_unique_count": paired, "fix": fixes, "break": breaks,
            "both_correct": both_correct, "both_wrong": both_wrong,
            "raw_tie_only": raw_tie, "opaque_tie_only": opaque_tie, "both_tie": both_tie}


def _reconstruct(model, doc: dict, *, arm: str, torch, start: float) -> dict:
    from ..r3e.worlds import assemble, extract

    facts = extract(doc["text"])
    model_rows = [{**fact, "row_id": f"{doc['row_id']}:{fact['source']}",
                   "source_row_id": doc["row_id"]} for fact in facts]
    outputs = _records(model, model_rows, arm=arm, torch=torch, start=start)
    for prediction, fact in zip(outputs, facts):
        prediction["source"] = fact["source"]
    world = assemble(outputs)
    return {"row_id": doc["row_id"], "facts": outputs, "world": world}


def _score_worlds(prediction_path: Path, documents: list[dict]) -> dict:
    from ..r3e.worlds import score_world

    predictions = json.loads(prediction_path.read_bytes())
    if [row["row_id"] for row in predictions] != [row["row_id"] for row in documents]:
        raise ValueError("document prediction order mismatch")
    scored = []
    for prediction, document in zip(predictions, documents):
        result = score_world(prediction["world"], document["gold_world"])
        ties = sum(not fact["unique_top1"] for fact in prediction["facts"])
        scored.append({"row_id": document["row_id"], **result,
                       "fact_count": len(prediction["facts"]), "fact_ties": ties,
                       "all_facts_unique": ties == 0})
    return {"count": len(scored),
            **{key: sum(bool(row[key]) for row in scored)
               for key in ("names_exact", "edges_exact", "sources_exact", "document_exact")},
            "fact_count": sum(row["fact_count"] for row in scored),
            "fact_ties": sum(row["fact_ties"] for row in scored),
            "all_facts_unique": all(row["all_facts_unique"] for row in scored),
            "rows": scored}


def _opaque_gates(evaluation: dict, invariance: dict) -> dict[str, dict[str, bool]]:
    """Acceptance gates cover final-checkpoint evaluation artifacts only."""
    gates = {}
    for seed, result in evaluation.items():
        worlds = result["worlds"]
        gates[str(seed)] = {
            "train": result["train"]["unique_correct"] == 224 and result["train"]["ties"] == 0,
            "dev_tune": result["dev_tune"]["unique_correct"] == 224
                and result["dev_tune"]["ties"] == 0,
            "interventions": result["interventions"]["unique_correct"] == 1792
                and result["interventions"]["ties"] == 0,
            "worlds": worlds["train"]["document_exact"] == 40
                and worlds["dev_tune"]["document_exact"] == 8
                and worlds["train"]["fact_ties"] == 0
                and worlds["dev_tune"]["fact_ties"] == 0,
            "invariance": invariance[str(seed)]["max_absolute_probability_difference"] <= 1e-6,
            "unique_top1": all(result[name]["ties"] == 0
                               for name in ("train", "dev_tune", "interventions"))
                and worlds["train"]["fact_ties"] == 0
                and worlds["dev_tune"]["fact_ties"] == 0,
        }
    return gates


def _verify_corpus(root: Path, *, corpus_name: str = "corpus-1", run_name: str = "run-1",
                   contract: str = "r3f-opaque-identifiers.2", review_name: str = "review.json",
                   source: dict[str, str] | None = None) -> tuple[dict, dict]:
    directory = root / "data/v3/r3f" / corpus_name
    manifest_path = directory / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("contract") != contract:
        raise ValueError("wrong R3-F corpus contract")
    expected_identity = "r3f-technical-remeasurement-1" if contract == "r3f-opaque-identifiers.3" else None
    if manifest.get("run_identity") != expected_identity:
        raise ValueError("wrong R3-F corpus run identity")
    for filename, commitment in manifest["files"].items():
        path = directory / filename
        raw = path.read_bytes()
        if file_sha(path) != commitment.get("sha256") or len(raw) != commitment.get("bytes"):
            raise ValueError(f"R3-F corpus integrity mismatch: {filename}")
    review = verify_run_review(
        root,
        sha256(manifest_bytes).hexdigest(),
        review_name=review_name,
        source=source,
        contract=contract,
        corpus_name=corpus_name,
        run_name=run_name,
    )
    loaded = {name: json.loads((directory / name).read_bytes()) for name in manifest["files"]}
    return manifest, {**loaded, "review": review, "manifest_sha256": sha256(manifest_bytes).hexdigest()}


def run(root: Path, *, corpus_name: str = "corpus-1", run_name: str = "run-1",
        contract: str = "r3f-opaque-identifiers.2", review_name: str = "review.json",
        preregistration_doc: str | None = None) -> dict:
    root = Path(root)
    identities = {
        ("corpus-1", "run-1", "r3f-opaque-identifiers.2", "review.json", None),
        ("corpus-2", "run-2", "r3f-opaque-identifiers.3", "review-v3.json",
         "docs/v3/tasks/R3-F-v3-preregistered-remeasurement.md"),
    }
    if (corpus_name, run_name, contract, review_name, preregistration_doc) not in identities:
        raise ValueError("unsupported R3-F execution identity")
    output = root / "data/v3/r3f" / run_name
    if output.exists():
        raise ValueError(f"R3-F {run_name} already exists; no resume or automatic retry")

    # Authenticate all data, code review, and corpus hashes before importing torch.
    inputs = authenticate_inputs(root)
    source = source_fingerprints(root, preregistration_doc=preregistration_doc)
    manifest, corpus = _verify_corpus(
        root,
        corpus_name=corpus_name,
        run_name=run_name,
        contract=contract,
        review_name=review_name,
        source=source,
    )
    if manifest.get("r2_manifest_sha256") != R2_MANIFEST_SHA256:
        raise ValueError("R3-F corpus references the wrong R2 manifest")
    from .input import CANDIDATE_KEYS
    from ..r3e.data import payload as e_payload, schedule
    e_rows = inputs["e"]["rows"]
    reports = inputs["e"]["reports"]
    train_rows = corpus["train.json"]
    dev_rows = corpus["dev_tune.json"]
    interventions = corpus["interventions.json"]
    documents = corpus["documents.json"]
    if [len(train_rows), len(dev_rows), len(interventions)] != [224, 224, 1792]:
        raise ValueError("R3-F corpus counts do not match the reviewed contract")

    import torch
    if torch.__version__ != "2.7.1+cu118" or not torch.cuda.is_available():
        raise RuntimeError("pinned CUDA PyTorch environment required; no fallback")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from ..r3e.model import FactModel

    output.mkdir(parents=True, exist_ok=False)
    started_all = time.perf_counter()
    try:
        settings = {
            "contract": contract,
            "corpus_name": corpus_name,
            "run_name": run_name,
            "source": source,
            "review_sha256": file_sha(root / "data/v3/r3f" / review_name),
            "corpus_manifest_sha256": corpus["manifest_sha256"],
            "r2_manifest_sha256": R2_MANIFEST_SHA256,
            "e_pinned_files": len(E_HASHES),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "seeds": list(SEEDS), "updates": UPDATES,
            "curve_steps": list(CURVE), "arms": ["raw", "opaque"],
            "batch_size": 16, "memory_limit_bytes": MEMORY_LIMIT,
        }
        save(output / "settings.json", settings)
        schedules = {}
        for seed in SEEDS:
            batches = schedule(e_rows["train"], seed)
            batch_sha = sha256(e_payload(batches)).hexdigest()
            if batch_sha != reports[seed]["batch_sha256"]:
                raise ValueError(f"seed-{seed} R3-E batch schedule changed")
            schedules[seed] = batches
            save(output / f"batches-seed-{seed}.json", batches)

        training_reports = {"raw": {}, "opaque": {}}
        initial_by_seed = {}
        training_seconds = 0.0
        for arm in ("raw", "opaque"):
            for seed in SEEDS:
                folder = output / arm / f"seed-{seed}"
                folder.mkdir(parents=True, exist_ok=False)
                record = _train_one(
                    torch, FactModel, arm, seed, train_rows, schedules[seed],
                    reports[seed], folder, initial_by_seed.get(seed))
                initial_by_seed.setdefault(seed, record["initial_state_sha256"])
                if record["batch_sha256"] != reports[seed]["batch_sha256"]:
                    raise ValueError("training batch fingerprint mismatch")
                training_reports[arm][seed] = record
                training_seconds += record["seconds_including_checkpoint_and_report"]
                save(folder / "timing.json", record)
                if training_seconds > 1800:
                    raise RuntimeError("1800-second aggregate training limit exceeded")

        # No dev, intervention, or document prediction occurs until all six checkpoints exist.
        checkpoint_digests = _require_checkpoint_set(output)
        save(output / "training-complete.json", {
            "all_six_checkpoints_saved": True,
            "checkpoint_sha256": checkpoint_digests,
            "training_seconds_sum": training_seconds,
            "initial_state_sha256_by_seed": {str(key): value for key, value in initial_by_seed.items()},
        })

        evaluation = {"raw": {}, "opaque": {}}
        arm_seconds = {}
        ram_peaks = []
        vram_peaks = {}
        evaluation_started = time.perf_counter()
        invariance = {}
        raw_intervention = {}
        for arm in ("raw", "opaque"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            arm_start = time.perf_counter()
            for seed in SEEDS:
                folder = output / arm / f"seed-{seed}"
                checkpoint = folder / "checkpoint.pt"
                if file_sha(checkpoint) != checkpoint_digests[arm][str(seed)]:
                    raise ValueError("checkpoint changed before inference")
                model = FactModel().cuda()
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model.load_state_dict(state)
                del state
                datasets = {
                    "train": train_rows,
                    "dev_tune": dev_rows,
                    "interventions": interventions,
                }
                arm_results = {}
                for name, rows in datasets.items():
                    predicted = _records(model, rows, arm=arm, torch=torch, start=arm_start)
                    pred_path = folder / f"predictions-{name}.json"
                    save(pred_path, predicted)
                    arm_results[name] = _score_saved(pred_path, rows)
                world_predictions = {
                    split: [_reconstruct(model, document, arm=arm, torch=torch, start=arm_start)
                            for document in documents[split]]
                    for split in ("train", "dev_tune")
                }
                world_path = folder / "world-predictions.json"
                save(world_path, world_predictions)
                arm_results["worlds"] = {
                    split: _score_worlds(_saved_world_split(world_path, split, folder), documents[split])
                    for split in ("train", "dev_tune")
                }
                save(folder / "evaluation.json", arm_results)
                evaluation[arm][seed] = arm_results
                model.cpu()
                del model
                torch.cuda.empty_cache()
                _guard(torch, arm_start)
            arm_invariance = {str(seed): _invariance(
                output / arm / f"seed-{seed}/predictions-dev_tune.json",
                output / arm / f"seed-{seed}/predictions-interventions.json",
                dev_rows, interventions) for seed in SEEDS}
            if arm == "opaque":
                invariance = arm_invariance
            else:
                raw_intervention = arm_invariance
            # Save all per-arm predictions, restoration/gold scores, and invariance
            # diagnostics before stopping this arm's 300-second clock.
            save(output / f"{arm}-evaluation-summary.json", {
                "arm": arm,
                "evaluation_by_seed": evaluation[arm],
                "renaming_invariance_by_seed": arm_invariance,
                "acceptance_scope": "final-checkpoint evaluation only; training curves are diagnostic",
            })
            ram, allocated, reserved = _guard(torch, arm_start)
            elapsed = time.perf_counter() - arm_start
            if elapsed > LIMIT:
                raise RuntimeError(f"{arm} inference/scoring/report exceeded 300 seconds")
            arm_seconds[arm] = elapsed
            ram_peaks.append(ram)
            vram_peaks[arm] = {"allocated_bytes": allocated, "reserved_bytes": reserved}
            torch.cuda.empty_cache()

        paired = {}
        for name, rows in (("train", train_rows), ("dev_tune", dev_rows), ("interventions", interventions)):
            paired[name] = {str(seed): _paired(
                output / "raw" / f"seed-{seed}/predictions-{name}.json",
                output / "opaque" / f"seed-{seed}/predictions-{name}.json", rows) for seed in SEEDS}

        opaque_gates = _opaque_gates(evaluation["opaque"], invariance)
        opaque_accepted = all(all(values.values()) for values in opaque_gates.values())
        final = {
            "contract": contract,
            "source": source,
            "opaque_gate_by_seed": opaque_gates,
            "opaque_local_reader_accepted": opaque_accepted,
            "opaque_renaming_invariance": invariance,
            "raw_renaming_diagnostic": raw_intervention,
            "paired_fact_changes": paired,
            "evaluation": evaluation,
            "training_seconds_sum": training_seconds,
            "inference_seconds_by_arm": arm_seconds,
            "shared_paired_scoring_scope": "included in 600-second aggregate evaluation limit",
            "evaluation_elapsed_seconds_before_final_summary_write": time.perf_counter() - evaluation_started,
            "peak_process_rss_bytes": max(ram_peaks, default=0),
            "peak_cuda_by_arm": vram_peaks,
            "interpretation_limit": "fixed synthetic skeletons and authorized R2 train/dev_tune only; not general Japanese performance",
        }
        save(output / "summary.json", final)
        evaluation_elapsed = time.perf_counter() - evaluation_started
        if evaluation_elapsed > 2 * LIMIT:
            raise RuntimeError("aggregate inference/scoring/report exceeded 600 seconds")
        return {**final, "evaluation_total_seconds_including_summary_save": evaluation_elapsed}
    except Exception as error:
        failure_path = output / "failure.json"
        if not failure_path.exists():
            save(failure_path, {"type": type(error).__name__, "message": str(error),
                                "elapsed_seconds": time.perf_counter() - started_all})
        raise


def _saved_world_split(world_path: Path, split: str, folder: Path) -> Path:
    """Persist one split as a separate prediction artifact before gold scoring."""
    value = json.loads(world_path.read_bytes())
    if split not in value:
        raise ValueError("world predictions missing requested split")
    path = folder / f"world-predictions-{split}.json"
    save(path, value[split])
    return path


def run_v3(root: Path) -> dict:
    """Run the separately reviewed technical remeasurement exactly once."""
    return run(
        root,
        corpus_name="corpus-2",
        run_name="run-2",
        contract="r3f-opaque-identifiers.3",
        review_name="review-v3.json",
        preregistration_doc="docs/v3/tasks/R3-F-v3-preregistered-remeasurement.md",
    )
