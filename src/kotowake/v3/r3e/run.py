"""One pre-reviewed, fixed-budget local fact experiment. No automatic retries."""
from hashlib import sha256
import json
import resource
import time

import torch

from .data import candidates, payload, prepare, save, schedule
from .model import FactModel, batch
from .worlds import assemble, extract, score_world

CURVE = (0, 100, 250, 500, 1000, 2000)


def fingerprints(root):
    paths = sorted((root / "src/kotowake/v3/r3e").glob("*.py"))
    paths += sorted((root / "scripts").glob("r3e_*.py"))
    paths += [root / "docs/v3/tasks/R3-E-local-facts.md"]
    paths += [root / p for p in ("src/kotowake/v3/r3b/auth.py", "src/kotowake/v3/research_data/seal.py")]
    return {p.relative_to(root).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


def check_review(root):
    review = json.loads((root / "data/v3/r3e/review.json").read_bytes())
    if (review.get("status") != "APPROVED_TO_RUN" or not review.get("reviewer")
            or review.get("source") != fingerprints(root)
            or review.get("corpus_manifest_sha256") != sha256((root / "data/v3/r3e/corpus-1/manifest.json").read_bytes()).hexdigest()):
        raise ValueError("missing/stale independent review")
    return review


def state_digest(state, encoder_only=False):
    h = sha256()
    for key, value in sorted(state.items()):
        if encoder_only and not key.startswith(("tokens.", "positions.", "encoder.")):
            continue
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def guard(start=None):
    ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    vram = torch.cuda.max_memory_reserved()
    if ram > 8*1024**3 or vram > 8*1024**3:
        raise RuntimeError("8GiB memory limit")
    if start is not None and time.perf_counter() - start > 300:
        raise RuntimeError("300-second learning limit")
    return ram, vram


def metrics(logits, rows):
    if logits.shape != (len(rows), 4) or not torch.isfinite(logits).all():
        raise ValueError("invalid/nonfinite predictions")
    y = torch.tensor([r["gold_index"] for r in rows])
    p = logits.argmax(-1)
    groups = {}
    confusion = torch.zeros((4, 4), dtype=torch.long)
    for row, target, predicted in zip(rows, y.tolist(), p.tolist()):
        confusion[target, predicted] += 1
        groups.setdefault(row["group"], []).append(target == predicted)
    return {"count": len(rows), "correct": int((p == y).sum()),
            "predicate_correct": int((p // 2 == y // 2).sum()),
            "role_order_correct": int((p % 2 == y % 2).sum()),
            "groups_correct": sum(all(v) for v in groups.values()), "groups": len(groups),
            "oracle_reachable": sum(tuple(r["gold"]) in candidates(r["text"])[2] for r in rows),
            "ties": int((logits.eq(logits.max(-1, keepdim=True).values).sum(-1) > 1).sum()),
            "nll": float(torch.nn.functional.cross_entropy(logits, y)),
            "confusion": confusion.tolist(), "row_ids": [r["row_id"] for r in rows],
            "logits": logits.tolist(), "probabilities": logits.softmax(-1).tolist(), "predictions": p.tolist()}


@torch.no_grad()
def predict(model, texts, start=None):
    """The model cannot access targets, row IDs, source IDs or worlds."""
    model.eval()
    outputs = []
    for i in range(0, len(texts), 16):
        outputs.append(model(*batch(texts[i:i+16], "cuda")).cpu())
        guard(start)
    result = torch.cat(outputs)
    if not torch.isfinite(result).all():
        raise RuntimeError("nonfinite prediction")
    return result


def train_one(seed, rows, batches, folder):
    torch.manual_seed(seed)
    model = FactModel().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=.01)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    initial, before = state_digest(model.state_dict()), state_digest(model.state_dict(), True)
    curves = []
    for step in range(2001):
        if step in CURVE:
            measured = metrics(predict(model, [r["text"] for r in rows], start), rows)
            curve = {"step": step, **{k: v for k, v in measured.items()
                                     if k not in ("row_ids", "logits", "probabilities", "predictions")}}
            curves.append(curve)
            save(folder / f"curve-{step}.json", curve)
            print(f"seed {seed} step {step}: {measured['correct']}/{len(rows)}", flush=True)
        if step == 2000:
            break
        selected = [rows[i] for i in batches[step]]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(*batch([r["text"] for r in selected], "cuda"))
        if not torch.isfinite(logits).all():
            raise RuntimeError("nonfinite training logits")
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([r["gold_index"] for r in selected], device="cuda"))
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        guard(start)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise RuntimeError("nonfinite state")
    after = state_digest(state, True)
    if after == before:
        raise RuntimeError("encoder unchanged")
    checkpoint = folder / "checkpoint.pt"
    with checkpoint.open("xb") as handle:
        torch.save(state, handle)
    ram, vram = guard(start)
    result = {"seed": seed, "updates": 2000, "initial_state": initial, "final_state": state_digest(state),
              "encoder_before": before, "encoder_after": after, "train": measured, "curve": curves,
              "seconds": time.perf_counter()-start, "peak_host_ram_bytes": ram, "peak_vram_reserved_bytes": vram,
              "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
              "batch_sha256": sha256(payload(batches)).hexdigest(),
              "parameter_count": sum(p.numel() for p in model.parameters()), "last_preclip_gradient_norm": float(grad)}
    save(folder / "training.json", result)
    del model, optimizer
    torch.cuda.empty_cache()
    return result


def reconstruct(model, text):
    facts = extract(text)
    logits = predict(model, [f["text"] for f in facts])
    records = []
    for fact, scores in zip(facts, logits):
        choices = candidates(fact["text"])[2]
        index = int(scores.argmax())
        records.append({**fact, "candidates": [list(c) for c in choices], "logits": scores.tolist(),
                        "probabilities": scores.softmax(-1).tolist(), "prediction": index,
                        "tie": int(scores.eq(scores.max()).sum()) > 1, "fact": list(choices[index])})
    return {"facts": records, "world": assemble(records)}


def run(root):
    output = root / "data/v3/r3e/run-1"
    if output.exists():
        raise ValueError("existing run; no automatic retry")
    rows = prepare(root)
    review = check_review(root)
    from ..r3b.auth import authenticate
    original, _ = authenticate(root)
    documents = {split: [r for r in values if r["variant"] == "context_a"] for split, values in original.items()}
    if [len(documents[s]) for s in ("train", "dev_tune")] != [40, 8]:
        raise ValueError("unexpected context_a counts")
    save(output / "settings.json", {"contract": "r3e-local-facts.1", "source": fingerprints(root),
         "review_sha256": sha256(payload(review)).hexdigest(), "seeds": [0, 1, 2], "updates": 2000,
         "torch": torch.__version__, "curve_steps": CURVE,
         "corpus_manifest_sha256": review["corpus_manifest_sha256"]})
    records = []
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required; no fallback")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        total = 0.
        for seed in range(3):
            folder = output / f"seed-{seed}"
            batches = schedule(rows["train"], seed)
            save(folder / "batches.json", batches)
            result = train_one(seed, rows["train"], batches, folder)
            total += result["seconds"]
            if total > 900:
                raise RuntimeError("900-second learning limit")
            records.append(result)
        save(output / "training-complete.json", {"checkpoints": [r["checkpoint_sha256"] for r in records],
                                                 "total_learning_seconds": total})
        for result in records:
            folder = output / f"seed-{result['seed']}"
            checkpoint = folder / "checkpoint.pt"
            if sha256(checkpoint.read_bytes()).hexdigest() != result["checkpoint_sha256"]:
                raise ValueError("checkpoint changed")
            model = FactModel().cuda()
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            inference_start = time.perf_counter()
            dev_logits = predict(model, [r["text"] for r in rows["dev_tune"]])
            result["dev_prediction_seconds"] = time.perf_counter() - inference_start
            result["dev_tune"] = metrics(dev_logits, rows["dev_tune"])
            # Save every reconstructed world BEFORE giving any gold to scorer.
            inference_start = time.perf_counter()
            predictions = {split: [{"row_id": r["row_id"], **reconstruct(model, r["text"])} for r in docs]
                           for split, docs in documents.items()}
            result["world_reconstruction_seconds"] = time.perf_counter() - inference_start
            save(folder / "world-predictions.json", predictions)
            world_scores = {split: [{"row_id": r["row_id"], **score_world(p["world"], r["world"])}
                                    for r, p in zip(documents[split], values)] for split, values in predictions.items()}
            result["worlds"] = {split: {"count": len(values), **{key: sum(v[key] for v in values)
                                for key in ("names_exact", "edges_exact", "sources_exact", "document_exact")}}
                                for split, values in world_scores.items()}
            save(folder / "world-scores.json", world_scores)
            save(folder / "report.json", result)
            del model
            torch.cuda.empty_cache()
        save(output / "summary.json", {
            "train_gate": all(r["train"]["correct"] == 224 for r in records),
            "lexical_gate": all(r["dev_tune"]["correct"] == 224 for r in records),
            "world_gate": all(r["worlds"]["train"]["document_exact"] == 40 and r["worlds"]["dev_tune"]["document_exact"] == 8 for r in records),
            "records": [{"seed": r["seed"], "train_correct": r["train"]["correct"],
                         "dev_correct": r["dev_tune"]["correct"], "worlds": r["worlds"], "seconds": r["seconds"]} for r in records],
            "scope": "restricted positive local facts; no answer integration or fresh holdout"})
    except Exception as error:
        save(output / "failure.json", {"type": type(error).__name__, "message": str(error)})
        raise
