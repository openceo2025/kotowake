"""One fixed-budget train-fit comparison, then development-only measurement."""
from copy import deepcopy
from hashlib import sha256
import json
import resource
import time

import torch

from .data import prepare, payload, save, schedule
from .model import DepthModel, batch

CURVE = (0, 100, 250, 500, 1000, 2000)


def state_digest(state, encoder_only=False):
    h = sha256()
    for key, value in sorted(state.items()):
        if encoder_only and key.startswith("head."):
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
    labels = torch.tensor([r["depth"] for r in rows])
    predictions = logits.argmax(-1)
    confusion = torch.zeros((4, 4), dtype=torch.long)
    for y, p in zip(labels, predictions):
        confusion[y, p] += 1
    recalls = (confusion.diag() / confusion.sum(1)).tolist()
    groups = {}
    for r, correct in zip(rows, predictions.eq(labels).tolist()):
        groups.setdefault(r["family_id"], []).append(correct)
    return {"correct": int(predictions.eq(labels).sum()), "count": len(rows),
            "confusion": confusion.tolist(), "recall": recalls,
            "macro_recall": sum(recalls)/4,
            "quartets_correct": sum(all(v) for v in groups.values()), "families": len(groups),
            "nll": float(torch.nn.functional.cross_entropy(logits, labels)),
            "row_ids": [r["row_id"] for r in rows], "logits": logits.tolist(),
            "probabilities": logits.softmax(-1).tolist(), "predictions": predictions.tolist()}


@torch.no_grad()
def predict(model, texts, arm, start=None):
    """Text-only runtime path; targets are inaccessible here."""
    model.eval()
    outputs = []
    for i in range(0, len(texts), 8):
        outputs.append(model(*batch(texts[i:i+8], "cuda"), arm).cpu())
        guard(start)
    return torch.cat(outputs)


def train_one(initial, rows, batches, arm, folder):
    model = DepthModel().cuda()
    model.load_state_dict(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=.01)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    before = state_digest(model.state_dict())
    before_encoder = state_digest(model.state_dict(), True)
    curves = []
    for step in range(2001):
        if step in CURVE:
            measured = metrics(predict(model, [r["text"] for r in rows], arm, start), rows)
            curves.append({"step": step, **{k: v for k, v in measured.items()
                           if k not in ("row_ids", "logits", "probabilities", "predictions")}})
            save(folder / f"curve-{step}.json", curves[-1])
            print(f"{folder.name} {arm} step {step}: {measured['correct']}/{len(rows)}", flush=True)
        if step == 2000:
            break
        chosen = [rows[i] for i in batches[step]]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(*batch([r["text"] for r in chosen], "cuda"), arm)
        if not torch.isfinite(logits).all():
            raise RuntimeError("nonfinite training logits")
        y = torch.tensor([r["depth"] for r in chosen], device="cuda")
        loss = torch.nn.functional.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        guard(start)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise RuntimeError("nonfinite final state")
    after_encoder = state_digest(state, True)
    if before_encoder == after_encoder:
        raise RuntimeError("encoder was not updated")
    checkpoint = folder / "checkpoint.pt"
    with checkpoint.open("xb") as handle:
        torch.save(state, handle)
    ram, vram = guard(start)
    result = {"arm": arm, "updates": 2000, "initial_state": before,
              "final_state": state_digest(state), "encoder_before": before_encoder,
              "encoder_after": after_encoder, "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
              "batch_sha256": sha256(payload(batches)).hexdigest(), "curve": curves,
              "train": measured, "seconds": time.perf_counter()-start,
              "peak_host_ram_bytes": ram, "peak_vram_reserved_bytes": vram,
              "parameter_count": sum(p.numel() for p in model.parameters()),
              "last_preclip_gradient_norm": float(grad)}
    save(folder / "training.json", result)
    del model, optimizer
    torch.cuda.empty_cache()
    return result


def run(root):
    output = root / "data/v3/r3d/run-1"
    if output.exists():
        raise ValueError("existing run; no automatic retry")
    rows = prepare(root)  # authenticate before CUDA init
    paths = list((root / "src/kotowake/v3/r3d").glob("*.py"))
    paths += list((root / "scripts").glob("r3d_*.py"))
    paths += [root / "docs/v3/tasks/R3-D-local-reading.md"]
    paths += [root / p for p in ("src/kotowake/v3/research_data/generate.py",
                                "src/kotowake/v3/research_data/seal.py", "src/kotowake/v3/r3b/auth.py")]
    settings = {"contract": "r3d-local-reading.1", "seeds": [0, 1, 2], "arms": ["G", "Q"],
                "source": {p.relative_to(root).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths},
                "corpus_manifest_sha256": sha256((root / "data/v3/r3d/corpus-1/manifest.json").read_bytes()).hexdigest(),
                "torch": torch.__version__, "updates": 2000, "curve_steps": CURVE}
    save(output / "settings.json", settings)
    records = []
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required; no fallback")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        total_learning_seconds = 0.
        for seed in range(3):
            torch.manual_seed(seed)
            initial = deepcopy(DepthModel().state_dict())
            batches = schedule(seed)
            save(output / f"seed-{seed}/batches.json", batches)
            for arm in ("G", "Q"):
                torch.manual_seed(seed)
                folder = output / f"seed-{seed}/{arm}"
                folder.mkdir(parents=True)
                result = train_one(initial, rows["train"], batches, arm, folder)
                result["seed"] = seed
                total_learning_seconds += result["seconds"]
                if total_learning_seconds > 1800:
                    raise RuntimeError("1800-second total learning limit")
                records.append(result)
        # All final checkpoint identities are sealed before any dev_tune forward.
        save(output / "training-complete.json", {"checkpoints": [r["checkpoint_sha256"] for r in records],
                                                 "total_learning_seconds": total_learning_seconds})
        for result in records:
            folder = output / f"seed-{result['seed']}/{result['arm']}"
            checkpoint = folder / "checkpoint.pt"
            if sha256(checkpoint.read_bytes()).hexdigest() != result["checkpoint_sha256"]:
                raise RuntimeError("final checkpoint changed")
            model = DepthModel().cuda()
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            result["dev_tune"] = metrics(predict(model, [r["text"] for r in rows["dev_tune"]], result["arm"]), rows["dev_tune"])
            save(folder / "report.json", result)
            del model
            torch.cuda.empty_cache()
        save(output / "summary.json", {"train_fit_gate": {arm: all(r["train"]["correct"] == 68 for r in records if r["arm"] == arm) for arm in ("G", "Q")},
             "records": [{"seed": r["seed"], "arm": r["arm"], "train_correct": r["train"]["correct"],
                          "dev_tune_correct": r["dev_tune"]["correct"], "seconds": r["seconds"]} for r in records],
             "scope": "explicit depth reading, not new holdout or answer performance"})
    except Exception as error:
        save(output / "failure.json", {"type": type(error).__name__, "message": str(error)})
        raise
