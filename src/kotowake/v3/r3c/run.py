"""Frozen-text-feature extraction followed by a bounded CPU linear probe."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import resource
import time

import torch

from .probe import fit, measure
from ..r3b.auth import authenticate, MANIFEST, CHECKPOINTS
from ..learning.model import MeaningModel
from ..learning.runner import TextPredictor, save
from ..research_data.seal import write_new


def state_digest(model):
    digest = sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def memory_guard():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if peak > 8*1024**3:
        raise RuntimeError("host RAM limit")
    return peak


def extract(model, texts):
    """Input is only text; hook sees the original head input, never a target."""
    predictor = TextPredictor(model, "cuda")
    vectors, elapsed, peaks = [], [], []
    captured = []
    hook = model.hops.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach().cpu().clone()))
    cpu_head = torch.nn.Linear(128,4)
    cpu_head.load_state_dict({k:v.detach().cpu() for k,v in model.hops.state_dict().items()})
    try:
        for text in texts:
            captured.clear()
            raw = predictor(text)
            if not raw["complete"] or len(captured) != 1 or captured[0].shape != (1,128):
                raise RuntimeError("feature extraction incomplete; no row dropping")
            x = captured[0]
            if not torch.isfinite(x).all():
                raise RuntimeError("nonfinite feature")
            with torch.no_grad():
                predicted = int(cpu_head(x).argmax(-1))
            if predicted != max(range(4),key=raw["heads"]["hops"].__getitem__):
                raise RuntimeError("extracted-feature head argmax mismatch")
            vectors.append(x)
            elapsed.append(raw["seconds"])
            peaks.append(raw["peak_vram_reserved"])
            if peaks[-1] > 8*1024**3 or elapsed[-1] >= 30:
                raise RuntimeError("feature extraction resource limit")
            memory_guard()
    finally:
        hook.remove()
    return torch.cat(vectors).float(), {"rows": len(texts), "argmax_matches": len(texts),
        "seconds": sum(elapsed), "max_row_seconds": max(elapsed), "peak_vram_reserved": max(peaks)}


def archive(path, value):
    content = gzip.compress(json.dumps(value,sort_keys=True,allow_nan=False).encode(),mtime=0)
    write_new(path,content)
    return sha256(content).hexdigest()


def run(root):
    rows, _ = authenticate(root)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = root / "data/v3/r3c/run-1"
    if output.exists():
        raise ValueError("existing run: do not silently retry")
    paths = list((root / "src/kotowake/v3/r3c").glob("*.py")) + [root / "scripts/r3c_run.py", root / "docs/v3/tasks/R3-C-depth-probe.md"]
    settings = {"contract": "r3c-depth-probe.1", "manifest_sha256": MANIFEST,
        "checkpoint_sha256": CHECKPOINTS, "updates": 500, "learning_rate": .01,
        "source": {str(p.relative_to(root)):sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in paths},
        "row_ids": {s:[r["row_id"] for r in values] for s,values in rows.items()}}
    save(output / "settings.json",settings)
    train_labels = torch.tensor([r["query"]["hops"] for r in rows["train"]])
    if torch.bincount(train_labels,minlength=4).tolist() != [40,400,23,17]:
        raise ValueError("train depth count mismatch")
    records = []
    try:
        for seed in range(3):
            started = time.perf_counter()
            torch.manual_seed(seed)
            checkpoint = root / f"data/v3/r3/run-1/seed-{seed}/checkpoint.pt"
            if sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINTS[seed]:
                raise ValueError("checkpoint changed after authentication")
            model = MeaningModel()
            model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=False)["model"])
            model.requires_grad_(False).eval().cuda()
            before = state_digest(model)
            folder = output / f"seed-{seed}"
            x, cost = extract(model,[r["text"] for r in rows["train"]])
            print(f"seed {seed}: frozen train features extracted",flush=True)
            feature_sha = archive(folder / "train-features.json.gz",x.tolist())
            initial = torch.nn.Linear(128,4)
            initial.load_state_dict({k:v.detach().cpu() for k,v in model.hops.state_dict().items()})
            heads, training = {"original": initial}, {}
            for arm in ("U","W"):
                heads[arm], training[arm] = fit(initial,x,train_labels,arm=="W")
                memory_guard()
            # Freeze both final heads before any tuning-split forward/score.
            save(folder / "heads.json",{a:{k:v.detach().tolist() for k,v in h.state_dict().items()} for a,h in heads.items()})
            heads_sha = sha256((folder / "heads.json").read_bytes()).hexdigest()
            tune_x, tune_cost = extract(model,[r["text"] for r in rows["dev_tune"]])
            tune_sha = archive(folder / "tune-features.json.gz",tune_x.tolist())
            splits = {}
            with torch.no_grad():
                for split, features in (("train",x),("dev_tune",tune_x)):
                    labels = torch.tensor([r["query"]["hops"] for r in rows[split]])
                    splits[split] = {a:measure(h(features),labels) for a,h in heads.items()}
            after = state_digest(model)
            if before != after or sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINTS[seed]:
                raise RuntimeError("frozen model changed")
            result = {"seed":seed,"training":training,"splits":splits,
                "heads_sha256":heads_sha,
                "source_model_before":before,"source_model_after":after,
                "features_sha256":{"train":feature_sha,"dev_tune":tune_sha},
                "extraction":{"train":cost,"dev_tune":tune_cost},
                "peak_host_ram_bytes":memory_guard(),"seconds":time.perf_counter()-started}
            save(folder / "report.json",result)
            records.append(result)
            print(f"seed {seed}: depth probe saved",flush=True)
            del model
            torch.cuda.empty_cache()
        save(output / "summary.json",{"train_fit_gate":{a:all(all(r>=.9 for r in result["splits"]["train"][a]["recall"]) for result in records) for a in ("U","W")},
            "paired_macro_recall_difference":{s:[result["splits"][s]["W"]["macro_recall"]-result["splits"][s]["U"]["macro_recall"] for result in records] for s in ("train","dev_tune")},
            "scope":"frozen linear readability diagnostic, not answer capability"})
    except Exception as error:
        save(output / "failure.json",{"type":type(error).__name__,"message":str(error)})
        raise
