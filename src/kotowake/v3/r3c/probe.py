"""CPU-only linear probe; only the objective differs between U and W."""
from copy import deepcopy
import time

import torch
from torch import nn


def depth_loss(logits, labels, balanced):
    losses = nn.functional.cross_entropy(logits, labels, reduction="none")
    if not balanced:
        return losses.mean()
    if set(labels.tolist()) != {0, 1, 2, 3}:
        raise ValueError("balanced loss requires all four classes")
    return torch.stack([losses[labels == c].mean() for c in range(4)]).mean()


def fit(initial, features, labels, balanced):
    if features.device.type != "cpu" or labels.device.type != "cpu":
        raise ValueError("probe training must stay on CPU")
    if not torch.isfinite(features).all():
        raise ValueError("nonfinite features")
    head = deepcopy(initial).cpu().float()
    head.requires_grad_(True)
    optimizer = torch.optim.Adam(head.parameters(), lr=.01, weight_decay=0)
    history = []
    started = time.perf_counter()
    for step in range(500):
        if time.perf_counter() - started >= 60:
            raise RuntimeError("probe training time limit")
        optimizer.zero_grad(set_to_none=True)
        loss = depth_loss(head(features), labels, balanced)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite probe loss")
        loss.backward()
        if any(not torch.isfinite(p.grad).all() for p in head.parameters()):
            raise RuntimeError("nonfinite probe gradient")
        optimizer.step()
        if step % 50 == 0 or step == 499:
            history.append({"update": step+1, "pre_update_loss": float(loss.detach())})
    elapsed = time.perf_counter() - started
    if elapsed >= 60 or any(not torch.isfinite(p).all() for p in head.parameters()):
        raise RuntimeError("probe final resource/numerical failure")
    return head.eval(), {"seconds": elapsed, "updates": 500, "history": history}


def measure(logits, labels):
    if len(labels) == 0 or logits.shape != (len(labels), 4) or not torch.isfinite(logits).all():
        raise ValueError("invalid diagnostic logits")
    predicted = logits.argmax(-1)
    confusion = [[int(((labels == a) & (predicted == b)).sum()) for b in range(4)] for a in range(4)]
    counts = [sum(row) for row in confusion]
    recalls = [confusion[i][i] / n if n else None for i,n in enumerate(counts)]
    return {"rows": len(labels), "confusion": confusion, "recall": recalls,
            "macro_recall": sum(recalls)/4 if all(v is not None for v in recalls) else None,
            "accuracy": float((predicted == labels).float().mean()),
            "NLL": float(nn.functional.cross_entropy(logits, labels)),
            "predicted_class_count": len(set(predicted.tolist())),
            "predictions": predicted.tolist(), "probabilities": logits.softmax(-1).tolist()}
