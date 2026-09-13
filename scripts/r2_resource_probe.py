"""Synthetic encoder resource probe only; no corpus or trained artifact."""
import json
import time
from pathlib import Path
from hashlib import sha256
from kotowake.v3.research_data.experiment import SPEC


def main():
    import torch
    from torch import nn
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA preflight required; do not silently change experiment")
    torch.manual_seed(0)
    device = torch.device("cuda")
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = nn.Embedding(259, 128)
            self.position = nn.Embedding(2048, 128)
            self.layers = nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 4, 256, .1, batch_first=True), 2)
            self.head = nn.Linear(128, 8)

        def forward(self, x):
            return self.head(self.layers(self.tokens(x) + self.position(torch.arange(x.shape[1], device=x.device))).mean(1))
    model = Encoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
    x = torch.randint(0, 256, (8, 2048), device=device)
    y = torch.arange(8, device=device)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
    torch.cuda.synchronize()
    report = {"schema": "r2-resource-probe.1", "torch": torch.__version__,
              "device": torch.cuda.get_device_name(), "updates": 3, "synthetic_only": True,
              "parameters_with_probe_head": sum(p.numel() for p in model.parameters()),
              "batch": 8, "input_bytes": 2048, "seconds": time.perf_counter() - started,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    report["spec_sha256"] = sha256(json.dumps(SPEC, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    report["probe_script_lf_sha256"] = sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if report["peak_reserved_bytes"] > 8 * 1024**3:
        raise RuntimeError("8 GiB experiment envelope exceeded")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
