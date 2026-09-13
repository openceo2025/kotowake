"""Shared byte encoder and six supervised heads under the sealed R2 budget."""
import torch
from torch import nn
from .text import TextInput
from ..research_data.experiment import SPEC


def batch_inputs(items: list[TextInput], device):
    length = max(len(item.tokens) for item in items)
    tokens = torch.full((len(items), length), 256, dtype=torch.long, device=device)
    pools = torch.zeros((len(items), 8, length), device=device)
    for i, item in enumerate(items):
        tokens[i, :len(item.tokens)] = torch.tensor(item.tokens, device=device)
        for j, positions in enumerate(item.positions):
            pools[i, j, list(positions)] = 1 / len(positions)
    return tokens, pools


def mlp(width):
    return nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))


class MeaningModel(nn.Module):
    def __init__(self):
        super().__init__()
        spec = SPEC["encoder"]
        self.tokens = nn.Embedding(spec["vocab"], 128, padding_idx=256)
        self.positions = nn.Embedding(2048, 128)
        layer = nn.TransformerEncoderLayer(128, 4, 256, .1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.name = mlp(384)
        self.edge = mlp(384)
        self.anchor = mlp(256)
        self.focus = mlp(256)
        self.no_focus = mlp(128)
        self.hops = nn.Linear(128, 4)
        self.direct = mlp(256)

    def forward(self, tokens, pools):
        mask = tokens.eq(256)
        x = self.tokens(tokens) + self.positions(torch.arange(tokens.shape[1], device=tokens.device))
        x = self.encoder(x, src_key_padding_mask=mask)
        global_x = (x * (~mask).unsqueeze(-1)).sum(1) / (~mask).sum(1, keepdim=True)
        values = pools @ x
        entities, names = values[:, :6], values[:, 6:]
        batch = tokens.shape[0]
        def pairs(left, right):
            a, b = left.shape[1], right.shape[1]
            return torch.cat((left[:, :, None].expand(-1, -1, b, -1),
                              right[:, None].expand(-1, a, -1, -1),
                              global_x[:, None, None].expand(-1, a, b, -1)), -1)
        entity_context = torch.cat((entities, global_x[:, None].expand(batch, 6, -1)), -1)
        return {
            "name": self.name(pairs(entities, names)).squeeze(-1),
            "edge": self.edge(pairs(entities, entities)).squeeze(-1),
            "anchor": self.anchor(entity_context).squeeze(-1),
            "focus": torch.cat((self.no_focus(global_x), self.focus(entity_context).squeeze(-1)), -1),
            "hops": self.hops(global_x),
            "direct": self.direct(torch.cat((names, global_x[:, None].expand(batch, 2, -1)), -1)).squeeze(-1),
        }


def training_target(row, item: TextInput):
    """Training/scoring only. Never called by the text-only predictor."""
    entities = row["world"]["entities"]
    index = {e["id"]: item.labels.index(e["label"]) for e in entities}
    assignments = [0] * 6
    for e in entities:
        assignments[index[e["id"]]] = item.names.index(e["name"])
    edges = [[0.] * 6 for _ in range(6)]
    for owner, owned in row["world"]["edges"]:
        edges[index[owner]][index[owned]] = 1.
    query = row["query"]
    probabilities = [0., 0.]
    for name, (num, den) in zip(row["gold"]["names"], row["gold"]["probabilities"]):
        probabilities[item.names.index(name)] = num / den
    return {"name": assignments, "edge": edges, "anchor": index[query["anchor"]],
            "focus": 0 if query.get("focus") is None else 1 + index[query["focus"]],
            "hops": query["hops"], "direct": probabilities}


def objective(heads, targets):
    device = heads["name"].device
    target = {key: torch.tensor([t[key] for t in targets], device=device)
              for key in targets[0]}
    off_diagonal = ~torch.eye(6, dtype=torch.bool, device=device)
    losses = [nn.functional.cross_entropy(heads["name"].reshape(-1, 2), target["name"].reshape(-1)),
              nn.functional.binary_cross_entropy_with_logits(heads["edge"][:, off_diagonal], target["edge"][:, off_diagonal])]
    losses += [nn.functional.cross_entropy(heads[key], target[key]) for key in ("anchor", "focus", "hops")]
    losses.append(-(target["direct"] * heads["direct"].log_softmax(-1)).sum(-1).mean())
    return torch.stack(losses).mean()
