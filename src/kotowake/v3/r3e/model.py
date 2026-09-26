"""Text-only encoder with shared typed candidate scorer."""
import torch
from torch import nn
from .data import candidates


def batch(texts, device):
    encoded = [candidates(t) for t in texts]
    length = max(len(v[0]) for v in encoded)
    tokens = torch.full((len(texts), length), 256, dtype=torch.long, device=device)
    whole = torch.zeros((len(texts), length), dtype=torch.bool, device=device)
    quotes = torch.zeros((len(texts), 2, length), dtype=torch.bool, device=device)
    for i, (values, spans, _) in enumerate(encoded):
        tokens[i, :len(values)] = torch.tensor(values, device=device)
        whole[i, 1:len(values)-1] = True
        for j, (start, stop) in enumerate(spans):
            quotes[i, j, start:stop] = True
    return tokens, whole, quotes


class FactModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(259, 128, padding_idx=256)
        self.positions = nn.Embedding(2048, 128)
        layer = nn.TransformerEncoderLayer(128, 4, 256, dropout=0., batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.predicates = nn.Embedding(2, 16)
        self.scorer = nn.Sequential(nn.Linear(400, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, tokens, whole, quotes):
        if (whole.sum(-1) == 0).any() or (quotes.sum(-1) == 0).any():
            raise ValueError("empty span")
        x = self.tokens(tokens) + self.positions(torch.arange(tokens.shape[1], device=tokens.device))
        x = self.encoder(x, src_key_padding_mask=tokens.eq(256))
        body = (x * whole.unsqueeze(-1)).sum(1) / whole.sum(1, keepdim=True)
        parts = torch.einsum("bql,bld->bqd", quotes.to(x.dtype), x) / quotes.sum(-1, keepdim=True)
        outputs = []
        for predicate, first, second in ((0, 0, 1), (0, 1, 0), (1, 0, 1), (1, 1, 0)):
            p = self.predicates.weight[predicate].expand(tokens.shape[0], -1)
            outputs.append(self.scorer(torch.cat((body, parts[:, first], parts[:, second], p), -1)))
        return torch.cat(outputs, -1)
