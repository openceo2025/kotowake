"""Same full input encoder; only the public readout mask differs."""
import torch
from torch import nn
from .data import encode


def batch(texts, device):
    items = [encode(t) for t in texts]
    length = max(len(tokens) for tokens, _ in items)
    tokens = torch.full((len(items), length), 256, dtype=torch.long, device=device)
    whole = torch.zeros((len(items), length), dtype=torch.bool, device=device)
    question = whole.clone()
    for i, (values, (start, stop)) in enumerate(items):
        tokens[i, :len(values)] = torch.tensor(values, device=device)
        whole[i, 1:len(values)-1] = True
        question[i, start:stop] = True
    return tokens, whole, question


class DepthModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(259, 128, padding_idx=256)
        self.positions = nn.Embedding(2048, 128)
        layer = nn.TransformerEncoderLayer(128, 4, 256, dropout=0., batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(128, 4)

    def forward(self, tokens, whole, question, arm):
        if arm not in ("G", "Q"):
            raise ValueError("unknown arm")
        mask = whole if arm == "G" else question
        if (mask.sum(1) == 0).any():
            raise ValueError("empty readout")
        x = self.tokens(tokens) + self.positions(torch.arange(tokens.shape[1], device=tokens.device))
        x = self.encoder(x, src_key_padding_mask=tokens.eq(256))
        return self.head((x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True))
