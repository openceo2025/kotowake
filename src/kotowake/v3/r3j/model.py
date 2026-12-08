"""Slot-binding encoder with the same six supervised heads as the R3 learner.

Three things differ from ``learning.model.MeaningModel``:

1. Every quoted mention carries a slot key, so the encoder can relate mentions
   of one individual. Keys are re-assigned at random per training example, so a
   key index carries no meaning beyond "same value as that other mention".
2. Sentence-level readouts (depth, focus, direct answer, anchor context) use
   learned attention pools. A masked mean over ~700 positions dilutes the one
   character that states the depth; an attention pool can select it.
3. Pair heads also see the element-wise product of the two slot vectors, the
   cheapest feature that expresses "these two carry the same key".

Head names, shapes and targets are unchanged, so ``learning.execution`` and the
R1 mixture run on these logits without modification.

These were hypotheses. In the R3-J runs none of the three improved on the R3
model under a matched schedule; the measured benefit of this model is cost
(character tokens make inputs about 2.3 times shorter).
"""

from __future__ import annotations

import math
import random

import torch
from torch import nn

from .input import ENTITY_SLOTS, MAX_TOKENS, NAME_SLOTS, PAD, SlotInput


POOLS = ("hops", "focus", "direct", "anchor")


def collate(items: list[SlotInput], device, *, identity: bool = True,
            rng: random.Random | None = None):
    """Batch inputs. ``rng`` permutes slot keys and is passed only in training.

    With ``identity=False`` all entity mentions share one key and all name
    mentions another, which is the information R3-I's OPAQUE_SHORT arm gave the
    encoder. Pooling always uses the true slot, as in R3 and R3-I.
    """
    length = max(len(item.tokens) for item in items)
    tokens = torch.full((len(items), length), PAD, dtype=torch.long)
    keys = torch.zeros((len(items), length), dtype=torch.long)
    pools = torch.zeros((len(items), ENTITY_SLOTS + NAME_SLOTS, length))
    for row, item in enumerate(items):
        tokens[row, :len(item.tokens)] = torch.tensor(item.tokens)
        entity_keys = list(range(ENTITY_SLOTS))
        name_keys = list(range(NAME_SLOTS))
        if rng is not None:
            rng.shuffle(entity_keys)
            rng.shuffle(name_keys)
        counts = [0] * (ENTITY_SLOTS + NAME_SLOTS)
        for slot in item.slots:
            if slot >= 0:
                counts[slot] += 1
        for position, slot in enumerate(item.slots):
            if slot < 0:
                continue
            pools[row, slot, position] = 1 / counts[slot]
            if slot < ENTITY_SLOTS:
                keys[row, position] = 1 + (entity_keys[slot] if identity else 0)
            else:
                keys[row, position] = 1 + ENTITY_SLOTS + (
                    name_keys[slot - ENTITY_SLOTS] if identity else 0)
    return tokens.to(device), keys.to(device), pools.to(device)


def _mlp(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))


class SlotBindingModel(nn.Module):
    def __init__(self, vocabulary_size: int, *, attention_pool: bool = True,
                 d_model: int = 128, layers: int = 2, heads: int = 4,
                 feedforward: int = 256, dropout: float = .1):
        super().__init__()
        self.config = {"vocabulary_size": vocabulary_size, "attention_pool": attention_pool,
                       "d_model": d_model, "layers": layers, "heads": heads,
                       "feedforward": feedforward, "dropout": dropout}
        self.attention_pool = attention_pool
        self.tokens = nn.Embedding(vocabulary_size, d_model, padding_idx=PAD)
        self.positions = nn.Embedding(MAX_TOKENS, d_model)
        self.keys = nn.Embedding(1 + ENTITY_SLOTS + NAME_SLOTS, d_model, padding_idx=0)
        layer = nn.TransformerEncoderLayer(d_model, heads, feedforward, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.randn(len(POOLS), d_model) * .02)
        self.name = _mlp(3 * d_model)
        self.edge = _mlp(3 * d_model)
        self.anchor = _mlp(2 * d_model)
        self.focus = _mlp(2 * d_model)
        self.no_focus = _mlp(d_model)
        self.hops = nn.Linear(d_model, 4)
        self.direct = _mlp(2 * d_model)

    def forward(self, tokens, keys, pools):
        padding = tokens.eq(PAD)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.tokens(tokens) + self.positions(positions) + self.keys(keys)
        x = self.encoder(x, src_key_padding_mask=padding)
        if self.attention_pool:
            scores = (x @ self.queries.T) / math.sqrt(x.shape[-1])
            weights = scores.masked_fill(padding.unsqueeze(-1), float("-inf")).softmax(1)
            pooled = torch.einsum("blq,bld->bqd", weights, x)
        else:
            mean = (x * (~padding).unsqueeze(-1)).sum(1) / (~padding).sum(1, keepdim=True)
            pooled = mean[:, None].expand(-1, len(POOLS), -1)
        summary = {name: pooled[:, index] for index, name in enumerate(POOLS)}
        values = pools @ x
        entities, names = values[:, :ENTITY_SLOTS], values[:, ENTITY_SLOTS:]

        def pairs(left, right):
            a, b = left.shape[1], right.shape[1]
            u = left[:, :, None].expand(-1, -1, b, -1)
            v = right[:, None].expand(-1, a, -1, -1)
            return torch.cat((u, v, u * v), -1)

        def with_context(slots, pool):
            context = summary[pool][:, None].expand(-1, slots.shape[1], -1)
            return torch.cat((slots, context), -1)

        return {
            "name": self.name(pairs(entities, names)).squeeze(-1),
            "edge": self.edge(pairs(entities, entities)).squeeze(-1),
            "anchor": self.anchor(with_context(entities, "anchor")).squeeze(-1),
            "focus": torch.cat((self.no_focus(summary["focus"]),
                                self.focus(with_context(entities, "focus")).squeeze(-1)), -1),
            "hops": self.hops(summary["hops"]),
            "direct": self.direct(with_context(names, "direct")).squeeze(-1),
        }


def learning_rate(step: int, schedule: dict) -> float:
    """Linear warmup then optional cosine decay to zero at ``updates``."""
    scale = min(1., (step + 1) / schedule["warmup"]) if schedule["warmup"] else 1.
    if schedule["cosine"]:
        scale *= .5 * (1 + math.cos(math.pi * step / schedule["updates"]))
    return schedule["lr"] * scale


__all__ = ["POOLS", "SlotBindingModel", "collate", "learning_rate"]
