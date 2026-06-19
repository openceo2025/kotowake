import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("sentencepiece")

import torch

from kotowake.models.model import KotowakeConfig, create_model
from kotowake.models.train import load_pairs
from kotowake.v2.authoring import build_examples, preset_cases
from kotowake.v2.export_pairs import natural_to_jir_pairs, write_jsonl


def test_tiny_model_forward_shape():
    config = KotowakeConfig(
        vocab_size=32,
        d_model=16,
        d_ff=32,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        max_seq_len=16,
    )
    model = create_model(config)
    logits = model(
        torch.tensor([[0, 4, 5, 1]]),
        torch.tensor([[0, 6, 1]]),
    )

    assert logits.shape == (1, 3, 32)


def test_model_training_loader_accepts_exported_pairs(tmp_path):
    examples = build_examples(preset_cases("seed")).examples
    pair_path = tmp_path / "pairs.jsonl"
    write_jsonl(natural_to_jir_pairs(examples), pair_path)

    pairs = load_pairs(str(pair_path))

    assert len(pairs) == len(examples)
    assert pairs[0][0] == examples[0].input
    assert pairs[0][1].startswith("事実 F1:")
    assert all(json.loads(line)["natural"] for line in pair_path.read_text(encoding="utf-8").splitlines())
