import pytest
import torch
from kotowake.v3.learning.text import encode_text
from kotowake.v3.learning.model import MeaningModel, batch_inputs, objective


def text():
    return '名前の値『ハル』『アキ』。' + ''.join(f'識別『{v}』。' for v in ('ハ', '乙', '丙', '丁', '戊', '己'))


def test_quotes_are_exact_spans_not_substrings():
    item = encode_text(text())
    pos = item.positions[item.labels.index('ハ')]
    assert len(pos) == 3  # Not the bytes inside ハル.
    assert bytes(item.tokens[p] for p in pos).decode() == 'ハ'
    assert item.names == ('ハル', 'アキ')
    assert item.labels == tuple(sorted(item.labels))


def test_input_boundary():
    with pytest.raises(TypeError):
        encode_text({'text': text(), 'gold': {}})
    with pytest.raises(ValueError):
        encode_text(text() + 'x' * 2048)
    with pytest.raises(ValueError):
        encode_text('『一』『二』『三』')


def test_heads_loss_and_padding():
    torch.manual_seed(7)
    model = MeaningModel().eval()
    item = encode_text(text())
    longer = encode_text(text() + '追加。')
    one = model(*batch_inputs([item], 'cpu'))
    both = model(*batch_inputs([item, longer], 'cpu'))
    assert {k: tuple(v.shape[1:]) for k, v in one.items()} == {
        'name': (6, 2), 'edge': (6, 6), 'anchor': (6,), 'focus': (7,), 'hops': (4,), 'direct': (2,)}
    for key in one:
        torch.testing.assert_close(one[key][0], both[key][0])
    target = {'name': [0]*6, 'edge': [[0.]*6 for _ in range(6)],
              'anchor': 0, 'focus': 0, 'hops': 1, 'direct': [.5, .5]}
    loss = objective(one, [target])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
