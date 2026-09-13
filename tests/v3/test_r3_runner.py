import inspect
import json
import pytest
import torch
from kotowake.v3.learning import runner
from kotowake.v3.learning.text import encode_text
from kotowake.v3.learning.model import training_target


TEXT = '名前『冬』『夏』。' + ''.join(f'識別『{c}』。' for c in '甲乙丙丁戊己')


class FakeModel:
    def eval(self):
        return self

    def __call__(self, tokens, pools):
        assert tokens.shape[0] == 1
        return {k: torch.zeros((1, *shape)) for k, shape in {
            'name': (6, 2), 'edge': (6, 6), 'anchor': (6,),
            'focus': (7,), 'hops': (4,), 'direct': (2,)}.items()}


def test_prediction_callable_has_only_text_input_and_deterministic_execution():
    predictor = runner.TextPredictor(FakeModel(), 'cpu')
    assert list(inspect.signature(predictor).parameters) == ['text']
    assert not predictor({'text': TEXT, 'gold': {}})['complete']
    a = predictor(TEXT)
    b = predictor(TEXT)
    assert a['heads'] == b['heads']
    result = runner.distributions(a, 1)
    assert all(result[k]['complete'] for k in runner.ARMS)
    assert len(result['candidates']) <= 24


def test_gold_target_is_aligned_by_label_not_raw_id_or_declaration_position():
    item = encode_text(TEXT)
    entities = [{'id': f'id{i}', 'label': c, 'name': '冬' if i % 2 else '夏'} for i, c in enumerate('甲乙丙丁戊己')]
    row = {'world': {'entities': entities, 'edges': [['id0', 'id1']]},
           'query': {'anchor': 'id0', 'hops': 1, 'focus': 'id1'},
           'gold': {'names': ['冬'], 'probabilities': [[1, 1]]}}
    target = training_target(row, item)
    assert target['name'][item.labels.index('甲')] == 1
    assert target['anchor'] == item.labels.index('甲')
    assert target['focus'] == 1 + item.labels.index('乙')
    assert target['direct'] == [1., 0.]


def test_no_overwrite_and_nonfinite_json_is_explicit(tmp_path):
    path = tmp_path / 'metric.json'
    runner.save(path, {'NLL': float('inf'), 'missing': None})
    assert json.loads(path.read_text()) == {'NLL': 'Infinity', 'missing': None}
    runner.save(path, {'NLL': float('inf'), 'missing': None})
    with pytest.raises(ValueError, match='overwrite'):
        runner.save(path, {'NLL': 0})


def test_data_authentication_precedes_cuda(monkeypatch, tmp_path):
    def denied(*args, **kwargs):
        raise ValueError('bad manifest')
    def cuda_forbidden():
        raise AssertionError('CUDA ran before authentication')
    monkeypatch.setattr(runner, 'load_split', denied)
    monkeypatch.setattr(torch.cuda, 'is_available', cuda_forbidden)
    with pytest.raises(ValueError, match='bad manifest'):
        runner.run(tmp_path, tmp_path / 'run')


def test_end_to_end_timeout_is_incomplete(monkeypatch):
    raw = runner.TextPredictor(FakeModel(), 'cpu')(TEXT)
    raw['seconds'] = 31
    result = runner.distributions(raw, 1)
    assert all(not result[a]['complete'] for a in runner.ARMS)
    assert all(result[a]['probabilities'] is None for a in runner.ARMS)


def test_invariance_compares_ambiguous_baseline_not_focused_context():
    rows, preds = [], []
    for variant in ('context_a', 'context_b', 'name_intervention', 'anchor_intervention',
                    'ambiguous_different_answers', 'fact_order', 'source_replay', 'renamed', 'irrelevant_name'):
        ambiguous = variant not in ('context_a', 'context_b', 'name_intervention')
        rows.append({'family_id': 'family', 'variant': variant,
                     'gold': {'names': ['冬', '夏'] if ambiguous else ['冬']}})
        preds.append({'complete': True, 'names': ['冬', '夏'],
                      'probabilities': [.5, .5] if ambiguous else [1., 0.],
                      'route': 'CLARIFY' if ambiguous else 'ANSWER', 'answer': None if ambiguous else '冬'})
    report = runner.paired_diagnostics(rows, preds)
    assert len(report['invariance_pairs']) == 4
    assert all(p['same_action'] and p['both_correct'] and p['probability_l1'] == 0 for p in report['invariance_pairs'])


def test_diagnostics_retains_structural_failure_in_all_denominators():
    counts = runner.score_diagnostics([{}], [{'complete': True}], [{'world': None}])
    assert counts['world_exact'] == [0, 1]
    assert counts['name'] == [0, 6]
    assert counts['edge'] == [0, 30]


def test_nonfinite_model_output_and_oom_fail_closed():
    class Nonfinite(FakeModel):
        def __call__(self, *args):
            heads = super().__call__(*args)
            heads['direct'][0, 0] = float('nan')
            return heads
    class OOM(FakeModel):
        def __call__(self, *args):
            raise torch.cuda.OutOfMemoryError('injected')
    assert not runner.TextPredictor(Nonfinite(), 'cpu')(TEXT)['complete']
    assert not runner.TextPredictor(OOM(), 'cpu')(TEXT)['complete']


def test_late_inference_oom_is_also_caught(monkeypatch):
    def late_oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError('injected after forward')
    monkeypatch.setattr(torch, 'isfinite', late_oom)
    assert not runner.TextPredictor(FakeModel(), 'cpu')(TEXT)['complete']
