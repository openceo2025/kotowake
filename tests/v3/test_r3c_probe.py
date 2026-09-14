from copy import deepcopy

import pytest
import torch

from kotowake.v3.r3c.probe import depth_loss, fit, measure


def test_balanced_loss_is_mean_of_class_means_not_frequency_weighted():
    logits = torch.tensor([[3.,0,0,0],[0,1.,0,0],[0,1.,0,0],[0,0,2.,0],[0,0,0,4.]])
    labels = torch.tensor([0,1,1,2,3])
    losses = -logits.log_softmax(-1)[range(5),labels]
    expected = (losses[0]+(losses[1]+losses[2])/2+losses[3]+losses[4])/4
    assert depth_loss(logits,labels,True) == pytest.approx(float(expected))
    assert depth_loss(logits,labels,False) == pytest.approx(float(losses.mean()))


def test_missing_class_is_not_silently_dropped():
    with pytest.raises(ValueError):
        depth_loss(torch.zeros(3,4),torch.tensor([0,1,2]),True)


def test_fit_updates_only_copy_and_uses_fixed_budget():
    torch.set_num_threads(4)
    initial = torch.nn.Linear(4,4)
    before = deepcopy(initial.state_dict())
    x = torch.eye(4)
    head, record = fit(initial,x,torch.arange(4),True)
    assert record["updates"] == 500
    assert all(torch.equal(before[k],v) for k,v in initial.state_dict().items())
    assert head is not initial
    assert measure(head(x),torch.arange(4))["recall"] == [1.,1.,1.,1.]


def test_majority_prediction_is_not_high_macro_recall():
    result = measure(torch.tensor([[0.,1,0,0]]*7),torch.tensor([0,1,1,1,1,2,3]))
    assert result["macro_recall"] == .25
    assert result["predicted_class_count"] == 1


def test_nonfinite_features_fail():
    with pytest.raises(ValueError):
        fit(torch.nn.Linear(4,4),torch.full((4,4),float("nan")),torch.arange(4),True)
