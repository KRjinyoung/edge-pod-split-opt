import pytest
import torch

from common.split_vgg import (NUM_UNITS, load_head, load_vgg19, submodel, unit_output_shapes,
                              units)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return load_vgg19(pretrained=False)


@pytest.fixture(scope="module")
def x():
    torch.manual_seed(1)
    return torch.randn(1, 3, 224, 224)


def run(stage, x):
    return x if stage is None else stage(x)


def test_45_units(model):
    us = units(model)
    assert len(us) == NUM_UNITS
    assert isinstance(us[0], torch.nn.Conv2d)                  # unit 1
    assert isinstance(us[36], torch.nn.MaxPool2d)              # unit 37
    assert isinstance(us[44], torch.nn.Linear)                 # unit 45


@pytest.mark.parametrize("pb,pt", [(0, 0), (0, 45), (15, 15), (15, 45), (45, 45),
                                   (3, 20), (5, 38), (10, 37), (0, 39), (2, 44)])
def test_head_body_tail_equals_full(model, x, pb, pt):
    us = units(model)
    with torch.inference_mode():
        full = model(x)
        y = run(submodel(us, pt, NUM_UNITS), run(submodel(us, pb, pt), run(submodel(us, 0, pb), x)))
    assert torch.allclose(full, y, atol=1e-5)


def test_bad_range(model):
    with pytest.raises(ValueError):
        submodel(units(model), 5, 4)


def test_sizes(model):
    shapes = unit_output_shapes(units(model), (3, 224, 224))
    assert len(shapes) == NUM_UNITS + 1
    assert shapes[0] == (3, 224, 224)
    assert shapes[2] == (64, 224, 224)       # conv1_1 + relu: 12.8 MB
    assert shapes[5] == (64, 112, 112)       # after pool1
    assert shapes[38] == (25088,)            # avgpool + flatten
    assert shapes[45] == (1000,)


@pytest.mark.parametrize("k", [0, 1, 5, 15])
def test_load_head_matches_full(model, x, k):
    head = load_head(k, state_dict=model.state_dict())
    with torch.inference_mode():
        assert torch.allclose(head(x), run(submodel(units(model), 0, k), x))
