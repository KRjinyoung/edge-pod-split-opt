"""VGG-19 as 45 units.

Units 1-37: features[0..36], unit 38: avgpool+flatten, units 39-45: classifier[0..6].
Split point p = "first p units executed"; units[a:b] runs units a+1..b.

    python -m common.split_vgg --config configs/laptop5.yaml   # writes data/sizes.csv
"""
import argparse
import csv

import torch
import torch.nn as nn
from torchvision.models import VGG19_Weights, vgg19
from torchvision.models.vgg import cfgs, make_layers

NUM_UNITS = 45
NUM_FEATURE_UNITS = 37


def load_vgg19(pretrained=True):
    return vgg19(weights=VGG19_Weights.IMAGENET1K_V1 if pretrained else None).eval()


def units(model):
    return (list(model.features)
            + [nn.Sequential(model.avgpool, nn.Flatten(1))]
            + list(model.classifier))


def submodel(us, start, end):
    """Units start+1..end. None when start == end (empty stage)."""
    if not 0 <= start <= end <= len(us):
        raise ValueError(f"bad range ({start}, {end})")
    return nn.Sequential(*us[start:end]).eval() if end > start else None


def load_head(k, state_dict=None, pretrained=True):
    """Units 1..k (k <= 37) without building/loading avgpool or classifier. For the RPi."""
    if not 0 <= k <= NUM_FEATURE_UNITS:
        raise ValueError(f"head limited to feature units, got k={k}")
    feats = make_layers(cfgs["E"])[:k]
    if state_dict is None and pretrained:
        state_dict = VGG19_Weights.IMAGENET1K_V1.get_state_dict(progress=False)
    if state_dict is not None:
        feats.load_state_dict({key[len("features."):]: v for key, v in state_dict.items()
                               if key.startswith("features.") and int(key.split(".")[1]) < k})
    return feats.eval()


def unit_output_shapes(us, input_shape):
    """shapes[p] = output shape after p units (p = 0 is the input), batch dim dropped."""
    x = torch.zeros(1, *input_shape)
    shapes = [tuple(x.shape[1:])]
    with torch.inference_mode():
        for u in us:
            x = u(x)
            shapes.append(tuple(x.shape[1:]))
    return shapes


def main():
    from common.config import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="data/sizes.csv")
    cfg = load_config(ap.parse_args().config)
    us = units(load_vgg19(pretrained=False))
    assert len(us) == cfg["model"]["num_units"]
    shapes = unit_output_shapes(us, cfg["model"]["input_shape"])
    with open(ap.parse_args().out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["p", "shape", "bytes_fp32"])
        for p, s in enumerate(shapes):
            w.writerow([p, "x".join(map(str, s)), 4 * int(torch.Size(s).numel())])


if __name__ == "__main__":
    main()
