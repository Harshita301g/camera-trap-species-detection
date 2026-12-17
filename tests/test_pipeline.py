import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import split_samples
from src.model import ARCHS, build_model


def test_model_output_shapes():
    for arch in ARCHS:
        m = build_model(arch, num_classes=5, pretrained=False).eval()
        assert m(torch.randn(2, 3, 224, 224)).shape == (2, 5)


def test_split_is_stratified_and_disjoint():
    samples = [(f"a{i}.jpg", 0) for i in range(20)] + [(f"b{i}.jpg", 1) for i in range(20)]
    s = split_samples(samples, 0.2, 0.2, seed=1)
    assert sum(len(v) for v in s.values()) == 40
    paths = [p for v in s.values() for p, _ in v]
    assert len(paths) == len(set(paths))
    for part in s.values():
        assert {l for _, l in part} == {0, 1}
