"""Grayscale/colour pairs for colourisation. Owner: Member 1 (task 1.1, due 7 Dec).

Agreed conventions (Milestone 2 plan, section 3):
* Lab colour space. L is in [0, 100]; a and b are roughly in [-128, 127].
* Model input  x : the L channel / 100, repeated to 3 channels, then ImageNet-normalised,
                   shape [3, H, W] (the encoder was trained on 3-channel RGB images).
* Model target ab: the a/b channels / AB_SCALE, so values lie in [-1, 1], shape [2, H, W].
* Same train / validation / test split as Milestone 1 (data/splits/train_validation_split.csv).
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

AB_SCALE = 128.0
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """RGB [3, H, W] in [0, 1] -> Lab [3, H, W] (L in [0, 100], a/b unscaled)."""
    raise NotImplementedError('Task 1.1 (Member 1): rgb_to_lab')


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Lab [3, H, W] -> RGB [3, H, W] clipped to [0, 1]. Inverse of rgb_to_lab."""
    raise NotImplementedError('Task 1.1 (Member 1): lab_to_rgb')


def to_model_input(L: torch.Tensor) -> torch.Tensor:
    """L channel [1, H, W] in [0, 100] -> encoder input [3, H, W] (repeated, ImageNet-normalised)."""
    raise NotImplementedError('Task 1.1 (Member 1): to_model_input')


def to_rgb(L: torch.Tensor, ab_scaled: torch.Tensor) -> torch.Tensor:
    """L [1, H, W] in [0, 100] + predicted ab [2, H, W] in [-1, 1] -> RGB [3, H, W] in [0, 1].

    Used for figures, metrics and colorize(); batched input [B, ...] should also work.
    """
    raise NotImplementedError('Task 1.1 (Member 1): to_rgb')


class ColorizationDataset(Dataset):
    """Returns (x [3, H, W], ab [2, H, W]) for each image of one split.

    hf_split: a Hugging Face CUB split (or the FakeHF stand-in used in tests)
    rows:     indices into hf_split that belong to this split (from the split manifest)
    """

    def __init__(self, hf_split, rows, image_size: int = 224, train: bool = False):
        raise NotImplementedError('Task 1.1 (Member 1): ColorizationDataset')

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index):
        raise NotImplementedError
