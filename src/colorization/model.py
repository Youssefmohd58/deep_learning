"""U-Net colouriser on the Milestone 1 encoder. Owner: Member 2 (tasks 2.1 and 2.8).

Contract:
* ColorizationUNet(x [B, 3, H, W]) -> ab [B, 2, H, W] in [-1, 1] (tanh output), same H and W
  as the input. x and ab follow the conventions in src/colorization/data.py.
* The encoder comes from src.models.registry, so the scratch CNN can be swapped in for the
  backbone experiment (task 2.5) by changing only the `encoder` argument.
* colorize() is what the end-to-end demo (task 3.9, Member 3) calls.
"""
from __future__ import annotations

import torch
from torch import nn


class ColorizationUNet(nn.Module):
    def __init__(self, encoder: str = 'efficientnet_b0', pretrained: bool = True,
                 freeze_encoder: bool = True):
        super().__init__()
        raise NotImplementedError('Task 2.1 (Member 2): ColorizationUNet')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def colorize(model: nn.Module, image, image_size: int = 224, device='cpu'):
    """Any PIL image (colour or grayscale) -> colourised PIL RGB image of its grayscale copy."""
    raise NotImplementedError('Task 2.8 (Member 2): colorize')


def load_colorizer(path, device='cpu') -> tuple[nn.Module, int]:
    """Checkpoint saved by train_colorization -> (model in eval mode, image size it was trained at).

    Used by `python -m src.cli predict --task colorization` and the end-to-end demo (task 3.9).
    """
    raise NotImplementedError('Task 2.8 (Member 2): load_colorizer')
