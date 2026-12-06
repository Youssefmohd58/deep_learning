"""CUB grayscale/Lab pairs with the same ImageNet normalization as classification."""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_transform

AB_SCALE = 128.0
_WHITE = (0.95047, 1.0, 1.08883)
_RGB_TO_XYZ = ((0.4124564, 0.3575761, 0.1804375),
               (0.2126729, 0.7151522, 0.0721750),
               (0.0193339, 0.1191920, 0.9503041))
_XYZ_TO_RGB = ((3.2404542, -1.5371385, -0.4985314),
               (-0.9692660, 1.8760108, 0.0415560),
               (0.0556434, -0.2040259, 1.0572252))
_DELTA = 6 / 29


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB in [0, 1] from [3,H,W] or [B,3,H,W] to D65 Lab."""
    linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = torch.einsum('ij,...jhw->...ihw', rgb.new_tensor(_RGB_TO_XYZ), linear)
    relative = xyz / rgb.new_tensor(_WHITE).view(3, 1, 1)
    f = torch.where(relative > _DELTA ** 3, relative.clamp_min(_DELTA ** 3) ** (1 / 3),
                    relative / (3 * _DELTA ** 2) + 4 / 29)
    x, y, z = f.unbind(dim=-3)
    return torch.stack(((116 * y - 16).clamp(0, 100), 500 * (x - y), 200 * (y - z)), dim=-3)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Convert unscaled D65 Lab to sRGB in [0, 1], with optional batch axis."""
    lightness, a, b = lab.unbind(dim=-3)
    y = (lightness + 16) / 116
    f = torch.stack((y + a / 500, y, y - b / 200), dim=-3)
    relative = torch.where(f > _DELTA, f ** 3, 3 * _DELTA ** 2 * (f - 4 / 29))
    xyz = relative * lab.new_tensor(_WHITE).view(3, 1, 1)
    linear = torch.einsum('ij,...jhw->...ihw', lab.new_tensor(_XYZ_TO_RGB), xyz)
    rgb = torch.where(linear <= 0.0031308, 12.92 * linear,
                      1.055 * linear.clamp_min(0.0031308) ** (1 / 2.4) - 0.055)
    return rgb.clamp(0, 1)


def to_model_input(L: torch.Tensor) -> torch.Tensor:
    """Broadcast L / 100 to three channels and apply ImageNet normalization."""
    return (L / 100 - L.new_tensor(IMAGENET_MEAN).view(3, 1, 1)) / L.new_tensor(IMAGENET_STD).view(3, 1, 1)


def to_rgb(L: torch.Tensor, ab_scaled: torch.Tensor) -> torch.Tensor:
    """Combine Lab lightness and normalized chroma, with optional batch axis."""
    return lab_to_rgb(torch.cat((L, ab_scaled * AB_SCALE), dim=-3))


class ColorizationDataset(Dataset):
    """Yield normalized L input and scaled ab target using the supplied split rows."""

    def __init__(self, hf_split, rows, image_size: int = 224, train: bool = False):
        self.hf_split = hf_split
        self.rows = tuple(map(int, rows))
        self.transform = build_transform(image_size, train=train, normalize=False)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index):
        rgb = self.transform(self.hf_split[self.rows[index]]['image'])
        lab = rgb_to_lab(rgb)
        return to_model_input(lab[:1]), (lab[1:] / AB_SCALE).clamp(-1, 1)
