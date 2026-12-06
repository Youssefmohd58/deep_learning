"""Cache the frozen encoder's features once. Owner: Member 3 (task 3.1); run by Member 2.

Contract:
    paths = cache_features(cfg, checkpoint='checkpoints/efficientnet_b0_best.pt',
                           out_dir='outputs/features/efficientnet_b0')
writes one file per split ('train', 'validation', 'test') and returns {split: path}.
Each file is a dict saved with torch.save:
    'pooled': float16 [N, F]          (F = 1280 for EfficientNet-B0, 512 for the scratch CNN)
    'grid'  : float16 [N, 49, F]      (7x7 feature map, for attention decoders)
    'ids'   : int64   [N]             (row ids into the Hugging Face split, to find captions)
Features are never committed (outputs/features/ is in .gitignore); share them through Drive.
"""
from __future__ import annotations

from pathlib import Path

SPLITS = ('train', 'validation', 'test')


def cache_features(cfg: dict, checkpoint, out_dir, splits=SPLITS, batch_size: int = 64,
                   device=None) -> dict[str, Path]:
    raise NotImplementedError('Task 3.1 (Member 3): cache_features')


def load_features(path) -> dict:
    """Read one split's file back; returns the dict described above."""
    raise NotImplementedError('Task 3.1 (Member 3): load_features')
