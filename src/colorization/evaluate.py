"""Colourisation test evaluation. Owner: Member 2 (task 2.6).

Contract (called by `python -m src.cli evaluate --task colorization --checkpoint ...`):
    results = evaluate_colorization(cfg, checkpoint)
runs the model on the test split once and returns a dict with at least
{'psnr': float, 'mae': float, 'ssim': float, 'images': int}; it also saves the
grayscale | predicted | ground-truth figures under outputs/colorization/.
"""
from __future__ import annotations


def evaluate_colorization(cfg: dict, checkpoint) -> dict:
    raise NotImplementedError('Task 2.6 (Member 2): evaluate_colorization')
