"""Captioning test evaluation. Owner: Member 3 (task 3.6); run by Member 2.

Contract (called by `python -m src.cli evaluate --task caption --checkpoint ...`):
    results = evaluate_captioning(cfg, checkpoint)
generates one caption per test image from the cached test features and returns a dict with
at least {'bleu1'..'bleu4': float, 'rouge_l': float, 'images': int}; it also saves the
generated captions and good/bad examples under outputs/caption/.
"""
from __future__ import annotations


def evaluate_captioning(cfg: dict, checkpoint) -> dict:
    raise NotImplementedError('Task 3.6 (Member 3): evaluate_captioning')
