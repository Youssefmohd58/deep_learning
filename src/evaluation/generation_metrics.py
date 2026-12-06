"""Milestone 2 metrics. Owner: Member 1 (task 1.5, due 10 Dec).

Colourisation (pred and target: RGB tensors [B, 3, H, W] in [0, 1]):
    psnr(pred, target) -> float (dB, higher is better)
    mae(pred, target)  -> float (lower is better)
    ssim(pred, target) -> float in [-1, 1] (higher is better)

Captioning (token lists; each image may have several references):
    references : list over images of list over reference captions of list[str]
    hypotheses : list over images of list[str]
    bleu(references, hypotheses)    -> {'bleu1': float, 'bleu2': ..., 'bleu3': ..., 'bleu4': ...} in [0, 1]
    rouge_l(references, hypotheses) -> float in [0, 1] (F-measure, best reference per image)

If a library implementation is used (torchmetrics, NLTK, rouge-score), add it to
requirements.txt in the same pull request.
"""
from __future__ import annotations

import torch


def psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    raise NotImplementedError('Task 1.5 (Member 1): psnr')


def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    raise NotImplementedError('Task 1.5 (Member 1): mae')


def ssim(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    raise NotImplementedError('Task 1.5 (Member 1): ssim')


def bleu(references: list[list[list[str]]], hypotheses: list[list[str]]) -> dict[str, float]:
    raise NotImplementedError('Task 1.5 (Member 1): bleu')


def rouge_l(references: list[list[list[str]]], hypotheses: list[list[str]]) -> float:
    raise NotImplementedError('Task 1.5 (Member 1): rouge_l')
