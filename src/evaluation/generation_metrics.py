"""RGB reconstruction metrics and corpus-level caption metrics."""
from __future__ import annotations

from collections import Counter
from math import exp, isfinite, log, log10

import torch
from torch.nn import functional as F


def _image_pair(pred, target):
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[1] != 3 or not pred.numel():
        raise ValueError('Expected matching nonempty RGB tensors of shape [B, 3, H, W]')
    return pred.float(), target.float()


def psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """PSNR in dB from the mean squared error over the supplied RGB batch."""
    pred, target = _image_pair(pred, target)
    mse = (pred - target).square().mean().item()
    return 20 * log10(data_range) - 10 * log10(mse) if mse else float('inf')


def psnr_from_sse(squared_error_sum: float, value_count: int,
                   data_range: float = 1.0) -> float:
    """Compute dataset-wide PSNR from pooled squared RGB error and value count."""
    if isinstance(value_count, bool) or not isinstance(value_count, int) or value_count <= 0:
        raise ValueError('value_count must be a positive integer')
    if not isfinite(squared_error_sum) or squared_error_sum < 0:
        raise ValueError('squared_error_sum must be finite and nonnegative')
    if not isfinite(data_range) or data_range <= 0:
        raise ValueError('data_range must be finite and positive')
    mse = squared_error_sum / value_count
    return float('inf') if mse == 0 else 20 * log10(data_range) - 10 * log10(mse)


def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred, target = _image_pair(pred, target)
    return (pred - target).abs().mean().item()


def ssim(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Mean local SSIM with a Gaussian window, averaged over RGB channels and images."""
    pred, target = _image_pair(pred, target)
    radius = min(5, (min(pred.shape[-2:]) - 1) // 2)
    offsets = torch.arange(-radius, radius + 1, device=pred.device, dtype=pred.dtype)
    gaussian = (-offsets.square() / (2 * 1.5 ** 2)).softmax(dim=0)
    kernel = torch.outer(gaussian, gaussian).expand(3, 1, -1, -1)

    def local_mean(images):
        return F.conv2d(images, kernel, groups=3)

    mu_pred, mu_target = local_mean(pred), local_mean(target)
    var_pred = (local_mean(pred.square()) - mu_pred.square()).clamp_min(0)
    var_target = (local_mean(target.square()) - mu_target.square()).clamp_min(0)
    covariance = local_mean(pred * target) - mu_pred * mu_target
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    luminance = (2 * mu_pred * mu_target + c1) / (mu_pred.square() + mu_target.square() + c1)
    structure = (2 * covariance + c2) / (var_pred + var_target + c2)
    return (luminance * structure).clamp(-1, 1).mean().item()


def _validate_captions(references, hypotheses):
    if len(references) != len(hypotheses) or any(not group for group in references):
        raise ValueError('Expected one nonempty reference group per hypothesis')


def _ngrams(tokens, order):
    return Counter(zip(*(tokens[offset:] for offset in range(order))))


def bleu(references: list[list[list[str]]], hypotheses: list[list[str]]) -> dict[str, float]:
    """Unsmoothed corpus BLEU-1 through BLEU-4 with clipped counts and brevity penalty."""
    _validate_captions(references, hypotheses)
    clipped = [0] * 4
    totals = [0] * 4
    hyp_length = ref_length = 0
    for group, hyp in zip(references, hypotheses):
        hyp_length += len(hyp)
        ref_length += min((len(ref) for ref in group), key=lambda size: (abs(size - len(hyp)), size))
        for order in range(1, 5):
            counts = _ngrams(hyp, order)
            max_counts = Counter()
            for ref in group:
                max_counts |= _ngrams(ref, order)
            clipped[order - 1] += sum((counts & max_counts).values())
            totals[order - 1] += sum(counts.values())
    penalty = exp(min(0, 1 - ref_length / hyp_length)) if hyp_length else 0
    scores = {}
    log_sum = 0
    for order, (matches, count) in enumerate(zip(clipped, totals), 1):
        log_sum += log(matches / count) if matches else float('-inf')
        scores[f'bleu{order}'] = penalty * exp(log_sum / order)
    return scores


def _lcs(left, right):
    previous = [0] * (len(right) + 1)
    for first in left:
        current = [0]
        for index, second in enumerate(right, 1):
            current.append(previous[index - 1] + 1 if first == second
                           else max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(references: list[list[list[str]]], hypotheses: list[list[str]]) -> float:
    """Mean per-image best-reference ROUGE-L F1."""
    _validate_captions(references, hypotheses)
    scores = [max((2 * _lcs(hyp, ref) / (len(hyp) + len(ref)) if hyp or ref else 0.0)
                  for ref in group)
              for group, hyp in zip(references, hypotheses)]
    return sum(scores) / len(scores) if scores else 0.0
