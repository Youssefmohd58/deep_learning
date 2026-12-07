import math

import pytest
import torch

from src.evaluation.generation_metrics import bleu, mae, psnr, psnr_from_sse, rouge_l, ssim


def test_constant_rgb_error():
    target = torch.zeros(2, 3, 16, 16)
    pred = torch.full_like(target, 0.5)
    assert mae(pred, target) == pytest.approx(0.5)
    assert psnr(pred, target) == pytest.approx(20 * math.log10(2))
    assert ssim(pred, target) == pytest.approx(0.0001 / 0.2501, rel=1e-4)


def test_psnr_from_sse_pools_values_before_log():
    target = torch.zeros(2, 3, 16, 16)
    pred = torch.zeros_like(target)
    pred[0].fill_(0.25)
    pred[1].fill_(0.75)

    squared_error_sum = 0.0
    value_count = 0
    for batch_pred, batch_target in zip(pred.split(1), target.split(1)):
        squared_error_sum += float((batch_pred - batch_target).square().sum())
        value_count += batch_pred.numel()

    assert psnr_from_sse(squared_error_sum, value_count) == pytest.approx(psnr(pred, target))


def test_bleu_clips_repeated_ngrams_across_references():
    refs = [[['a', 'red', 'bird', 'flies'], ['a', 'small', 'bird', 'flies']]]
    hyp = [['a', 'a', 'red', 'bird']]
    assert bleu(refs, hyp) == pytest.approx({'bleu1': 3 / 4, 'bleu2': math.sqrt(1 / 2),
                                             'bleu3': (1 / 4) ** (1 / 3), 'bleu4': 0})


def test_bleu_penalizes_short_hypotheses():
    refs = [[['a', 'red', 'bird', 'flies', 'away']]]
    hyp = [['a', 'red', 'bird', 'flies']]
    assert all(score == pytest.approx(math.exp(-0.25)) for score in bleu(refs, hyp).values())


def test_rouge_l_selects_best_reference_and_preserves_word_order():
    refs = [[['bird', 'red', 'small'], ['a', 'small', 'red', 'bird']]]
    assert rouge_l(refs, [['small', 'red', 'bird']]) == pytest.approx(6 / 7)
    assert rouge_l(refs, [[]]) == 0
