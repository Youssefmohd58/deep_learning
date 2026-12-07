"""Task 3.7: the zero-shot benchmark pipeline with a fake captioner (no download, CPU, seconds)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.captioning.benchmark import benchmark_captioner
from src.utils.config import load_config


@pytest.fixture
def cfg(tmp_path):
    return load_config('configs/caption.yaml', [f'project.output_dir={(tmp_path / "out").as_posix()}',
                                                 'tracking.enabled=false'])


def fake_captioner(text):
    calls = []

    def caption(images):
        calls.append(len(images))
        return [text] * len(images)
    caption.calls = calls
    return caption


def test_benchmark_scores_with_our_tokenizer_and_metrics(cfg, fake_hf, tmp_path):
    # BLIP-style output: capital letter, a typo our map fixes, and a word order the references share
    captioner = fake_captioner('A small bird with a red crown')
    summary = benchmark_captioner(cfg, 'Salesforce/blip-image-captioning-base', data={'test': fake_hf},
                                  device='cpu', batch_size=16, captioner=captioner, examples_per_group=2)
    assert captioner.calls == [16, 16, 8] and summary['images'] == 40 and summary['full_test_split']
    # the hypothesis equals one reference word for word, so every score is perfect
    assert summary['bleu1'] == pytest.approx(1.0) and summary['bleu4'] == pytest.approx(1.0)
    assert summary['rouge_l'] == pytest.approx(1.0) and summary['zero_shot'] is True

    out = tmp_path / 'out' / 'caption' / 'benchmark' / 'blip-image-captioning-base'
    assert json.loads((out / 'summary.json').read_text()) == summary
    table = pd.read_csv(out / 'test_captions.csv')
    assert table['generated'][0] == 'a small bird with a red crown'          # tokenised like our models
    assert table['raw_output'][0] == 'A small bird with a red crown'
    for figure in ('best_examples', 'worst_examples', 'caption_lengths'):
        assert (out / f'{figure}.png').is_file()


def test_generic_captions_score_low_and_subsets_work(cfg, fake_hf, tmp_path):
    summary = benchmark_captioner(cfg, 'org/some-captioner', data={'test': fake_hf}, device='cpu',
                                  max_images=5, prompt='a bird with',
                                  captioner=fake_captioner('a photo of something on a table'))
    assert summary['images'] == 5 and not summary['full_test_split'] and summary['prompt'] == 'a bird with'
    assert summary['bleu4'] == 0.0 and summary['rouge_l'] < 0.5
    assert (tmp_path / 'out' / 'caption' / 'benchmark' / 'some-captioner_prompt' / 'summary.json').is_file()


def test_missing_transformers_gives_a_clear_error(monkeypatch):
    import builtins
    from src.captioning.benchmark import load_blip

    real_import = builtins.__import__

    def no_transformers(name, *args, **kwargs):
        if name == 'transformers':
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', no_transformers)
    with pytest.raises(RuntimeError, match='transformers'):
        load_blip()
