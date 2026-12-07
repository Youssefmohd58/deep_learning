"""Captioning test evaluation. Owner: Member 3 (task 3.6); run by Member 2.

Contract (called by `python -m src.cli evaluate --task caption --checkpoint ...`):
    results = evaluate_captioning(cfg, checkpoint)
generates one caption per test image from the cached test features and returns a dict with
at least {'bleu1'..'bleu4': float, 'rouge_l': float, 'images': int}; it also saves the
generated captions and good/bad examples under outputs/caption/.

Protocol (docs/milestone2_data_and_metrics.md):
* the checkpoint was chosen on validation; this is the single run on the official test split;
* every cleaned reference caption of an image counts (typo-corrected, no length cap, no
  vocabulary mapping), so a generated word outside the vocabulary (<unk>) can never match;
* generation settings come from the config (`generation.method`, `generation.beam_size`), so
  greedy vs beam is one `--set generation.method=greedy` away;
* the features are read from the cache the decoder was trained on (its own data.features_dir),
  and the cache must come from the same encoder.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd
import torch

from src.captioning.generate import beam_ids, greedy_ids
from src.captioning.inference import load_decoder
from src.captioning.train import HF_SPLIT, _relative, load_caption_split
from src.captioning.vocab import tokenize
from src.evaluation.generation_metrics import bleu, rouge_l
from src.utils.config import output_dir, project_path
from src.utils.seed import get_device


def generate_captions(decoder, features, vocab, method: str = 'beam', beam_size: int = 3,
                      max_len: int = 30, batch_size: int = 128, device='cpu',
                      no_repeat_ngram: int = 0) -> list[list[str]]:
    """Captions (as word lists) for every row of features, generated in batches."""
    if method not in ('greedy', 'beam'):
        raise ValueError(f"generation.method must be 'greedy' or 'beam', got {method!r}")
    words = []
    for start in range(0, len(features), batch_size):
        feats = features[start:start + batch_size].to(device)
        ids = (greedy_ids(decoder, feats, max_len, no_repeat_ngram) if method == 'greedy'
               else beam_ids(decoder, feats, beam_size, max_len, no_repeat_ngram=no_repeat_ngram))
        words += [vocab.decode(row).split() for row in ids.cpu().tolist()]
    return words


def _example_figure(hf, rows: pd.DataFrame, references, path):
    """Image | generated caption | references for the given rows (Member 1's caption cards)."""
    import matplotlib
    matplotlib.use('Agg')                  # files only; no window (works on headless machines and CI)
    from torchvision.transforms.functional import center_crop, resize, to_tensor
    from src.visualization.generation import plot_caption_cards

    images = [center_crop(resize(to_tensor(hf[int(r)]['image'].convert('RGB')), 224, antialias=True), 224)
              for r in rows['hf_row']]
    labels = [f'{c}  (ROUGE-L {s:.2f})' for c, s in zip(rows['generated'], rows['rouge_l'])]
    return plot_caption_cards(images, labels, [references[i] for i in rows.index], path)


def evaluate_captioning(cfg: dict, checkpoint, data: dict | None = None, device=None,
                        examples_per_group: int = 6) -> dict:
    """Score one caption checkpoint on one split and save captions and examples.

    The split is `evaluation.split` in the config: 'test' (default; the single final run of the
    selected model) or 'validation' (task 3.5 experiments, where models and decoding settings
    are compared without touching the test set).
    """
    device = torch.device(device) if device is not None else get_device()
    checkpoint = project_path(checkpoint)
    payload, decoder, vocab = load_decoder(checkpoint, device)
    g = cfg.get('generation', {})
    method, beam_size = g.get('method', 'beam'), int(g.get('beam_size', 3))
    no_repeat = int(g.get('no_repeat_ngram', 0) or 0)
    max_len = int(cfg['data'].get('max_caption_len', payload.get('max_len', 30)))
    split = cfg.get('evaluation', {}).get('split', 'test')
    if split not in ('validation', 'test'):
        raise ValueError(f"evaluation.split must be 'validation' or 'test', got {split!r}")

    # read the cache the decoder was trained on, as the same feature type
    trained = payload.get('config', {})
    eval_cfg = {**cfg, 'data': {**cfg['data'], 'features_dir': trained.get('data', {}).get(
                    'features_dir', cfg['data']['features_dir'])},
                'model': {**cfg['model'], 'feature_type': payload.get('feature_type', 'pooled')}}
    if data is None:
        from src.data.hf import load_cub
        data = load_cub(cfg, (HF_SPLIT[split],))
    features, captions, meta = load_caption_split(eval_cfg, split, data)
    if meta['architecture'] != payload['encoder']['architecture'] or int(features.shape[-1]) != payload['feature_dim']:
        raise ValueError(f"The {split} cache in {eval_cfg['data']['features_dir']} comes from "
                         f"{meta['architecture']!r}, but the decoder was trained on "
                         f"{payload['encoder']['architecture']!r} features")

    hypotheses = generate_captions(decoder, features, vocab, method, beam_size, max_len,
                                   int(cfg['data'].get('batch_size', 64)), device, no_repeat)
    references = [[tokenize(c) for c in group] for group in captions]
    scores = bleu(references, hypotheses)
    scores['rouge_l'] = rouge_l(references, hypotheses)

    hf = data[HF_SPLIT[split]]
    names = hf['file_name'] if 'file_name' in hf.column_names else None   # column read: no image decoding
    frame = pd.DataFrame({
        'hf_row': meta['ids'],
        'file_name': [names[int(r)] for r in meta['ids']] if names is not None else None,
        'generated': [' '.join(h) for h in hypotheses],
        'rouge_l': [rouge_l([refs], [hyp]) for refs, hyp in zip(references, hypotheses)],
        'references': [' | '.join(group) for group in captions]})

    # how varied and how long the generated captions are, next to the references
    counts = Counter(frame['generated'])
    ref_lengths = [len(r) for group in references for r in group]
    analysis = {'mean_length': float(np.mean([len(h) for h in hypotheses])),
                'reference_mean_length': float(np.mean(ref_lengths)),
                'unique_captions': len(counts), 'unique_caption_share': len(counts) / len(frame),
                'most_common_caption': counts.most_common(1)[0][0], 'most_common_caption_images': counts.most_common(1)[0][1],
                'distinct_words_used': len({w for h in hypotheses for w in h}), 'vocab_size': len(vocab),
                'unk_share': sum(h.count('<unk>') for h in hypotheses) / max(1, sum(len(h) for h in hypotheses))}

    name = f'{checkpoint.stem}_{method}' + (f'{beam_size}' if method == 'beam' else '')
    name += '_validation' if split == 'validation' else ''
    out = output_dir(cfg, 'caption', 'evaluation', name)
    frame.to_csv(out / f'{split}_captions.csv', index=False)
    ranked = frame.sort_values('rouge_l', kind='stable')
    k = min(examples_per_group, len(frame))
    figures = {'best_examples': _example_figure(hf, ranked.tail(k).iloc[::-1], captions, out / 'best_examples.png'),
               'worst_examples': _example_figure(hf, ranked.head(k), captions, out / 'worst_examples.png')}
    from src.visualization.generation import plot_caption_lengths
    figures['caption_lengths'] = plot_caption_lengths(hypotheses, references, out / 'caption_lengths.png')

    summary = {'task': 'caption', 'split': split, 'checkpoint': _relative(checkpoint), 'decoder': payload['decoder'],
               'feature_type': payload.get('feature_type', 'pooled'), 'encoder': meta['architecture'],
               'method': method, 'beam_size': beam_size if method == 'beam' else None, 'max_len': max_len,
               'no_repeat_ngram': no_repeat, 'selected_on': payload.get('selected_on', 'bleu4'),
               'best_val_loss': payload.get('best_val_loss'),
               'images': len(frame), 'images_dropped': meta['images_dropped'], **scores, **analysis,
               'best_val_bleu4': payload.get('best_val_bleu4'), 'split_sha256': payload.get('split_sha256'),
               **{key: _relative(path) for key, path in figures.items()}}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary
