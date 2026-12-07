"""Captioning benchmark: an open-source captioner, zero-shot, on our test images. Owner: Member 3
(task 3.7); run by Member 2 on the full test split.

    python -m src.captioning.benchmark                       # BLIP base, all 5,794 test images
    python -m src.captioning.benchmark --max-images 50       # quick pipeline check

Default model: BLIP (Li et al., 2022), Salesforce/blip-image-captioning-base from the Hugging
Face hub, trained on web image-text pairs and COCO, never on CUB. It is scored exactly like our
models (src.captioning.evaluate): same test images, same cleaned and typo-corrected
references, its output tokenised with our tokenizer, same BLEU-1..4 and ROUGE-L code.

What to expect and why it matters for the report: BLIP writes fluent but generic captions
("a small bird sitting on a branch"), while the CUB references describe colours and body
parts ("this bird has a yellow belly and black wings"), so its scores show how much of our
models' score comes from learning the CUB description style. The optional --prompt (for example
"a bird with") starts every caption with given words, BLIP's conditional captioning mode.

The model weights download on first use (about 1 GB) and are not saved in the repo.
"""
from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch

from src.captioning.vocab import tokenize
from src.data.captions import clean_captions, split_captions
from src.evaluation.generation_metrics import bleu, rouge_l
from src.utils.config import output_dir
from src.utils.seed import get_device

DEFAULT_MODEL = 'Salesforce/blip-image-captioning-base'


def load_blip(model_name: str = DEFAULT_MODEL, device='cpu', num_beams: int = 3, max_new_tokens: int = 30,
              prompt: str | None = None):
    """A function list[PIL image] -> list[str] that captions a batch with a Hugging Face BLIP model."""
    try:
        from transformers import BlipForConditionalGeneration, BlipProcessor
    except ImportError as exc:
        raise RuntimeError('The captioning benchmark needs the transformers package: '
                           'python -m pip install -r requirements.txt') from exc
    device = torch.device(device)
    dtype = torch.float16 if device.type == 'cuda' else torch.float32
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()

    @torch.inference_mode()
    def caption(images):
        kwargs = {'text': [prompt] * len(images)} if prompt else {}
        inputs = processor(images=images, return_tensors='pt', **kwargs).to(device)
        inputs['pixel_values'] = inputs['pixel_values'].to(dtype)
        ids = model.generate(**inputs, num_beams=num_beams, max_new_tokens=max_new_tokens)
        return [text.strip() for text in processor.batch_decode(ids, skip_special_tokens=True)]

    return caption


def benchmark_captioner(cfg: dict, model_name: str = DEFAULT_MODEL, data: dict | None = None, device=None,
                        max_images: int | None = None, batch_size: int = 16, num_beams: int = 3,
                        prompt: str | None = None, captioner=None, examples_per_group: int = 6) -> dict:
    """Caption the test images with an off-the-shelf model and score them with our metrics.

    captioner: a function list[PIL image] -> list[str]; built from model_name when None
    (tests pass a fake one, so no download is needed).
    """
    from src.captioning.evaluate import _example_figure
    from src.captioning.train import _relative
    from src.visualization.generation import plot_caption_lengths

    device = torch.device(device) if device is not None else get_device()
    if data is None:
        from src.data.hf import load_cub
        data = load_cub(cfg, ('test',))
    hf = data['test']
    # same images and references as evaluate_captioning: every test row with at least one caption
    descriptions = hf['description']
    rows, captions = [], []
    for i, description in enumerate(descriptions):
        group = clean_captions(split_captions(description))[0]
        if group:
            rows.append(i)
            captions.append(group)
    if max_images is not None:
        rows, captions = rows[:int(max_images)], captions[:int(max_images)]
    if not rows:
        raise ValueError('No test images with captions to benchmark')
    if captioner is None:
        captioner = load_blip(model_name, device, num_beams, int(cfg['data'].get('max_caption_len', 30)), prompt)

    started, generated = time.perf_counter(), []
    for start in range(0, len(rows), batch_size):
        images = [hf[r]['image'].convert('RGB') for r in rows[start:start + batch_size]]
        generated += captioner(images)
        print(f'captioned {len(generated)}/{len(rows)} images', end='\r', flush=True)
    print(flush=True)
    seconds = time.perf_counter() - started

    hypotheses = [tokenize(text) for text in generated]
    references = [[tokenize(c) for c in group] for group in captions]
    scores = bleu(references, hypotheses)
    scores['rouge_l'] = rouge_l(references, hypotheses)
    names = hf['file_name'] if 'file_name' in hf.column_names else None
    frame = pd.DataFrame({'hf_row': rows,
                          'file_name': [names[r] for r in rows] if names is not None else None,
                          'generated': [' '.join(h) for h in hypotheses], 'raw_output': generated,
                          'rouge_l': [rouge_l([refs], [hyp]) for refs, hyp in zip(references, hypotheses)],
                          'references': [' | '.join(group) for group in captions]})

    slug = model_name.split('/')[-1] + ('_prompt' if prompt else '')
    out = output_dir(cfg, 'caption', 'benchmark', slug)
    frame.to_csv(out / 'test_captions.csv', index=False)
    ranked = frame.sort_values('rouge_l', kind='stable')
    k = min(examples_per_group, len(frame))
    figures = {'best_examples': _example_figure(hf, ranked.tail(k).iloc[::-1], captions, out / 'best_examples.png'),
               'worst_examples': _example_figure(hf, ranked.head(k), captions, out / 'worst_examples.png'),
               'caption_lengths': plot_caption_lengths(hypotheses, references, out / 'caption_lengths.png')}
    counts = Counter(frame['generated'])
    summary = {'benchmark': model_name, 'zero_shot': True, 'prompt': prompt, 'num_beams': num_beams,
               'split': 'test', 'images': len(frame), 'full_test_split': max_images is None, **scores,
               'mean_length': float(np.mean([len(h) for h in hypotheses])),
               'reference_mean_length': float(np.mean([len(r) for g in references for r in g])),
               'unique_caption_share': len(counts) / len(frame),
               'most_common_caption': counts.most_common(1)[0][0],
               'seconds_per_image': seconds / len(frame), 'device': str(device),
               **{key: _relative(path) for key, path in figures.items()}}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def main(argv=None) -> None:
    import argparse
    from src.utils.config import load_config

    parser = argparse.ArgumentParser(description='Zero-shot captioning benchmark on the CUB test split.')
    parser.add_argument('--config', default='configs/caption.yaml')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='Hugging Face BLIP captioning model')
    parser.add_argument('--max-images', type=int, help='small subset for a quick check; omit for all test images')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--num-beams', type=int, default=3)
    parser.add_argument('--prompt', help='optional caption start, e.g. "a bird with"')
    args = parser.parse_args(argv)
    if args.max_images is not None and args.max_images <= 0:
        parser.error('--max-images must be positive')
    summary = benchmark_captioner(load_config(args.config), args.model, max_images=args.max_images,
                                  batch_size=args.batch_size, num_beams=args.num_beams, prompt=args.prompt)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
