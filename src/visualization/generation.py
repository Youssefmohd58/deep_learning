"""Save qualitative evaluation figures for colourisation and captioning."""
from __future__ import annotations

from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt

from src.captioning.vocab import tokenize
from src.colorization.data import to_rgb


def _save(fig, path):
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches='tight')
    finally:
        plt.close(fig)
    return path


def _image(tensor):
    return tensor.detach().float().cpu().movedim(0, -1).clamp(0, 1).numpy()


def plot_colorization_grid(lightness, predicted_ab, target_ab, path):
    """Save an N × 3 grid from batched, unscaled L and model-scaled ab tensors."""
    inputs = to_rgb(lightness, predicted_ab.new_zeros(predicted_ab.shape))
    predicted = to_rgb(lightness, predicted_ab)
    targets = to_rgb(lightness, target_ab)
    count = len(inputs)
    if not count:
        raise ValueError('Provide at least one colorization example')
    fig, axes = plt.subplots(count, 3, squeeze=False, figsize=(8, 2.7 * count), layout='constrained')
    for axis, title in zip(axes[0], ('Grayscale input', 'Prediction', 'Ground truth')):
        axis.set_title(title)
    for row, images in zip(axes, zip(inputs, predicted, targets)):
        for axis, image in zip(row, images):
            axis.imshow(_image(image))
            axis.set_axis_off()
    return _save(fig, path)


def _caption_text(caption):
    return caption if isinstance(caption, str) else ' '.join(caption)


def _caption_length(caption):
    return len(tokenize(caption)) if isinstance(caption, str) else len(caption)


def plot_caption_cards(images, hypotheses, references, path):
    """Save each image and its captions, supplied as strings or word token lists."""
    if not len(images) or len(images) != len(hypotheses) or len(images) != len(references):
        raise ValueError('Provide equally many images, hypotheses and reference groups')
    cards = []
    heights = []
    for hypothesis, group in zip(hypotheses, references):
        text = 'Generated\n' + fill(_caption_text(hypothesis), 69) + '\n\nReferences\n'
        text += '\n'.join(fill(_caption_text(ref), 67, initial_indent='• ', subsequent_indent='  ') for ref in group)
        cards.append(text)
        heights.append(max(2.0, 0.19 * len(text.splitlines()) + 0.35))
    fig, axes = plt.subplots(len(images), 2, squeeze=False, figsize=(10, sum(heights)),
                             gridspec_kw={'width_ratios': (1, 3), 'height_ratios': heights},
                             layout='constrained')
    for (photo, caption), image, text in zip(axes, images, cards):
        photo.imshow(_image(image))
        photo.set_axis_off()
        caption.text(0, 1, text, va='top', transform=caption.transAxes, fontsize=10)
        caption.set_axis_off()
    return _save(fig, path)


def plot_caption_lengths(hypotheses, references, path):
    """Compare word counts as percentages to account for multiple references per image."""
    generated = [_caption_length(caption) for caption in hypotheses]
    reference = [_caption_length(caption) for group in references for caption in group]
    if not generated or not reference:
        raise ValueError('Provide generated captions and reference captions')
    bins = range(max(*generated, *reference) + 2)
    fig, axis = plt.subplots(figsize=(8, 4), layout='constrained')
    axis.hist(generated, bins=bins, weights=[100 / len(generated)] * len(generated),
              align='left', histtype='step', linewidth=2, label='Generated')
    axis.hist(reference, bins=bins, weights=[100 / len(reference)] * len(reference),
              align='left', histtype='step', linewidth=2, label='Reference')
    axis.set(xlabel='Words per caption', ylabel='Captions (%)')
    axis.legend()
    return _save(fig, path)
