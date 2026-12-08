"""Attention maps: where the attention decoder looks for each word. Owner: Member 3 (task 3.5).

    python -m src.cli attention-map --image bird.jpg
    python -m src.cli attention-map --image outputs/demo/test_photos      # every photo in a folder

Before each word, decoder.AttentionDecoder gives the 7x7 grid of encoder cells weights alpha
(49 numbers that sum to 1) and a sigmoid gate that says how much of that image context the
word uses at all. This module captions one photo greedily, exactly like caption_image(...,
method='greedy'), keeps alpha and the mean gate for every generated word, and draws the
weights over the centre crop the encoder saw: one panel per word. A working decoder should
light up the breast for "yellow breast" and the head for "crown" or "bill", and have low
gates for words such as "this", "has" and "and".

For each photo it saves <out_dir>/<photo>.png (the figure) and <photo>.json (the words, the
gates and the 7x7 weights), by default in outputs/caption/attention_maps/.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.captioning.decoder import AttentionDecoder
from src.captioning.generate import _block_repeats
from src.captioning.vocab import END_ID, PAD_ID, START_ID

DEFAULT_CHECKPOINT = 'checkpoints/caption_attention_best.pt'
DEFAULT_OUT_DIR = 'outputs/caption/attention_maps'


@dataclass
class AttentionTrace:
    words: list[str]          # the caption, one entry per generated word
    maps: torch.Tensor        # [words, side, side] attention weights; each map sums to 1
    gates: list[float]        # mean sigmoid gate per word: 0 = ignores the image, 1 = uses it fully
    view: np.ndarray          # HxWx3 image in [0, 1]: the centre crop the encoder saw

    @property
    def caption(self) -> str:
        return ' '.join(self.words)


@torch.inference_mode()
def trace_attention(captioner, image, max_len: int = 30, no_repeat_ngram: int | None = None) -> AttentionTrace:
    """Greedy caption of one PIL image, with the attention weights and gate of every word."""
    from src.data.transforms import denormalize

    decoder = captioner.decoder
    if not isinstance(decoder, AttentionDecoder):
        raise ValueError(f'Attention maps need a checkpoint trained with decoder "attention", '
                         f'this one is a {type(decoder).__name__}')
    if captioner.feature_type != 'grid':
        raise ValueError('Attention maps need grid features (data.feature_type: grid)')
    image = image.convert('RGB')
    features = captioner.features(image)                          # [1, side*side, F]
    side = math.isqrt(features.shape[1])
    if side * side != features.shape[1]:
        raise ValueError(f'Expected a square feature grid, got {features.shape[1]} cells')
    n = int(captioner.generation.get('no_repeat_ngram', 0) if no_repeat_ngram is None else no_repeat_ngram)

    decoder.eval()
    state = decoder.init_state(features)
    token = torch.full((1,), START_ID, dtype=torch.long, device=features.device)
    ids, words, maps, gates = [], [], [], []
    for _ in range(max_len):
        gate = float(torch.sigmoid(decoder.gate(state[0])).mean())   # the gate step() applies to this word
        logits, state = decoder.step(token, state)
        if n and ids:
            logits = _block_repeats(logits.clone(), [ids], n)
        word = int(logits.argmax(dim=-1))
        if word == END_ID:
            break
        ids.append(word)
        if word not in (PAD_ID, START_ID):                         # same words as vocab.decode keeps
            words.append(captioner.vocab.words[word])
            maps.append(decoder.last_attention[0].view(side, side).float().cpu())
            gates.append(gate)
        token = torch.tensor([word], dtype=torch.long, device=features.device)
    maps = torch.stack(maps) if maps else torch.zeros(0, side, side)
    return AttentionTrace(words=words, maps=maps, gates=gates, view=denormalize(captioner.transform(image)))


def upsample(attention: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    """[side, side] weights -> smooth [H, W] map scaled to [0, 1] for drawing over the photo."""
    up = F.interpolate(attention[None, None].float(), size=size, mode='bilinear', align_corners=False)[0, 0]
    up = up - up.min()
    return (up / up.max().clamp(min=1e-12)).numpy()


def plot_attention(trace: AttentionTrace, path, title: str | None = None, cols: int = 5) -> Path:
    """Grid of panels: the encoder's crop with the full caption, then one heatmap per word."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from textwrap import fill

    cols = max(1, int(cols))
    rows = math.ceil((len(trace.words) + 1) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.5 * cols, 2.8 * rows + 0.6), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    h, w = trace.view.shape[:2]
    axes[0, 0].imshow(trace.view)
    axes[0, 0].set_title('encoder input', fontsize=10)
    colours = plt.get_cmap('jet')
    for i, (word, attention, gate) in enumerate(zip(trace.words, trace.maps, trace.gates), start=1):
        ax = axes.flat[i]
        heat = upsample(attention, (h, w))
        overlay = colours(heat)
        overlay[..., 3] = 0.6 * heat              # only the attended region is tinted; the rest stays clear
        ax.imshow(trace.view)
        ax.imshow(overlay)
        ax.set_title(f'{word}  (gate {gate:.2f})', fontsize=10)
    heading = fill(f'"{trace.caption}"', 25 * cols)
    fig.suptitle(f'{title}\n{heading}' if title else heading, fontsize=12)
    fig.subplots_adjust(wspace=0.05, hspace=0.25, top=1 - 0.9 / fig.get_figheight())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    return path


def trace_record(trace: AttentionTrace) -> dict:
    """JSON-friendly summary: per word its gate, the peak grid cell (row, col) and the 7x7 weights."""
    side = trace.maps.shape[-1]
    words = []
    for word, attention, gate in zip(trace.words, trace.maps, trace.gates):
        peak = int(attention.argmax())
        words.append({'word': word, 'gate': round(gate, 4), 'peak_cell': [peak // side, peak % side],
                      'peak_weight': round(float(attention.max()), 4),
                      'attention': [[round(float(v), 4) for v in row] for row in attention]})
    return {'caption': trace.caption, 'grid': [side, side], 'words': words}


def run_attention_maps(images, out_dir=DEFAULT_OUT_DIR, checkpoint=DEFAULT_CHECKPOINT, device=None,
                       max_len: int = 30, cols: int = 5, captioner=None) -> list[dict]:
    """Attention figure and JSON for every photo (files and/or folders); returns the JSON records."""
    from PIL import Image

    from src.captioning.inference import load_captioner
    from src.demo import image_paths
    from src.utils.config import project_path
    from src.utils.seed import get_device

    paths = image_paths(images)
    captioner = captioner or load_captioner(checkpoint, device if device is not None else get_device())
    out_dir = project_path(out_dir)
    records = []
    for path in paths:
        trace = trace_attention(captioner, Image.open(path), max_len=max_len)
        figure = plot_attention(trace, out_dir / f'{path.stem}.png', title=path.name, cols=cols)
        record = {'image': str(path), 'figure': str(figure), 'checkpoint': str(checkpoint), **trace_record(trace)}
        (out_dir / f'{path.stem}.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        records.append(record)
        print(f'{path.name}: "{trace.caption}" -> {figure}', flush=True)
    return records
