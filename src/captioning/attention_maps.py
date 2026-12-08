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

Colour scale (--scale): `relative` (default) stretches each map to its own range, which shows
where a word looks but not how strongly; `absolute` gives every panel the same scale, from the
even split 1/49 to --vmax, so nearly even attention looks nearly clear. Figures can be drawn
again from the saved JSON files without the model:

    python -m src.cli attention-map --redraw outputs/caption/attention_maps --scale absolute --vmax 0.3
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


SCALES = ('relative', 'absolute')


def upsample(attention: torch.Tensor, size: tuple[int, int], scale: str = 'relative',
             vmax: float | None = None) -> np.ndarray:
    """[side, side] weights -> smooth [H, W] map in [0, 1] for drawing over the photo.

    relative: every map is stretched from its own weakest to its strongest cell, which shows
        where a word looks but hides how strongly: an almost even map looks as sharp as a
        focused one.
    absolute: the same colour means the same weight in every panel. 0 is the even split 1/N
        (a cell that gets no more than its fair share is not tinted) and 1 is vmax.
    """
    if scale not in SCALES:
        raise ValueError(f'scale must be one of {SCALES}, got {scale!r}')
    up = F.interpolate(attention[None, None].float(), size=size, mode='bilinear', align_corners=False)[0, 0]
    if scale == 'relative':
        up = up - up.min()
        return (up / up.max().clamp(min=1e-12)).numpy()
    even = 1.0 / attention.numel()
    if vmax is None or vmax <= even:
        raise ValueError(f'absolute scale needs vmax above the even split {even:.4f}')
    return ((up - even) / (vmax - even)).clamp(0, 1).numpy()


def plot_attention(trace: AttentionTrace, path, title: str | None = None, cols: int = 5,
                   scale: str = 'relative', vmax: float | None = None) -> Path:
    """Grid of panels: the encoder's crop with the full caption, then one heatmap per word.

    scale='absolute' puts every panel on one colour scale, from the even split 1/N to vmax
    (default: the strongest weight in this caption, so pass the same vmax to compare figures).
    Each panel title gives the word's gate and its strongest weight either way.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from textwrap import fill

    cols = max(1, int(cols))
    rows = math.ceil((len(trace.words) + 1) / cols)
    cells = trace.maps[0].numel() if len(trace.maps) else 49
    even = 1.0 / cells
    if scale == 'absolute' and vmax is None:
        vmax = max(float(trace.maps.max()) if len(trace.maps) else 0.0, 2 * even)
    fig, axes = plt.subplots(rows, cols, figsize=(2.5 * cols, 3.0 * rows + 0.8), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    h, w = trace.view.shape[:2]
    axes[0, 0].imshow(trace.view)
    axes[0, 0].set_title('encoder input', fontsize=10)
    colours = plt.get_cmap('jet')
    for i, (word, attention, gate) in enumerate(zip(trace.words, trace.maps, trace.gates), start=1):
        ax = axes.flat[i]
        heat = upsample(attention, (h, w), scale, vmax)
        overlay = colours(heat)
        overlay[..., 3] = 0.6 * heat              # only the attended region is tinted; the rest stays clear
        ax.imshow(trace.view)
        ax.imshow(overlay)
        ax.set_title(f'{word}\ngate {gate:.2f} | max {float(attention.max()):.3f}', fontsize=9)
    heading = fill(f'"{trace.caption}"', 25 * cols)
    if scale == 'absolute':
        note = f'colour: attention weight from the even split 1/{cells} = {even:.3f} (clear) to {vmax:.3f} (red)'
    else:
        note = f'colour: each map stretched to its own range (even split 1/{cells} = {even:.3f})'
    fig.suptitle('\n'.join(filter(None, (title, heading, note))), fontsize=11)
    fig.subplots_adjust(wspace=0.05, hspace=0.35, top=1 - 1.1 / fig.get_figheight(), right=0.9)
    if scale == 'absolute':
        bar = fig.colorbar(ScalarMappable(Normalize(even, vmax), colours), cax=fig.add_axes([0.92, 0.15, 0.012, 0.6]))
        bar.set_label('attention weight', fontsize=9)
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
    return {'caption': trace.caption, 'grid': [side, side], 'image_size': int(trace.view.shape[0]), 'words': words}


def trace_from_record(record: dict, image, image_size: int | None = None) -> AttentionTrace:
    """Rebuild a trace from a saved JSON record and its photo, without the checkpoint or a GPU."""
    from src.data.transforms import build_transform, denormalize

    size = int(image_size or record.get('image_size') or 224)
    words = record['words']
    maps = (torch.tensor([w['attention'] for w in words], dtype=torch.float32) if words
            else torch.zeros(0, *record['grid']))
    return AttentionTrace(words=[w['word'] for w in words], maps=maps, gates=[w['gate'] for w in words],
                          view=denormalize(build_transform(size, train=False)(image.convert('RGB'))))


def redraw_attention_maps(folder, out_dir=None, scale: str = 'absolute', vmax: float | None = None,
                          cols: int = 5, image_size: int | None = None) -> list[Path]:
    """Draw the figures again from the JSON files a run saved in `folder` (no model needed).

    Writes <out_dir>/<photo>_<scale>.png (out_dir defaults to folder). With scale='absolute' and
    no vmax, one vmax is shared by every figure in the folder: its strongest weight.
    """
    from PIL import Image

    from src.utils.config import project_path

    folder = project_path(folder)
    records = {p: json.loads(p.read_text(encoding='utf-8')) for p in sorted(folder.glob('*.json'))}
    if not records:
        raise FileNotFoundError(f'No attention-map JSON files in {folder}')
    if scale == 'absolute' and vmax is None:
        even = min(1.0 / (r['grid'][0] * r['grid'][1]) for r in records.values())
        vmax = max([2 * even] + [w['peak_weight'] for r in records.values() for w in r['words']])
    out_dir = project_path(out_dir) if out_dir else folder
    figures = []
    for path, record in records.items():
        photo = project_path(str(record['image']).replace('\\', '/'))
        trace = trace_from_record(record, Image.open(photo), image_size)
        figures.append(plot_attention(trace, out_dir / f'{path.stem}_{scale}.png', title=photo.name, cols=cols,
                                      scale=scale, vmax=vmax))
        print(f'{photo.name} -> {figures[-1]}', flush=True)
    return figures


def run_attention_maps(images, out_dir=DEFAULT_OUT_DIR, checkpoint=DEFAULT_CHECKPOINT, device=None,
                       max_len: int = 30, cols: int = 5, captioner=None, scale: str = 'relative',
                       vmax: float | None = None) -> list[dict]:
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
        figure = plot_attention(trace, out_dir / f'{path.stem}.png', title=path.name, cols=cols,
                                scale=scale, vmax=vmax)
        record = {'image': str(path), 'figure': str(figure), 'checkpoint': str(checkpoint), **trace_record(trace)}
        (out_dir / f'{path.stem}.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        records.append(record)
        print(f'{path.name}: "{trace.caption}" -> {figure}', flush=True)
    return records
