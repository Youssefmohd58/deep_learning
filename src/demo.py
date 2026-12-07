"""End-to-end demo: one photo -> species, colourised grayscale copy, caption. Owner: Member 3 (task 3.9).

    python -m src.cli demo --image bird.jpg
    python -m src.cli demo --image photos/                    # every image in a folder

For each photo it saves one figure (outputs/demo/<photo>.png) and one JSON file with
* the top-5 species from the Milestone 1 classifier (EfficientNet-B0 by default),
* the grayscale copy coloured by Member 2's U-Net (colorize, task 2.8),
* a caption from the captioning decoder (load_captioner / caption_image, task 3.4).
The three models are loaded once, so a folder of photos runs quickly for the video (task 4.4).
Any of the three can be switched off with an empty path (e.g. --colorizer ""), which keeps the
demo usable while a checkpoint is still being trained.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

DEFAULTS = {'classifier': 'checkpoints/efficientnet_b0_best.pt',
            'colorizer': 'checkpoints/colorization_best.pt',
            'captioner': 'checkpoints/caption_lstm_best.pt'}
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


@dataclass
class DemoModels:
    device: torch.device
    classifier: object = None          # registry.LoadedModel
    colorizer: tuple | None = None     # (ColorizationUNet, image_size)
    captioner: object = None           # inference.Captioner
    names: dict = field(default_factory=dict)


def load_models(classifier=DEFAULTS['classifier'], colorizer=DEFAULTS['colorizer'],
                captioner=DEFAULTS['captioner'], device=None, class_names=None) -> DemoModels:
    """Load every model whose path is given (None or '' skips it); at least one is needed."""
    from src.utils.config import project_path
    from src.utils.seed import get_device

    if not any((classifier, colorizer, captioner)):
        raise ValueError('The demo needs at least one of the classifier, colorizer and captioner')
    device = torch.device(device) if device is not None else get_device()
    models = DemoModels(device=device)
    if classifier:
        from src.models.registry import load_checkpoint
        models.classifier = load_checkpoint(project_path(classifier), device, fallback_class_names=class_names)
        models.classifier.model.eval()
        models.names['classifier'] = str(classifier)
    if colorizer:
        from src.colorization.model import load_colorizer
        models.colorizer = load_colorizer(colorizer, device)
        models.names['colorizer'] = str(colorizer)
    if captioner:
        from src.captioning.inference import load_captioner
        models.captioner = load_captioner(captioner, device)
        models.names['captioner'] = str(captioner)
    return models


@torch.inference_mode()
def top_species(loaded, image, k: int = 5) -> list[dict]:
    """Top-k species with probabilities, exactly like `predict --task classification`."""
    from src.data.transforms import build_transform

    x = build_transform(loaded.image_size, train=False)(image.convert('RGB')).unsqueeze(0)
    probs = loaded.model(x.to(next(loaded.model.parameters()).device)).softmax(1)[0]
    conf, ids = probs.topk(min(k, probs.numel()))
    return [{'rank': r + 1, 'species': loaded.class_names[int(i)], 'probability': float(p)}
            for r, (p, i) in enumerate(zip(conf.cpu(), ids.cpu()))]


def describe(models: DemoModels, image, top_k: int = 5, method: str = 'beam', beam_size: int = 3,
             max_len: int = 30) -> dict:
    """All results for one PIL image: {'species': [...], 'colorized': PIL or None, 'caption': str or None}."""
    image = image.convert('RGB')
    result = {'species': None, 'colorized': None, 'caption': None, 'seconds': {}}
    if models.classifier is not None:
        tick = time.perf_counter()
        result['species'] = top_species(models.classifier, image, top_k)
        result['seconds']['classifier'] = time.perf_counter() - tick
    if models.colorizer is not None:
        from src.colorization.model import colorize
        tick = time.perf_counter()
        model, size = models.colorizer
        result['colorized'] = colorize(model, image, image_size=size, device=models.device)
        result['seconds']['colorizer'] = time.perf_counter() - tick
    if models.captioner is not None:
        from src.captioning.inference import caption_image
        tick = time.perf_counter()
        result['caption'] = caption_image(models.captioner, image, method=method, beam_size=beam_size, max_len=max_len)
        result['seconds']['captioner'] = time.perf_counter() - tick
    return result


def plot_demo(image, result: dict, path, title: str | None = None) -> Path:
    """One figure: photo | grayscale input | colourised (top row); top-5 species and caption (bottom)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from textwrap import fill

    image = image.convert('RGB')
    fig = plt.figure(figsize=(12, 6.6))
    grid = fig.add_gridspec(2, 3, height_ratios=(2.6, 2), hspace=0.3, wspace=0.08)
    panels = [(image, 'Input photo'), (image.convert('L'), 'Grayscale copy (colouriser input)'),
              (result['colorized'], 'Colourised by our U-Net')]
    for col, (picture, label) in enumerate(panels):
        ax = fig.add_subplot(grid[0, col])
        ax.set_axis_off()
        if picture is None:
            ax.text(0.5, 0.5, 'colouriser not loaded', ha='center', va='center', color='grey')
            continue
        ax.imshow(picture, cmap='gray' if picture.mode == 'L' else None)
        ax.set_title(label, fontsize=11)

    ax = fig.add_subplot(grid[1, :2])
    if result['species']:
        species = result['species'][::-1]
        ax.barh([s['species'] for s in species], [100 * s['probability'] for s in species], color='#4C72B0')
        for y, s in enumerate(species):
            ax.text(100 * s['probability'] + 1, y, f'{s["probability"]:.1%}', va='center', fontsize=9)
        ax.set_xlim(0, 110)
        ax.set_xlabel('Probability (%)')
        ax.set_title(f'Top-{len(species)} species', fontsize=11)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    else:
        ax.set_axis_off()
        ax.text(0.5, 0.5, 'classifier not loaded', ha='center', va='center', color='grey')

    ax = fig.add_subplot(grid[1, 2])
    ax.set_axis_off()
    caption = result['caption'] if result['caption'] is not None else 'captioner not loaded'
    ax.text(0, 0.95, 'Generated caption', fontsize=11, fontweight='bold', va='top', transform=ax.transAxes)
    ax.text(0, 0.78, fill(f'"{caption}"', 38), fontsize=11, va='top', transform=ax.transAxes,
            color='black' if result['caption'] is not None else 'grey')
    if title:
        fig.suptitle(title, fontsize=13)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path


def image_paths(inputs) -> list[Path]:
    """Files and folders (all images inside, sorted) -> image files."""
    paths = []
    for item in inputs:
        item = Path(item)
        if item.is_dir():
            paths += sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        elif item.is_file():
            paths.append(item)
        else:
            raise FileNotFoundError(f'Image not found: {item}')
    if not paths:
        raise FileNotFoundError(f'No images found in {[str(i) for i in inputs]}')
    return paths


def run_demo(images, out_dir, models: DemoModels | None = None, top_k: int = 5, method: str = 'beam',
             beam_size: int = 3, max_len: int = 30, **load_kwargs) -> list[dict]:
    """Describe every image, save <out_dir>/<name>.png and .json, and return the JSON records."""
    from PIL import Image

    models = models or load_models(**load_kwargs)
    out_dir = Path(out_dir)
    records = []
    for path in image_paths(images):
        image = Image.open(path)
        result = describe(models, image, top_k, method, beam_size, max_len)
        top = result['species'][0] if result['species'] else None
        title = f'{path.name}: ' + (f'{top["species"]} ({top["probability"]:.0%})' if top else 'species not predicted')
        figure = plot_demo(image, result, out_dir / f'{path.stem}.png', title)
        record = {'image': str(path), 'figure': str(figure), 'species': result['species'],
                  'caption': result['caption'], 'decoding': {'method': method, 'beam_size': beam_size},
                  'models': models.names, 'seconds': result['seconds']}
        if result['colorized'] is not None:
            colour_path = out_dir / f'{path.stem}_colorized.png'
            result['colorized'].save(colour_path)
            record['colorized'] = str(colour_path)
        (out_dir / f'{path.stem}.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        records.append(record)
        line = f'{path.name}: '
        if top:
            line += f'{top["species"]} ({top["probability"]:.1%}) | '
        print(line + (f'"{result["caption"]}"' if result['caption'] is not None else '') + f' -> {figure}', flush=True)
    return records
