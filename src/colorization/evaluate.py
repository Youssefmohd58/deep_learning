"""Test-split evaluation and best/worst colourization examples (Member 2, task 2.6)."""
from __future__ import annotations

import heapq
import json
from pathlib import Path

import pandas as pd
import torch

from src.colorization.data import ColorizationDataset, to_rgb
from src.data.hf import load_cub
from src.data.loaders import make_loader
from src.evaluation.generation_metrics import psnr_from_sse, ssim
from src.colorization.model import ColorizationUNet, normalized_input_to_luminance
from src.colorization.reporting import portable_path
from src.utils.config import output_dir, project_path
from src.utils.seed import get_device


def _save_examples(best, worst, path: Path) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    records = [('Best', row) for row in reversed(best)] + [('Worst', row) for row in worst]
    fig, axes = plt.subplots(len(records), 3, figsize=(9, 3 * len(records)), squeeze=False)
    for axrow, (label, sample) in zip(axes, records):
        gray, prediction, target = sample['images']
        axrow[0].imshow(gray, cmap='gray', vmin=0, vmax=1)
        axrow[1].imshow(prediction)
        axrow[2].imshow(target)
        axrow[0].set_ylabel(f'{label}\n#{sample["row_index"]}\nPSNR {sample["psnr"]:.1f} dB', fontsize=9)
        for ax, title in zip(axrow, ('Grayscale input', 'Predicted', 'Ground truth')):
            ax.set_title(title)
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def evaluate_colorization(cfg: dict, checkpoint, data: dict | None = None,
                          device=None, examples_per_group: int = 4) -> dict:
    """Score one selected checkpoint once on the official test split and save examples."""
    device = torch.device(device) if device is not None else get_device()
    checkpoint = project_path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Colorization checkpoint not found: {checkpoint}')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if payload.get('format') != 'cub200-colorization-v1':
        raise ValueError(f'{checkpoint} is not a supported colourization checkpoint')

    image_size = int(payload['image_size'])
    model = ColorizationUNet(encoder=payload['encoder'], pretrained=False, freeze_encoder=True)
    model.load_state_dict(payload['model_state_dict'], strict=True)
    model.to(device).eval()

    if data is None:
        data = load_cub(cfg, ('test',))
    test_split = data['test']
    dataset = ColorizationDataset(test_split, list(range(len(test_split))), image_size=image_size, train=False)
    loader = make_loader(dataset, int(cfg['data'].get('batch_size', 8)), False,
                         int(cfg['data'].get('num_workers', 0)), int(cfg.get('seed', 42)))

    rows, best, worst = [], [], []
    ssim_sum = 0.0
    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    value_count = 0
    offset = 0
    for x, target_ab in loader:
        x = x.to(device, non_blocking=True)
        target_ab = target_ab.to(device, non_blocking=True)
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            pred_ab = model(x).float()
            luminance = normalized_input_to_luminance(x)
            pred_rgb = to_rgb(luminance, pred_ab).clamp(0, 1)
            target_rgb = to_rgb(luminance, target_ab.float()).clamp(0, 1)

        batch_size = len(x)
        error = pred_rgb - target_rgb
        absolute_error_sum += float(error.abs().sum())
        squared_error_sum += float(error.square().sum())
        value_count += error.numel()
        ssim_sum += ssim(pred_rgb, target_rgb) * batch_size
        per_image_mae = (pred_rgb - target_rgb).abs().mean(dim=(1, 2, 3))
        per_image_mse = (pred_rgb - target_rgb).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
        per_image_psnr = -10 * torch.log10(per_image_mse)
        for j in range(batch_size):
            score = {'psnr': float(per_image_psnr[j]), 'mae': float(per_image_mae[j])}
            row_index = offset + j
            rows.append({'row_index': row_index, **score})
            sample = {'row_index': row_index, **score,
                      'images': (luminance[j, 0].detach().cpu().numpy() / 100,
                                 pred_rgb[j].permute(1, 2, 0).detach().cpu().numpy(),
                                 target_rgb[j].permute(1, 2, 0).detach().cpu().numpy())}
            heapq.heappush(best, (score['psnr'], row_index, sample))
            if len(best) > examples_per_group:
                heapq.heappop(best)
            heapq.heappush(worst, (-score['psnr'], row_index, sample))
            if len(worst) > examples_per_group:
                heapq.heappop(worst)
        offset += batch_size
    if not rows:
        raise ValueError('Official test split yielded no colorization batches')

    frame = pd.DataFrame(rows)
    summary = {'task': 'colorization', 'checkpoint': portable_path(checkpoint),
               'encoder': payload['encoder'], 'image_size': image_size, 'test_images': len(frame),
               'psnr_rgb': psnr_from_sse(squared_error_sum, value_count),
               'psnr_aggregation': 'dataset-wide pooled RGB MSE',
               'mae_rgb': absolute_error_sum / value_count,
               'ssim_rgb': ssim_sum / len(frame), 'split_sha256': payload.get('split_sha256')}
    out = output_dir(cfg, 'colorization', 'evaluation', checkpoint.stem)
    frame.to_csv(out / 'test_metrics.csv', index=False)
    figure = _save_examples([x[2] for x in best], [x[2] for x in sorted(worst, reverse=True)],
                            out / 'best_worst_examples.png')
    summary['examples_figure'] = portable_path(figure)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary
