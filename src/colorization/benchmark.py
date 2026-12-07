"""Evaluate the official Zhang et al. ECCV 2016 colorizer on the CUB test set."""
from __future__ import annotations

import heapq
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.colorization.data import ColorizationDataset, lab_to_rgb, to_rgb
from src.data.hf import load_cub
from src.data.loaders import make_loader
from src.evaluation.generation_metrics import psnr_from_sse, ssim
from src.colorization.model import normalized_input_to_luminance
from src.colorization.reporting import portable_path
from src.utils.config import output_dir, project_path
from src.utils.seed import get_device
from src.utils.tracking import NullTracker


REPOSITORY = 'https://github.com/richzhang/colorization'


def _load_zhang_api():
    """Load upstream inference helpers from the optional third_party checkout."""
    local_repo = project_path('third_party/colorization')
    if local_repo.is_dir() and str(local_repo) not in sys.path:
        sys.path.insert(0, str(local_repo))
    try:
        from colorizers import eccv16, postprocess_tens, preprocess_img
    except ImportError as exc:
        raise RuntimeError(
            'Zhang benchmark dependency is missing. Clone the official repository into '
            f'{local_repo} (`git clone {REPOSITORY} third_party/colorization`) and install its '
            'scikit-image and IPython requirements. The pretrained weights download on first use.'
        ) from exc
    return eccv16, preprocess_img, postprocess_tens


def benchmark_zhang(cfg: dict, tracker=None, data: dict | None = None,
                    device=None, max_images: int | None = None) -> dict:
    """Run Zhang ECCV16 inference on the official test images and score RGB outputs.

    Set ``max_images`` only for a quick pipeline check. The report benchmark should use
    the full official test split and the same RGB PSNR, MAE, and SSIM functions as our model.
    """
    tracker = tracker or NullTracker()
    device = torch.device(device) if device is not None else get_device()
    eccv16, preprocess_img, postprocess_tens = _load_zhang_api()
    colorizer = eccv16(pretrained=True).to(device).eval()

    if data is None:
        data = load_cub(cfg, ('test',))
    test_split = data['test']
    count = min(len(test_split), int(max_images)) if max_images is not None else len(test_split)
    size = int(cfg['data'].get('image_size', 224))
    dataset = ColorizationDataset(test_split, list(range(count)), image_size=size, train=False)
    loader = make_loader(dataset, int(cfg['data'].get('batch_size', 8)), False,
                         int(cfg['data'].get('num_workers', 0)), int(cfg.get('seed', 42)))

    rows, best, worst = [], [], []
    ssim_sum = 0.0
    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    value_count = 0
    offset = 0
    with tracker.run('benchmark_zhang_eccv16', tags={'task': 'colorization', 'benchmark': 'Zhang ECCV16'}):
        tracker.log_params({'benchmark.repository': REPOSITORY, 'benchmark.model': 'ECCV 2016 pretrained',
                            'benchmark.images': count, 'data.image_size': size, 'device': str(device)})
        for x, target_ab in loader:
            x = x.to(device, non_blocking=True)
            target_ab = target_ab.to(device, non_blocking=True)
            L = normalized_input_to_luminance(x)
            # Upstream expects RGB uint8, converts it to Lab, and resizes its L channel to 256px.
            gray_rgb = torch.stack([
                lab_to_rgb(torch.cat((L[j], L.new_zeros(2, *L.shape[-2:])), dim=0))
                for j in range(len(x))
            ])
            originals, resized = [], []
            for gray in gray_rgb:
                rgb8 = (gray.permute(1, 2, 0).detach().cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
                l_orig, l_resized = preprocess_img(rgb8, HW=(256, 256))
                originals.append(l_orig)
                resized.append(l_resized)
            l_orig = torch.cat(originals, dim=0)
            l_resized = torch.cat(resized, dim=0).to(device)
            with torch.inference_mode():
                # Upstream ECCV16 weights overflow on some images under FP16 autocast.
                pred_ab = colorizer(l_resized).float()
            pred_rgb = torch.stack([
                torch.from_numpy(postprocess_tens(l_orig[j:j + 1], pred_ab[j:j + 1].detach().cpu()))
                    .permute(2, 0, 1).float()
                for j in range(len(x))
            ]).to(device)
            target_rgb = torch.stack([
                to_rgb(l_orig[j].to(device), target_ab[j]).clamp(0, 1)
                for j in range(len(x))
            ])

            batch = len(x)
            error = pred_rgb - target_rgb
            absolute_error_sum += float(error.abs().sum())
            squared_error_sum += float(error.square().sum())
            value_count += error.numel()
            ssim_sum += ssim(pred_rgb, target_rgb) * batch
            per_image_mae = (pred_rgb - target_rgb).abs().mean(dim=(1, 2, 3))
            per_image_mse = (pred_rgb - target_rgb).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
            per_image_psnr = -10 * torch.log10(per_image_mse)
            for j in range(batch):
                score = {'psnr': float(per_image_psnr[j]), 'mae': float(per_image_mae[j])}
                row_index = offset + j
                rows.append({'row_index': row_index, **score})
                sample = {'row_index': row_index, **score,
                          'images': (l_orig[j, 0].detach().cpu().numpy() / 100,
                                     pred_rgb[j].permute(1, 2, 0).detach().cpu().numpy(),
                                     target_rgb[j].permute(1, 2, 0).detach().cpu().numpy())}
                heapq.heappush(best, (score['psnr'], row_index, sample))
                if len(best) > 4:
                    heapq.heappop(best)
                heapq.heappush(worst, (-score['psnr'], row_index, sample))
                if len(worst) > 4:
                    heapq.heappop(worst)
            offset += batch

        if not rows:
            raise ValueError('CUB test split yielded no benchmark samples')
        frame = pd.DataFrame(rows)
        summary = {'benchmark': 'Zhang ECCV16', 'repository': REPOSITORY,
                   'model': 'pretrained colorizers.eccv16', 'images_scored': len(frame),
                   'full_test_split': len(frame) == len(test_split), 'image_size': size,
                   'psnr_rgb': psnr_from_sse(squared_error_sum, value_count),
                   'psnr_aggregation': 'dataset-wide pooled RGB MSE',
                   'mae_rgb': absolute_error_sum / value_count,
                   'ssim_rgb': ssim_sum / len(frame)}
        out = output_dir(cfg, 'colorization', 'benchmark', 'zhang_eccv16')
        frame.to_csv(out / 'metrics.csv', index=False)
        from src.colorization.evaluate import _save_examples
        figure = _save_examples([v[2] for v in best], [v[2] for v in sorted(worst, reverse=True)],
                                out / 'best_worst_examples.png')
        summary['examples_figure'] = portable_path(figure)
        (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        tracker.log_metrics({k: summary[k] for k in ('psnr_rgb', 'mae_rgb', 'ssim_rgb')})
        tracker.log_artifact(out / 'metrics.csv')
        tracker.log_artifact(figure)
    return summary


def main() -> None:
    import argparse
    from src.utils.config import load_config

    parser = argparse.ArgumentParser(description='Benchmark Zhang ECCV16 colorization on CUB-200.')
    parser.add_argument('--config', default='configs/colorization.yaml')
    parser.add_argument('--max-images', type=int,
                        help='Optional small subset for a quick pipeline check; omit for all test images.')
    args = parser.parse_args()
    if args.max_images is not None and args.max_images <= 0:
        parser.error('--max-images must be positive')
    summary = benchmark_zhang(load_config(args.config), max_images=args.max_images)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
