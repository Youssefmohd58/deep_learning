"""Train a Lab-space U-Net colouriser with validation-only checkpoint selection."""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from src.colorization.data import ColorizationDataset, to_rgb
from src.colorization.model import ColorizationUNet, normalized_input_to_luminance
from src.colorization.reporting import portable_path
from src.evaluation.generation_metrics import psnr_from_sse
from src.data.hf import load_cub
from src.data.loaders import make_loader
from src.data.split import load_split, stratified_subset
from src.utils.config import checkpoint_dir, output_dir, project_path
from src.utils.seed import get_device, seed_everything
from src.utils.tracking import NullTracker, flatten


def _plain(value):
    return json.loads(json.dumps(value, default=str))


def _epoch(model, loader, device, optimizer=None, scaler=None, image_metrics=True):
    training = optimizer is not None
    model.train(training)
    total = 0
    loss_sum = 0.0
    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    value_count = 0
    criterion = nn.L1Loss()
    with torch.enable_grad() if training else torch.inference_mode():
        for x, target_ab in loader:
            x = x.to(device, non_blocking=True)
            target_ab = target_ab.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                pred_ab = model(x)
                loss = criterion(pred_ab, target_ab)
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch = len(x)
            total += batch
            loss_sum += float(loss.detach()) * batch
            if image_metrics:
                luminance = normalized_input_to_luminance(x)
                pred_rgb = to_rgb(luminance, pred_ab.float()).clamp(0, 1)
                target_rgb = to_rgb(luminance, target_ab.float()).clamp(0, 1)
                error = pred_rgb - target_rgb
                absolute_error_sum += float(error.abs().sum())
                squared_error_sum += float(error.square().sum())
                value_count += error.numel()
    if not total:
        raise ValueError('Colorization DataLoader is empty')
    metrics = {'l1_ab': loss_sum / total}
    if image_metrics:
        metrics['mae_rgb'] = absolute_error_sum / value_count
        metrics['psnr_rgb'] = psnr_from_sse(squared_error_sum, value_count)
    return metrics


def _plot_history(history: pd.DataFrame, path: Path, run_name: str) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history['epoch'], history['train_l1_ab'], label='train')
    axes[0].plot(history['epoch'], history['val_l1_ab'], label='validation')
    axes[0].set(title='L1 loss on Lab a/b', xlabel='Epoch', ylabel='L1')
    axes[0].legend()
    axes[1].plot(history['epoch'], history['val_psnr_rgb'], label='validation PSNR')
    axes[1].set(title='RGB reconstruction', xlabel='Epoch', ylabel='PSNR (dB)')
    axes[1].legend()
    fig.suptitle(run_name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def train_colorization(cfg: dict, tracker=None, run_name: str | None = None) -> dict:
    """Train frozen-encoder then fine-tuned stages; select the checkpoint on validation PSNR."""
    tracker = tracker or NullTracker()
    seed_everything(int(cfg.get('seed', 42)))
    device = get_device()
    d, m, t = cfg['data'], cfg['model'], cfg['training']
    size = int(d.get('image_size', 224))
    batch_size = int(d.get('batch_size', 8))
    checkpoint = project_path(m['encoder_checkpoint']) if m.get('encoder_checkpoint') else None
    if checkpoint is None or not checkpoint.is_file():
        raise FileNotFoundError(
            'The trained Milestone 1 encoder checkpoint is missing. Download the selected checkpoint '
            'from the team Drive into the configured model.encoder_checkpoint path before training.'
        )

    datasets = load_cub(cfg, ('train',))
    train_ids, val_ids, split_sha256 = load_split(cfg, datasets['train']['label'])
    labels = datasets['train']['label']
    train_ids = stratified_subset(train_ids, labels, d.get('max_train_images'), int(cfg.get('seed', 42)))
    val_ids = stratified_subset(val_ids, labels, d.get('max_val_images'), int(cfg.get('seed', 42)))
    try:
        train_ds = ColorizationDataset(datasets['train'], train_ids, image_size=size, train=True)
        val_ds = ColorizationDataset(datasets['train'], val_ids, image_size=size, train=False)
    except NotImplementedError as exc:
        raise RuntimeError('Waiting for Member 1 handoff: implement the Lab colourization dataset first.') from exc
    workers = int(d.get('num_workers', 0))
    train_loader = make_loader(train_ds, batch_size, True, workers, int(cfg.get('seed', 42)))
    val_loader = make_loader(val_ds, batch_size, False, workers, int(cfg.get('seed', 42)))

    model = ColorizationUNet(
        encoder=m.get('encoder', 'efficientnet_b0'), pretrained=bool(m.get('pretrained', True)),
        freeze_encoder=True, encoder_checkpoint=checkpoint,
    ).to(device)
    run_name = run_name or f'colorize_{m.get("encoder", "efficientnet_b0")}_{size}px'
    out = output_dir(cfg, 'colorization', run_name)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    stages = (
        ('frozen', int(t.get('frozen_epochs', 5)), float(t.get('lr', 1e-3)), True),
        ('finetune', int(t.get('finetune_epochs', 5)), float(t.get('finetune_lr', 1e-4)), False),
    )
    rows = []
    best = {'psnr_rgb': -math.inf, 'state': None, 'epoch': 0, 'stage': None}
    started = time.perf_counter()
    with tracker.run(run_name, tags={'task': 'colorization', 'encoder': model.encoder_name}):
        tracker.log_params({**flatten('training', t), **flatten('model', m),
                            'data.image_size': size, 'data.batch_size': batch_size,
                            'data.train_images': len(train_ds), 'data.val_images': len(val_ds),
                            'split_sha256': split_sha256, 'seed': int(cfg.get('seed', 42)),
                            'device': str(device)})
        epoch_no = 0
        for stage_name, epochs, lr, frozen in stages:
            if epochs <= 0:
                continue
            model.set_encoder_trainable(not frozen)
            model.freeze_encoder = frozen
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=lr,
                weight_decay=float(t.get('weight_decay', 1e-4)),
            )
            for _ in range(epochs):
                epoch_no += 1
                tick = time.perf_counter()
                train_metrics = _epoch(model, train_loader, device, optimizer, scaler, image_metrics=False)
                val_metrics = _epoch(model, val_loader, device)
                row = {'epoch': epoch_no, 'stage': stage_name,
                       'train_l1_ab': train_metrics['l1_ab'], 'val_l1_ab': val_metrics['l1_ab'],
                       'val_mae_rgb': val_metrics['mae_rgb'], 'val_psnr_rgb': val_metrics['psnr_rgb'],
                       'lr': lr, 'seconds': time.perf_counter() - tick}
                rows.append(row)
                tracker.log_metrics({k: row[k] for k in ('train_l1_ab', 'val_l1_ab',
                                                          'val_mae_rgb', 'val_psnr_rgb')}, step=epoch_no)
                improved = row['val_psnr_rgb'] > best['psnr_rgb']
                if improved:
                    best.update(psnr_rgb=row['val_psnr_rgb'], state=copy.deepcopy(
                        {k: v.detach().cpu() for k, v in model.state_dict().items()}),
                        epoch=epoch_no, stage=stage_name)
                print(f'Epoch {epoch_no}/{sum(s[1] for s in stages)} [{stage_name}] '
                      f'train L1 {row["train_l1_ab"]:.4f} | val L1 {row["val_l1_ab"]:.4f} '
                      f'| val PSNR {row["val_psnr_rgb"]:.2f} dB | {row["seconds"]:.1f}s'
                      f'{" *best*" if improved else ""}', flush=True)
        if best['state'] is None:
            raise RuntimeError('No training epochs ran; configure at least one positive stage epoch.')

        model.load_state_dict(best['state'])
        history = pd.DataFrame(rows)
        history_path = out / 'history.csv'
        history.to_csv(history_path, index=False)
        curves_path = _plot_history(history, out / 'learning_curves.png', run_name)
        duration = time.perf_counter() - started
        summary = {'task': 'colorization', 'encoder': model.encoder_name, 'run_name': run_name,
                   'image_size': size, 'best_epoch': best['epoch'], 'best_stage': best['stage'],
                   'best_val_psnr_rgb': best['psnr_rgb'],
                   'best_val_psnr_aggregation': 'dataset-wide pooled RGB MSE',
                   'duration_seconds': duration,
                   'split_sha256': split_sha256}
        tracker.log_metrics({'best_val_psnr_rgb': best['psnr_rgb'], 'duration_seconds': duration})
        tracker.log_artifact(history_path)
        tracker.log_artifact(curves_path)

        save_path = checkpoint_dir(cfg) / t.get('checkpoint_name', 'colorization_best.pt')
        torch.save({'format': 'cub200-colorization-v1', 'task': 'colorization',
                    'encoder': model.encoder_name,
                    'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    'image_size': size, 'epoch': best['epoch'], 'stage': best['stage'],
                    'best_val_psnr_rgb': best['psnr_rgb'], 'split_sha256': split_sha256,
                    'config': _plain({'model': m, 'data': d, 'training': t})}, save_path)
        summary['checkpoint'] = portable_path(save_path)
        (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        tracker.log_params({'checkpoint_path': str(save_path)})
    return summary
