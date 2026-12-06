"""Cache the frozen encoder's features once. Owner: Member 3 (task 3.1); run by Member 2.

Why: in captioning the encoder is frozen, so its output for an image never changes. Running
it once and saving the result means every decoder run afterwards only reads small tensors
from disk instead of pushing 224x224 images through EfficientNet-B0 every epoch.

Contract:
    paths = cache_features(cfg, checkpoint='checkpoints/efficientnet_b0_best.pt',
                           out_dir='outputs/features/efficientnet_b0')
writes one file per split ('train', 'validation', 'test') and returns {split: path}.
Each file is a dict saved with torch.save:
    'pooled': float16 [N, F]          (F = 1280 for EfficientNet-B0, 512 for the scratch CNN)
    'grid'  : float16 [N, 49, F]      (7x7 feature map at 224 px, for attention decoders)
    'ids'   : int64   [N]             (row ids into the Hugging Face split, to find captions)
plus metadata: architecture, checkpoint, image_size, feature_dim, grid_size, split, split_sha256.
Features are never committed (outputs/features/ is in .gitignore); share them through Drive.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

SPLITS = ('train', 'validation', 'test')


def feature_map(model, architecture: str, images: torch.Tensor) -> torch.Tensor:
    """Last convolutional feature map [B, F, h, w] of a Milestone 1 classifier (before pooling).

    Global-average-pooling this map gives exactly the vector registry.encode() returns.
    """
    if architecture == 'scratch_cnn':
        return model.encoder(images)
    if architecture == 'efficientnet_b0':
        return model.features(images)
    if architecture == 'resnet18':
        x = model.maxpool(model.relu(model.bn1(model.conv1(images))))
        for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
            x = layer(x)
        return x
    raise ValueError(f'No feature map defined for architecture {architecture!r}')


def _split_datasets(cfg, data, splits, transform):
    """{split: CUBClassificationDataset} using the fixed Milestone 1 train/validation split."""
    from src.data.dataset import CUBClassificationDataset
    from src.data.split import load_split

    out, split_sha = {}, ''
    if {'train', 'validation'} & set(splits):
        labels = np.asarray(data['train']['label'], dtype=int)
        train_ids, val_ids, split_sha = load_split(cfg, labels)
        if 'train' in splits:
            out['train'] = CUBClassificationDataset(data['train'], train_ids, transform)
        if 'validation' in splits:
            out['validation'] = CUBClassificationDataset(data['train'], val_ids, transform)
    if 'test' in splits:
        out['test'] = CUBClassificationDataset(data['test'], None, transform)
    return out, split_sha


@torch.inference_mode()
def _encode_split(model, architecture, loader, device, n_images):
    """Run the frozen encoder over one split; returns float16 pooled, grid and row ids."""
    pooled = grid = None
    ids = torch.empty(n_images, dtype=torch.long)
    use_amp = device.type == 'cuda'
    start = 0
    for batch in loader:
        x = batch['image'].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            fmap = feature_map(model, architecture, x).float()   # [B, F, h, w]
        b, f, h, w = fmap.shape
        if grid is None:  # allocate once, now that F, h, w are known
            pooled = torch.empty(n_images, f, dtype=torch.float16)
            grid = torch.empty(n_images, h * w, f, dtype=torch.float16)
        pooled[start:start + b] = fmap.mean(dim=(2, 3)).half().cpu()
        grid[start:start + b] = fmap.flatten(2).transpose(1, 2).half().cpu()  # [B, h*w, F]
        ids[start:start + b] = batch['row_index']
        start += b
    if start != n_images:
        raise RuntimeError(f'Encoded {start} images but expected {n_images}')
    return pooled, grid, ids


def cache_features(cfg: dict, checkpoint, out_dir, splits=SPLITS, batch_size: int = 64,
                   device=None, data: dict | None = None) -> dict[str, Path]:
    """Encode every image of the requested splits once with the frozen encoder and save it.

    data: already-loaded {'train': ..., 'test': ...} Hugging Face splits; loaded from the
    config when None (tests pass a small fake dataset here instead).
    """
    from src.data.hf import load_class_names, load_cub
    from src.data.loaders import make_loader
    from src.data.transforms import build_transform
    from src.models.registry import load_checkpoint
    from src.utils.config import project_path
    from src.utils.seed import get_device

    unknown = set(splits) - set(SPLITS)
    if unknown:
        raise ValueError(f'Unknown split(s) {sorted(unknown)}; choose from {SPLITS}')
    device = torch.device(device) if device is not None else get_device()
    loaded = load_checkpoint(project_path(checkpoint), device, fallback_class_names=load_class_names(cfg))
    model = loaded.model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    if data is None:
        # train and validation both come from the official CUB train set; test is separate.
        needed = []
        if {'train', 'validation'} & set(splits):
            needed.append('train')
        if 'test' in splits:
            needed.append('test')
        data = load_cub(cfg, tuple(needed))
    # Same evaluation transform as Milestone 1 (resize + centre crop + ImageNet normalisation),
    # at the size the encoder was trained on.
    datasets, split_sha = _split_datasets(cfg, data, splits, build_transform(loaded.image_size, train=False))

    out_dir = project_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = int(cfg['data'].get('num_workers', 0))
    paths = {}
    for split in splits:
        ds = datasets[split]
        loader = make_loader(ds, batch_size, shuffle=False, num_workers=workers)
        t0 = time.time()
        print(f'[{split}] encoding {len(ds)} images with {loaded.display_name} on {device}...', flush=True)
        pooled, grid, ids = _encode_split(model, loaded.architecture, loader, device, len(ds))
        payload = {'pooled': pooled, 'grid': grid, 'ids': ids,
                   'architecture': loaded.architecture, 'checkpoint': str(checkpoint),
                   'image_size': loaded.image_size, 'feature_dim': int(pooled.shape[1]),
                   'grid_size': int(grid.shape[1]), 'split': split, 'split_sha256': split_sha}
        path = out_dir / f'{split}.pt'
        tmp = path.with_suffix('.pt.tmp')
        torch.save(payload, tmp)
        tmp.replace(path)  # only a complete file ever appears under the final name
        size_mb = path.stat().st_size / 2 ** 20
        print(f'[{split}] pooled {tuple(pooled.shape)}, grid {tuple(grid.shape)} -> {path} '
              f'({size_mb:.0f} MB, {time.time() - t0:.0f}s)', flush=True)
        paths[split] = path
    return paths


def load_features(path) -> dict:
    """Read one split's file back; returns the dict described above."""
    from src.utils.config import project_path

    path = project_path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Cached features not found: {path}. Run cache_features first '
                                '(or download them from the team Drive folder).')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    missing = {'pooled', 'grid', 'ids'} - set(payload)
    if missing:
        raise ValueError(f'{path} is not a feature cache (missing {sorted(missing)})')
    return payload
