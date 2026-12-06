"""Task 3.1: feature caching, checked on the fake 40-image dataset with untrained models (seconds, CPU)."""
import numpy as np
import pytest
import torch

from src.captioning.features import cache_features, load_features
from src.data.split import load_split
from src.models.registry import build_model, encode, load_checkpoint, save_checkpoint

SIZE = 64  # 64 px -> a 2x2 feature map for both encoders (7x7 at the real 224 px)


def _checkpoint(tmp_path, architecture):
    model = build_model(architecture, num_classes=4, pretrained=False)
    return save_checkpoint(tmp_path / f'{architecture}.pt', model, architecture,
                           [f'class_{i}' for i in range(4)], image_size=SIZE)


@pytest.fixture
def scratch_cache(tmp_path, tiny_cfg, fake_hf):
    ckpt = _checkpoint(tmp_path, 'scratch_cnn')
    paths = cache_features(tiny_cfg, ckpt, tmp_path / 'features', batch_size=8, device='cpu',
                           data={'train': fake_hf, 'test': fake_hf})
    return ckpt, paths


def test_cache_writes_one_file_per_split_with_agreed_shapes(scratch_cache, tiny_cfg, fake_hf):
    _, paths = scratch_cache
    assert set(paths) == {'train', 'validation', 'test'}
    train_ids, val_ids, split_sha = load_split(tiny_cfg, np.asarray(fake_hf.labels))
    expected_ids = {'train': train_ids, 'validation': val_ids, 'test': list(range(len(fake_hf)))}
    for split, path in paths.items():
        feats = load_features(path)
        n = len(expected_ids[split])
        assert feats['pooled'].shape == (n, 512) and feats['pooled'].dtype == torch.float16
        assert feats['grid'].shape == (n, 4, 512) and feats['grid'].dtype == torch.float16
        assert feats['ids'].tolist() == expected_ids[split]           # same rows, same order
        assert feats['split'] == split and feats['feature_dim'] == 512 and feats['grid_size'] == 4
        if split != 'test':
            assert feats['split_sha256'] == split_sha
    assert not list(paths['train'].parent.glob('*.tmp'))             # no half-written files left


def test_pooled_features_match_the_classifier_embedding(scratch_cache, fake_hf):
    """pooled must be exactly what registry.encode() gives, and the grid must average to it."""
    from src.data.transforms import build_transform

    ckpt, paths = scratch_cache
    feats = load_features(paths['test'])
    loaded = load_checkpoint(ckpt)
    tf = build_transform(SIZE, train=False)
    x = torch.stack([tf(fake_hf[i]['image']) for i in range(3)])
    with torch.inference_mode():
        expected = encode(loaded.model, loaded.architecture, x)
    assert torch.allclose(feats['pooled'][:3].float(), expected, atol=1e-2, rtol=1e-2)
    assert torch.allclose(feats['grid'].float().mean(1), feats['pooled'].float(), atol=1e-2, rtol=1e-2)


def test_efficientnet_features_are_1280_dimensional(tmp_path, tiny_cfg, fake_hf):
    ckpt = _checkpoint(tmp_path, 'efficientnet_b0')
    paths = cache_features(tiny_cfg, ckpt, tmp_path / 'features', splits=('validation',),
                           batch_size=8, device='cpu', data={'train': fake_hf})
    feats = load_features(paths['validation'])
    assert feats['pooled'].shape[1] == 1280 and feats['grid'].shape[1:] == (4, 1280)
    assert feats['architecture'] == 'efficientnet_b0'


def test_unknown_split_is_rejected(tmp_path, tiny_cfg, fake_hf):
    with pytest.raises(ValueError, match='Unknown split'):
        cache_features(tiny_cfg, _checkpoint(tmp_path, 'scratch_cnn'), tmp_path, splits=('val',),
                       device='cpu', data={'train': fake_hf})


def test_load_features_explains_missing_or_wrong_files(tmp_path):
    with pytest.raises(FileNotFoundError, match='cache_features'):
        load_features(tmp_path / 'nope.pt')
    torch.save({'something': torch.zeros(1)}, tmp_path / 'other.pt')
    with pytest.raises(ValueError, match='not a feature cache'):
        load_features(tmp_path / 'other.pt')
