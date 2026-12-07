"""Task 3.4: caption training and the photo -> caption path, end to end on the fake dataset (CPU).

Real pipeline, tiny scale: an untrained scratch CNN checkpoint -> cache_features (task 3.1) ->
train_captioning -> checkpoint -> load_captioner -> caption_image.
"""
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.captioning.features import cache_features
from src.captioning.inference import Captioner, caption_image, load_captioner
from src.captioning.train import CHECKPOINT_FORMAT, load_caption_split, train_captioning
from src.captioning.vocab import Vocabulary
from src.models.registry import build_model, save_checkpoint
from src.utils.config import load_config

SIZE = 64


@pytest.fixture
def caption_setup(tmp_path, tiny_cfg, fake_hf):
    """Feature cache + vocabulary + caption config, all inside tmp_path."""
    encoder = save_checkpoint(tmp_path / 'scratch.pt', build_model('scratch_cnn', num_classes=4, pretrained=False),
                              'scratch_cnn', [f'class_{i}' for i in range(4)], image_size=SIZE)
    data = {'train': fake_hf, 'test': fake_hf}
    cache_features(tiny_cfg, encoder, tmp_path / 'features', batch_size=8, device='cpu', data=data)
    vocab = Vocabulary.build(fake_hf.captions[0].split('\n'), min_freq=1).save(tmp_path / 'vocab.json')

    def config(*overrides):
        return load_config('configs/caption.yaml', [
            f'data.split_manifest={tiny_cfg["data"]["split_manifest"]}',
            f'data.features_dir={(tmp_path / "features").as_posix()}', f'data.vocab_file={vocab.as_posix()}',
            'data.batch_size=16', 'model.embed_dim=16', 'model.hidden_dim=32', 'model.dropout=0.0',
            'training.epochs=6', 'training.lr=0.01', 'training.patience=null',
            f'project.output_dir={(tmp_path / "out").as_posix()}',
            f'project.checkpoint_dir={(tmp_path / "ckpt").as_posix()}', 'tracking.enabled=false', *overrides])
    return config, data, encoder


def test_captions_follow_the_cached_rows(caption_setup):
    config, data, _ = caption_setup
    features, captions, meta = load_caption_split(config(), 'validation', data)
    assert features.shape == (len(captions), 512) and meta['architecture'] == 'scratch_cnn'
    # the fake descriptions hold two real captions and the one-word fragment "this", which cleaning drops
    assert captions[0] == ['a small bird with a red crown.', 'this bird has white wings.']
    grid, _, _ = load_caption_split(config('model.feature_type=grid'), 'validation', data)
    assert grid.shape == (len(captions), 4, 512)


def test_cache_from_another_split_is_rejected(caption_setup, tmp_path, fake_hf):
    from src.data.split import create_split

    config, data, _ = caption_setup
    other = tmp_path / 'other_split.csv'
    create_split(fake_hf.labels, other, validation_fraction=0.5, seed=1)
    with pytest.raises(ValueError, match='different train/validation split'):
        load_caption_split(config(f'data.split_manifest={other.as_posix()}'), 'train', data)


@pytest.mark.parametrize('decoder', ['lstm', 'gru'])
def test_training_learns_and_saves_a_complete_checkpoint(caption_setup, decoder):
    config, data, _ = caption_setup
    cfg = config(f'model.decoder={decoder}', f'training.checkpoint_name=caption_{decoder}.pt')
    summary = train_captioning(cfg, run_name='r1', data=data, device='cpu')

    saved = json.loads((Path(cfg['project']['output_dir']) / 'caption' / 'r1' / 'summary.json').read_text())
    assert saved == summary and summary['epochs_run'] == 6 and 1 <= summary['best_epoch'] <= 6
    assert summary['val_bleu1'] > 0.5          # every image has the same two captions: easy to learn
    payload = torch.load(Path(cfg['project']['checkpoint_dir']) / f'caption_{decoder}.pt', weights_only=True)
    assert payload['format'] == CHECKPOINT_FORMAT and payload['decoder'] == decoder
    assert payload['vocab'][:4] == ['<pad>', '<start>', '<end>', '<unk>']
    assert payload['encoder']['architecture'] == 'scratch_cnn' and payload['feature_dim'] == 512
    assert payload['epoch'] == summary['best_epoch']


def test_training_loss_falls(caption_setup):
    import pandas as pd

    config, data, _ = caption_setup
    cfg = config()
    train_captioning(cfg, run_name='r2', data=data, device='cpu')
    history = pd.read_csv(Path(cfg['project']['output_dir']) / 'caption' / 'r2' / 'history.csv')
    assert history['train_loss'].iloc[-1] < 0.5 * history['train_loss'].iloc[0]
    assert (Path(cfg['project']['output_dir']) / 'caption' / 'r2' / 'learning_curves.png').is_file()


def test_photo_to_caption_matches_the_cache(caption_setup, fake_hf):
    config, data, _ = caption_setup
    cfg = config('training.epochs=3')
    train_captioning(cfg, run_name='r3', data=data, device='cpu')
    captioner = load_captioner(cfg['project']['checkpoint_dir'] + '/caption_lstm_best.pt', 'cpu')
    assert isinstance(captioner, Captioner)

    # the live encoder path must give the same features as the cache (test split = all rows)
    cached, _, _ = load_caption_split(cfg, 'test', data)
    live = captioner.features([fake_hf[i]['image'] for i in range(3)])
    assert torch.allclose(live, cached[:3].float(), atol=1e-2, rtol=1e-2)

    image = Image.new('RGB', (80, 50), 'brown')
    for method in ('greedy', 'beam'):
        text = caption_image(captioner, image, method=method, beam_size=2, max_len=10)
        assert isinstance(text, str) and len(text.split()) <= 10
        assert all(word in captioner.vocab.word_to_id for word in text.split())
    with pytest.raises(ValueError):
        caption_image(captioner, image, method='sample')


def test_load_captioner_rejects_other_checkpoints(caption_setup):
    _, _, encoder = caption_setup
    with pytest.raises(ValueError, match='not a caption checkpoint'):
        load_captioner(encoder)
