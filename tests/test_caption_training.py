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


# ---- 3.6 test evaluation ----

@pytest.fixture
def trained(caption_setup):
    config, data, _ = caption_setup
    cfg = config('training.epochs=3')
    summary = train_captioning(cfg, run_name='r4', data=data, device='cpu')
    return cfg, data, Path(cfg['project']['checkpoint_dir']) / 'caption_lstm_best.pt', summary


def test_evaluation_scores_every_test_image_and_saves_outputs(trained):
    import pandas as pd
    from src.captioning.evaluate import evaluate_captioning

    cfg, data, ckpt, _ = trained
    results = evaluate_captioning(cfg, ckpt, data=data, device='cpu', examples_per_group=2)
    assert results['images'] == 40 and results['method'] == 'beam' and results['beam_size'] == 3
    for key in ('bleu1', 'bleu2', 'bleu3', 'bleu4', 'rouge_l', 'unique_caption_share'):
        assert 0.0 <= results[key] <= 1.0
    out = Path(cfg['project']['output_dir']) / 'caption' / 'evaluation' / 'caption_lstm_best_beam3'
    assert json.loads((out / 'summary.json').read_text()) == results
    captions = pd.read_csv(out / 'test_captions.csv')
    assert len(captions) == 40 and captions['hf_row'].tolist() == list(range(40))
    assert captions['file_name'][0] == 'Bird_0_0000_1.jpg'
    for figure in ('best_examples', 'worst_examples', 'caption_lengths'):
        assert (out / f'{figure}.png').is_file()


def test_greedy_evaluation_is_one_override_away(trained):
    from src.captioning.evaluate import evaluate_captioning
    from src.utils.config import apply_overrides

    cfg, data, ckpt, _ = trained
    greedy = evaluate_captioning(apply_overrides(cfg, ['generation.method=greedy']), ckpt, data=data, device='cpu')
    assert greedy['method'] == 'greedy' and greedy['beam_size'] is None
    assert (Path(cfg['project']['output_dir']) / 'caption' / 'evaluation' / 'caption_lstm_best_greedy').is_dir()


def test_evaluation_rejects_features_from_another_encoder(trained, tmp_path):
    from src.captioning.evaluate import evaluate_captioning

    cfg, data, ckpt, _ = trained
    payload = torch.load(ckpt, weights_only=True)
    payload['encoder']['architecture'] = 'efficientnet_b0'
    torch.save(payload, tmp_path / 'other.pt')
    with pytest.raises(ValueError, match='trained on'):
        evaluate_captioning(cfg, tmp_path / 'other.pt', data=data, device='cpu')


def test_generate_captions_rejects_unknown_methods(trained):
    from src.captioning.evaluate import generate_captions
    from src.captioning.inference import load_decoder

    _, _, ckpt, _ = trained
    _, decoder, vocab = load_decoder(ckpt)
    assert len(generate_captions(decoder, torch.randn(5, 512), vocab, 'greedy', batch_size=2)) == 5
    with pytest.raises(ValueError):
        generate_captions(decoder, torch.randn(1, 512), vocab, 'sample')


# ---- 3.5 experiment batch ----

def test_validation_split_evaluation(trained):
    from src.captioning.evaluate import evaluate_captioning
    from src.utils.config import apply_overrides

    cfg, data, ckpt, _ = trained
    result = evaluate_captioning(apply_overrides(cfg, ['evaluation.split=validation']), ckpt, data=data, device='cpu')
    assert result['split'] == 'validation' and result['images'] == 10       # 25% of the 40 fake images
    out = Path(cfg['project']['output_dir']) / 'caption' / 'evaluation' / 'caption_lstm_best_beam3_validation'
    assert (out / 'validation_captions.csv').is_file()


def test_experiment_batch_caches_trains_compares_and_tests_once(tmp_path, tiny_cfg, fake_hf):
    """Three experiments end to end on the fake data, starting with no feature cache at all."""
    import pandas as pd
    from src.captioning.experiments import run_experiments

    encoder = save_checkpoint(tmp_path / 'scratch.pt', build_model('scratch_cnn', num_classes=4, pretrained=False),
                              'scratch_cnn', [f'class_{i}' for i in range(4)], image_size=SIZE)
    vocab = Vocabulary.build(fake_hf.captions[0].split('\n'), min_freq=1).save(tmp_path / 'vocab.json')
    overrides = [f'data.split_manifest={tiny_cfg["data"]["split_manifest"]}',
                 f'data.features_dir={(tmp_path / "features").as_posix()}', f'data.vocab_file={vocab.as_posix()}',
                 f'model.encoder_checkpoint={encoder.as_posix()}', 'data.batch_size=16', 'model.embed_dim=8',
                 'model.hidden_dim=16', 'model.attention_dim=16', 'training.epochs=2',
                 f'project.output_dir={(tmp_path / "out").as_posix()}',
                 f'project.checkpoint_dir={(tmp_path / "ckpt").as_posix()}', 'tracking.enabled=false']
    data = {'train': fake_hf, 'test': fake_hf}
    names = ['lstm_effnet', 'gru_effnet', 'attention_effnet']
    result = run_experiments(names, overrides=overrides, data=data, device='cpu', tracking=False)

    out = tmp_path / 'out' / 'caption' / 'experiments'
    table = pd.read_csv(out / 'comparison.csv')
    assert len(table) == 9 and set(table['experiment']) == set(names)          # 3 models x 3 decodings
    assert set(table['decoding']) == {'greedy', 'beam3', 'beam5'}
    assert table['val_loss'].is_monotonic_increasing and (out / 'comparison.png').is_file()
    best_model = table[table['experiment'] == table['experiment'][0]]
    assert table['val_loss'][0] == table['val_loss'].min()                   # model chosen on loss
    assert table['bleu4'][0] == best_model['bleu4'].max()                    # its decoding on BLEU-4
    selection = json.loads((out / 'selection.json').read_text())
    assert selection['selected_experiment'] == table['experiment'][0] and selection['test']['images'] == 40
    assert result['test']['split'] == 'test'
    for split in ('train', 'validation', 'test'):
        assert (tmp_path / 'features' / f'{split}.pt').is_file()

    # a second run reuses the checkpoints instead of retraining
    before = {p: p.stat().st_mtime for p in (tmp_path / 'ckpt').glob('*.pt')}
    run_experiments(['gru_effnet'], overrides=overrides, data=data, device='cpu', tracking=False, run_test=False)
    assert {p: p.stat().st_mtime for p in (tmp_path / 'ckpt').glob('*.pt')} == before


def test_unknown_experiment_is_rejected():
    from src.captioning.experiments import run_experiments

    with pytest.raises(ValueError, match='Unknown experiment'):
        run_experiments(['transformer_effnet'], data={})


# ---- checkpoint selection on validation loss ----

@pytest.mark.parametrize('rule', ['loss', 'bleu4'])
def test_checkpoint_follows_the_selection_rule(caption_setup, rule):
    import pandas as pd

    config, data, _ = caption_setup
    cfg = config(f'training.select_on={rule}', 'training.epochs=4')
    summary = train_captioning(cfg, run_name=f'sel_{rule}', data=data, device='cpu')
    history = pd.read_csv(Path(cfg['project']['output_dir']) / 'caption' / f'sel_{rule}' / 'history.csv')
    expected = (history['val_loss'].idxmin() if rule == 'loss' else history['val_bleu4'].idxmax()) + 1
    assert summary['selected_on'] == rule and summary['best_epoch'] == expected
    assert 'val_unique_share' in history and 0 < history['val_unique_share'].min() <= 1
    payload = torch.load(Path(cfg['project']['checkpoint_dir']) / 'caption_lstm_best.pt', weights_only=True)
    assert payload['selected_on'] == rule and payload['best_val_loss'] == history['val_loss'][expected - 1]
    assert payload['generation']['no_repeat_ngram'] == 3


def test_unknown_selection_rule_is_rejected(caption_setup):
    config, data, _ = caption_setup
    with pytest.raises(ValueError, match='select_on'):
        train_captioning(config('training.select_on=rouge'), data=data, device='cpu')


def test_attention_penalty_rewards_moving_attention():
    from src.captioning.train import attention_penalty
    from src.captioning.vocab import END_ID, PAD_ID, START_ID

    words, cells = 4, 4
    tokens = torch.tensor([[START_ID, 5, 6, 7, END_ID]])           # 4 real targets, no padding
    one_spot = torch.zeros(1, words, cells)
    one_spot[:, :, 0] = 1.0                                         # every word looks at cell 0
    moving = torch.eye(cells).unsqueeze(0)                          # word t looks at cell t
    assert attention_penalty(moving, tokens) == 0.0                 # each cell gets exactly 1 in total
    assert attention_penalty(one_spot, tokens) == pytest.approx(((1 - 4) ** 2 + 3 * 1) / 4)

    # padded steps do not count: only the first two words reach cells 0 and 1
    padded = torch.tensor([[START_ID, 5, END_ID, PAD_ID, PAD_ID]])
    assert attention_penalty(moving, padded) == pytest.approx((0 + 0 + 1 + 1) / 4)


def test_attention_forward_keeps_weights_for_the_penalty():
    from src.captioning.decoder import build_decoder

    decoder = build_decoder('attention', 12, 8, embed_dim=4, hidden_dim=6, attention_dim=5, dropout=0.0)
    logits = decoder(torch.randn(3, 9, 8), torch.randint(4, 12, (3, 5)))
    assert logits.shape == (3, 5, 12) and decoder.forward_attention.shape == (3, 5, 9)
    assert decoder.forward_attention.requires_grad
    assert torch.allclose(decoder.forward_attention.sum(dim=2), torch.ones(3, 5))


def test_training_with_attention_regulariser(caption_setup):
    import pandas as pd

    config, data, _ = caption_setup
    cfg = config('model.decoder=attention', 'model.feature_type=grid', 'model.attention_dim=16',
                 'training.attention_reg=1.0', 'training.epochs=2', 'training.checkpoint_name=att_reg.pt')
    summary = train_captioning(cfg, run_name='att_reg', data=data, device='cpu')
    history = pd.read_csv(Path(cfg['project']['output_dir']) / 'caption' / 'att_reg' / 'history.csv')
    assert history['train_attention_penalty'].between(0, 10).all() and summary['best_epoch'] in (1, 2)
    assert (Path(cfg['project']['checkpoint_dir']) / 'att_reg.pt').is_file()

    with pytest.raises(ValueError, match='attention_reg'):
        train_captioning(config('training.attention_reg=1.0'), data=data, device='cpu')     # LSTM decoder


def test_regularised_attention_config_differs_only_by_the_penalty():
    plain, reg = load_config('configs/caption_attention.yaml'), load_config('configs/caption_attention_reg.yaml')
    assert reg['training'].pop('attention_reg') == 1.0
    assert reg['training'].pop('checkpoint_name') == 'caption_attention_reg_best.pt'
    plain['training'].pop('checkpoint_name')
    assert reg['model'] == plain['model'] and reg['training'] == plain['training']


def test_checkpoint_chosen_by_another_rule_is_retrained(trained):
    from src.captioning.experiments import _needs_training

    _, _, ckpt, _ = trained
    assert _needs_training(ckpt, 'loss') is None
    payload = torch.load(ckpt, weights_only=True)
    payload.pop('selected_on')                       # a checkpoint from before this change
    torch.save(payload, ckpt.with_name('old.pt'))
    assert 'chosen on validation bleu4' in _needs_training(ckpt.with_name('old.pt'), 'loss')
    assert _needs_training(ckpt.with_name('missing.pt'), 'loss') == 'no checkpoint yet'
