"""CLI wiring: every documented command parses, the offline check runs, and --task routes
each Milestone 2 command to its agreed function (replaced here by fakes, so the tests stay
fast and keep testing only the CLI once the real code is merged)."""
import json

import pytest
from PIL import Image

import src.cli as cli
from src.cli import build_parser, main


@pytest.mark.parametrize('argv', [
    ['check'], ['eda'], ['augment-preview'], ['train', '--config', 'configs/resnet18.yaml', '--use-tuned'],
    ['tune', '--config', 'configs/tuning_resnet18.yaml', '--method', 'grid'], ['evaluate', '--model', 'all'],
    ['compare'], ['benchmark'], ['predict', '--checkpoint', 'x.pt', '--image', 'b.jpg', '--top-k', '3'],
    ['gradcam', '--checkpoint', 'x.pt', '--image', 'b.jpg', '--task', 'classification'],
    ['cache-features'], ['cache-features', '--splits', 'validation', '--batch-size', '16'],
    ['train', '--task', 'colorization'], ['train', '--task', 'caption', '--set', 'model.decoder=gru'],
    ['evaluate', '--task', 'caption', '--checkpoint', 'c.pt'],
    ['predict', '--task', 'colorization', '--checkpoint', 'c.pt', '--image', 'b.jpg'],
])
def test_commands_parse(argv):
    assert build_parser().parse_args(argv).func


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        build_parser().parse_args(['train', '--task', 'segmentation', '--config', 'configs/resnet18.yaml'])


def test_check_runs_offline(capsys):
    main(['check'])
    assert 'check PASSED' in capsys.readouterr().out


# ---- Milestone 2 routing (task 3.8) ----

@pytest.fixture
def calls(monkeypatch):
    """Replace every Milestone 2 train/evaluate function with a fake that records its call."""
    seen = []

    def fake_function(task, action):
        def run(cfg, *args, **kwargs):
            seen.append({'task': task, 'action': action, 'cfg': cfg, 'args': args, 'kwargs': kwargs})
            return {'task': task, 'action': action}
        return run

    monkeypatch.setattr(cli, '_task_function', fake_function)
    return seen


@pytest.mark.parametrize('task', ['colorization', 'caption'])
def test_train_uses_the_task_config_and_function(calls, task):
    main(['train', '--task', task, '--no-mlflow', '--run-name', 'r1', '--set', 'training.lr=0.5'])
    call, = calls
    assert (call['task'], call['action']) == (task, 'train')
    assert call['cfg']['task'] == task and call['cfg']['config_path'].endswith(f'{task}.yaml')
    assert call['cfg']['training']['lr'] == 0.5 and call['kwargs']['run_name'] == 'r1'


def test_evaluate_routes_with_one_checkpoint(calls):
    main(['evaluate', '--task', 'caption', '--checkpoint', 'checkpoints/c.pt'])
    assert calls[0]['action'] == 'evaluate' and str(calls[0]['args'][0]).endswith('c.pt')
    with pytest.raises(SystemExit, match='exactly one'):
        main(['evaluate', '--task', 'caption'])


def test_config_and_task_must_match(calls):
    with pytest.raises(SystemExit, match='caption config'):
        main(['train', '--config', 'configs/caption.yaml'])                       # task defaults to classification
    with pytest.raises(SystemExit, match='classification config'):
        main(['train', '--task', 'caption', '--config', 'configs/resnet18.yaml'])
    with pytest.raises(SystemExit, match='only apply to --task classification'):
        main(['train', '--task', 'caption', '--use-tuned'])
    assert not calls


@pytest.mark.parametrize('command', [['eda'], ['tune', '--config', 'configs/tuning_resnet18.yaml'],
                                     ['gradcam', '--checkpoint', 'x.pt', '--image', 'b.jpg']])
def test_classification_only_commands_reject_other_tasks(command):
    with pytest.raises(SystemExit):
        main(command + ['--task', 'caption'])


def test_unfinished_task_gives_a_clear_message(monkeypatch):
    def stub(*args, **kwargs):
        raise NotImplementedError('Task 3.4 (Member 3): train_captioning')

    monkeypatch.setattr(cli, '_task_function', lambda task, action: stub)
    with pytest.raises(SystemExit, match='Not implemented yet: Task 3.4'):
        main(['train', '--task', 'caption', '--no-mlflow'])


def test_cache_features_uses_config_defaults(monkeypatch):
    import src.captioning.features as features

    seen = {}
    monkeypatch.setattr(features, 'cache_features',
                        lambda cfg, ckpt, out, splits, batch_size: seen.update(
                            ckpt=ckpt, out=out, splits=splits, batch=batch_size) or {})
    main(['cache-features', '--splits', 'validation', '--batch-size', '16'])
    assert seen == {'ckpt': 'checkpoints/efficientnet_b0_best.pt', 'out': 'outputs/features/efficientnet_b0',
                    'splits': ('validation',), 'batch': 16}


def test_predict_caption_prints_and_saves(monkeypatch, tmp_path, capsys):
    import src.captioning.inference as inference

    image = tmp_path / 'bird.jpg'
    Image.new('RGB', (40, 30)).save(image)
    monkeypatch.setattr(inference, 'load_captioner', lambda path, device: 'captioner')
    monkeypatch.setattr(inference, 'caption_image', lambda c, img, method, beam_size, max_len:
                        f'{c} {method} {beam_size} {max_len}')
    main(['predict', '--task', 'caption', '--checkpoint', 'c.pt', '--image', str(image),
          '--output', str(tmp_path / 'out.json'), '--set', 'generation.beam_size=5'])
    assert 'bird.jpg: captioner beam 5 30' in capsys.readouterr().out
    assert json.loads((tmp_path / 'out.json').read_text())['caption'] == 'captioner beam 5 30'


def test_predict_colorization_saves_png(monkeypatch, tmp_path):
    import src.colorization.model as model

    image = tmp_path / 'bird.jpg'
    Image.new('L', (40, 30)).save(image)
    monkeypatch.setattr(model, 'load_colorizer', lambda path, device: ('unet', 64))
    monkeypatch.setattr(model, 'colorize', lambda m, img, image_size, device: Image.new('RGB', img.size, 'red'))
    main(['predict', '--task', 'colorization', '--checkpoint', 'c.pt', '--image', str(image),
          '--output', str(tmp_path / 'out.png')])
    assert Image.open(tmp_path / 'out.png').getpixel((0, 0)) == (255, 0, 0)
