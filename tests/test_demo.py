"""Task 3.9: the end-to-end demo with small untrained checkpoints of all three models (CPU, seconds)."""
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.captioning.decoder import build_decoder
from src.captioning.train import CHECKPOINT_FORMAT
from src.captioning.vocab import Vocabulary
from src.cli import main
from src.colorization.model import ColorizationUNet
from src.demo import describe, image_paths, load_models, run_demo
from src.models.registry import build_model, save_checkpoint

SIZE = 64
SPECIES = ['Black footed Albatross', 'Laysan Albatross', 'Sooty Albatross', 'Groove billed Ani']


@pytest.fixture
def checkpoints(tmp_path):
    torch.manual_seed(0)
    classifier = save_checkpoint(tmp_path / 'classifier.pt', build_model('scratch_cnn', num_classes=4, pretrained=False),
                                 'scratch_cnn', SPECIES, image_size=SIZE)

    unet = ColorizationUNet(encoder='scratch_cnn', pretrained=False)
    colorizer = tmp_path / 'colorizer.pt'
    torch.save({'format': 'cub200-colorization-v1', 'encoder': 'scratch_cnn', 'image_size': SIZE,
                'model_state_dict': unet.state_dict()}, colorizer)

    vocab = Vocabulary(['a', 'bird', 'small', 'red', 'with', 'wings'])
    decoder = build_decoder('lstm', len(vocab), 512, embed_dim=8, hidden_dim=16, dropout=0.0)
    captioner = tmp_path / 'captioner.pt'
    torch.save({'format': CHECKPOINT_FORMAT, 'decoder': 'lstm',
                'decoder_args': {'embed_dim': 8, 'hidden_dim': 16, 'dropout': 0.0}, 'feature_dim': 512,
                'feature_type': 'pooled', 'model_state_dict': decoder.state_dict(), 'vocab': vocab.words,
                'max_len': 30, 'encoder': {'architecture': 'scratch_cnn', 'checkpoint': str(classifier),
                                           'image_size': SIZE},
                'generation': {'method': 'beam', 'beam_size': 3, 'no_repeat_ngram': 3}}, captioner)
    return {'classifier': classifier, 'colorizer': colorizer, 'captioner': captioner}


@pytest.fixture
def photos(tmp_path):
    folder = tmp_path / 'photos'
    folder.mkdir()
    Image.new('RGB', (120, 80), (200, 120, 40)).save(folder / 'wide_bird.jpg')
    Image.new('L', (50, 90), 128).save(folder / 'gray_bird.png')        # grayscale, tall
    (folder / 'notes.txt').write_text('not an image')
    return folder


def test_one_figure_and_record_per_photo(checkpoints, photos, tmp_path):
    out = tmp_path / 'demo'
    records = run_demo([photos], out, top_k=3, device='cpu', **checkpoints)

    assert [Path(r['image']).name for r in records] == ['gray_bird.png', 'wide_bird.jpg']   # .txt skipped
    for record in records:
        stem = Path(record['image']).stem
        assert (out / f'{stem}.png').read_bytes().startswith(b'\x89PNG')
        assert json.loads((out / f'{stem}.json').read_text()) == record
        probs = [s['probability'] for s in record['species']]
        assert len(probs) == 3 and probs == sorted(probs, reverse=True) and sum(probs) <= 1 + 1e-6
        assert {s['species'] for s in record['species']} <= set(SPECIES)
        assert isinstance(record['caption'], str) and len(record['caption'].split()) <= 30
        assert set(record['seconds']) == {'classifier', 'colorizer', 'captioner'}
    # the colourised copy keeps each photo's own size and shape
    assert Image.open(out / 'wide_bird_colorized.png').size == (120, 80)
    assert Image.open(out / 'gray_bird_colorized.png').size == (50, 90)


def test_models_can_be_left_out(checkpoints, photos, tmp_path):
    models = load_models(classifier=checkpoints['classifier'], colorizer=None, captioner=None, device='cpu')
    result = describe(models, Image.open(photos / 'wide_bird.jpg'))
    assert result['colorized'] is None and result['caption'] is None and len(result['species']) == 4
    records = run_demo([photos / 'wide_bird.jpg'], tmp_path / 'demo', models=models)
    assert 'colorized' not in records[0] and (tmp_path / 'demo' / 'wide_bird.png').is_file()
    with pytest.raises(ValueError, match='at least one'):
        load_models(classifier=None, colorizer=None, captioner=None)


def test_missing_inputs_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        image_paths([tmp_path / 'nope.jpg'])
    (tmp_path / 'empty').mkdir()
    with pytest.raises(FileNotFoundError, match='No images'):
        image_paths([tmp_path / 'empty'])


def test_cli_demo_command(checkpoints, photos, tmp_path):
    records = main(['demo', '--image', str(photos / 'wide_bird.jpg'), '--output-dir', str(tmp_path / 'cli'),
                    '--classifier', str(checkpoints['classifier']), '--colorizer', str(checkpoints['colorizer']),
                    '--captioner', '', '--method', 'greedy', '--top-k', '2'])
    assert len(records) == 1 and records[0]['caption'] is None and len(records[0]['species']) == 2
    assert (tmp_path / 'cli' / 'wide_bird.png').is_file()
    with pytest.raises(SystemExit, match='demo: Image not found'):
        main(['demo', '--image', str(tmp_path / 'missing.jpg'), '--classifier', str(checkpoints['classifier']),
              '--colorizer', '', '--captioner', ''])
