"""Task 3.5: attention-map figures with a small untrained attention captioner (CPU, seconds)."""
import json

import pytest
import torch
from PIL import Image

from src.captioning.attention_maps import plot_attention, run_attention_maps, trace_attention
from src.captioning.decoder import build_decoder
from src.captioning.inference import caption_image, load_captioner
from src.captioning.train import CHECKPOINT_FORMAT
from src.captioning.vocab import END_ID, PAD_ID, START_ID, Vocabulary
from src.cli import main
from src.models.registry import build_model, save_checkpoint

SIZE = 64


def _caption_checkpoint(tmp_path, classifier, name, feature_type, end_bias=-50.0):
    torch.manual_seed(0)
    vocab = Vocabulary(['a', 'bird', 'small', 'red', 'with', 'wings', 'crown', 'has'])
    args = {'embed_dim': 8, 'hidden_dim': 16, 'dropout': 0.0}
    if name == 'attention':
        args['attention_dim'] = 12
    decoder = build_decoder(name, len(vocab), 512, **args)
    with torch.no_grad():                 # untrained decoders often stop at once: make them talk
        decoder.out.bias[[PAD_ID, START_ID]] = -50.0
        decoder.out.bias[END_ID] = end_bias
    path = tmp_path / f'caption_{name}_{int(end_bias)}.pt'
    torch.save({'format': CHECKPOINT_FORMAT, 'decoder': name, 'decoder_args': args, 'feature_dim': 512,
                'feature_type': feature_type, 'model_state_dict': decoder.state_dict(), 'vocab': vocab.words,
                'max_len': 30, 'encoder': {'architecture': 'scratch_cnn', 'checkpoint': str(classifier),
                                           'image_size': SIZE},
                'generation': {'method': 'greedy', 'beam_size': 1, 'no_repeat_ngram': 3}}, path)
    return path


@pytest.fixture
def classifier(tmp_path):
    torch.manual_seed(0)
    return save_checkpoint(tmp_path / 'classifier.pt', build_model('scratch_cnn', num_classes=4, pretrained=False),
                           'scratch_cnn', ['a', 'b', 'c', 'd'], image_size=SIZE)


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / 'bird.jpg'
    Image.new('RGB', (120, 80), (200, 120, 40)).save(path)
    return path


def test_trace_matches_greedy_caption(classifier, photo, tmp_path):
    captioner = load_captioner(_caption_checkpoint(tmp_path, classifier, 'attention', 'grid'), 'cpu')
    image = Image.open(photo)
    trace = trace_attention(captioner, image, max_len=8)

    assert trace.caption == caption_image(captioner, image, method='greedy', max_len=8)
    assert 0 < len(trace.words) <= 8 and len(trace.gates) == len(trace.words)
    side = trace.maps.shape[-1]
    assert trace.maps.shape == (len(trace.words), side, side)
    assert torch.allclose(trace.maps.sum(dim=(1, 2)), torch.ones(len(trace.words)), atol=1e-5)
    assert all(0 < g < 1 for g in trace.gates)
    assert trace.view.shape == (SIZE, SIZE, 3) and 0 <= trace.view.min() and trace.view.max() <= 1


def test_figure_json_and_cli(classifier, photo, tmp_path):
    ckpt = _caption_checkpoint(tmp_path, classifier, 'attention', 'grid')
    records = run_attention_maps([photo], tmp_path / 'maps', checkpoint=ckpt, device='cpu', max_len=6, cols=3)
    record = records[0]
    assert (tmp_path / 'maps' / 'bird.png').read_bytes().startswith(b'\x89PNG')
    assert json.loads((tmp_path / 'maps' / 'bird.json').read_text()) == record
    assert record['caption'] == ' '.join(w['word'] for w in record['words'])
    side = record['grid'][0]
    for word in record['words']:
        assert len(word['attention']) == side and abs(sum(map(sum, word['attention'])) - 1) < 1e-2
        assert 0 <= word['peak_cell'][0] < side and 0 <= word['peak_cell'][1] < side

    cli = main(['attention-map', '--image', str(photo), '--checkpoint', str(ckpt),
                '--output-dir', str(tmp_path / 'cli'), '--max-len', '4'])
    assert len(cli[0]['words']) <= 4 and (tmp_path / 'cli' / 'bird.png').is_file()


def test_empty_caption_still_plots(classifier, photo, tmp_path):
    captioner = load_captioner(_caption_checkpoint(tmp_path, classifier, 'attention', 'grid', end_bias=50.0), 'cpu')
    trace = trace_attention(captioner, Image.open(photo))
    assert trace.words == [] and trace.maps.shape[0] == 0
    assert plot_attention(trace, tmp_path / 'empty.png').is_file()


def test_absolute_scale_shows_real_strength():
    from src.captioning.attention_maps import upsample

    even = torch.full((7, 7), 1 / 49)
    assert upsample(even, (14, 14), 'absolute', vmax=0.3).max() == 0.0          # even split: nothing tinted
    nearly_even = even.clone()
    nearly_even[3, 3] += 0.015
    nearly_even /= nearly_even.sum()
    assert upsample(nearly_even, (14, 14), 'relative').max() == pytest.approx(1.0)   # looks sharp
    assert upsample(nearly_even, (14, 14), 'absolute', vmax=0.3).max() < 0.1      # but is weak
    focused = torch.zeros(7, 7)
    focused[3, 3] = 1.0
    assert upsample(focused, (7, 7), 'absolute', vmax=1.0)[3, 3] == pytest.approx(1.0)
    with pytest.raises(ValueError, match='scale'):
        upsample(even, (7, 7), 'log')
    with pytest.raises(ValueError, match='vmax'):
        upsample(even, (7, 7), 'absolute', vmax=0.01)


def test_redraw_from_json_without_the_model(classifier, photo, tmp_path):
    from src.captioning.attention_maps import redraw_attention_maps, trace_from_record

    ckpt = _caption_checkpoint(tmp_path, classifier, 'attention', 'grid')
    captioner = load_captioner(ckpt, 'cpu')
    trace = trace_attention(captioner, Image.open(photo), max_len=6)
    record = run_attention_maps([photo], tmp_path / 'maps', captioner=captioner, max_len=6)[0]
    assert record['image_size'] == SIZE

    rebuilt = trace_from_record(record, Image.open(photo))
    assert rebuilt.words == trace.words and rebuilt.gates == pytest.approx(trace.gates, abs=1e-4)
    assert torch.allclose(rebuilt.maps, trace.maps, atol=1e-4) and rebuilt.view.shape == trace.view.shape

    figures = redraw_attention_maps(tmp_path / 'maps', scale='absolute', vmax=0.5)
    assert [f.name for f in figures] == ['bird_absolute.png'] and figures[0].read_bytes().startswith(b'\x89PNG')
    cli = main(['attention-map', '--redraw', str(tmp_path / 'maps'), '--output-dir', str(tmp_path / 'again')])
    assert [f.name for f in cli] == ['bird_absolute.png']                         # absolute by default
    with pytest.raises(SystemExit, match='No attention-map JSON'):
        main(['attention-map', '--redraw', str(tmp_path / 'again')])
    with pytest.raises(SystemExit):
        main(['attention-map'])                                                  # --image or --redraw needed


def test_needs_an_attention_checkpoint(classifier, photo, tmp_path):
    captioner = load_captioner(_caption_checkpoint(tmp_path, classifier, 'lstm', 'pooled'), 'cpu')
    with pytest.raises(ValueError, match='decoder "attention"'):
        trace_attention(captioner, Image.open(photo))
    with pytest.raises(SystemExit, match='attention-map: Image not found'):
        main(['attention-map', '--image', str(tmp_path / 'missing.jpg'), '--checkpoint', 'unused.pt'])
