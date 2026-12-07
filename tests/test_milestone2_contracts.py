"""Contract tests for the Milestone 2 interfaces.

Each test checks the agreed shapes and behaviour of one function from the skeleton. While a
function still raises NotImplementedError the test is SKIPPED (shown as 's'); as soon as its
owner fills it in, the test runs automatically and must pass before the pull request merges.
Owners: add your own, more detailed tests next to these (for example tests/test_vocab.py).
"""
import math

import pytest
import torch


def run(fn, *args, **kwargs):
    """Call fn; skip the test if the function is still a stub."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as exc:
        pytest.skip(f'not implemented yet: {exc}')


# ---- always-on checks: configs load and the agreed constants stay fixed ----

@pytest.mark.parametrize('name', ['colorization', 'caption'])
def test_milestone2_configs_load(name):
    from src.utils.config import load_config

    cfg = load_config(f'configs/{name}.yaml')
    assert cfg['task'] == name
    assert cfg['data']['split_manifest'].endswith('train_validation_split.csv')


def test_special_token_ids_are_fixed():
    from src.captioning import vocab

    assert vocab.SPECIAL_TOKENS == ('<pad>', '<start>', '<end>', '<unk>')
    assert (vocab.PAD_ID, vocab.START_ID, vocab.END_ID, vocab.UNK_ID) == (0, 1, 2, 3)


# ---- colourisation (Member 1: data, Member 2: model) ----

def test_lab_round_trip():
    from src.colorization.data import lab_to_rgb, rgb_to_lab

    rgb = torch.rand(3, 16, 16)
    lab = run(rgb_to_lab, rgb)
    assert lab.shape == (3, 16, 16)
    assert 0 <= float(lab[0].min()) and float(lab[0].max()) <= 100
    assert torch.allclose(run(lab_to_rgb, lab), rgb, atol=2e-2)


def test_colorization_dataset_shapes(fake_hf):
    from src.colorization.data import ColorizationDataset

    ds = run(ColorizationDataset, fake_hf, list(range(8)), image_size=32)
    assert len(ds) == 8
    x, ab = ds[0]
    assert x.shape == (3, 32, 32) and ab.shape == (2, 32, 32)
    assert float(ab.abs().max()) <= 1.0


@pytest.mark.parametrize('encoder', ['efficientnet_b0', 'resnet18', 'scratch_cnn'])
def test_colorization_unet_shapes(encoder):
    from src.colorization.model import ColorizationUNet

    model = run(ColorizationUNet, encoder=encoder, pretrained=False).eval()
    with torch.inference_mode():
        ab = model(torch.randn(1, 3, 64, 64))
    assert ab.shape == (1, 2, 64, 64)
    assert float(ab.abs().max()) <= 1.0


def test_colorize_preserves_original_gray_detail_and_output_size():
    import numpy as np
    from PIL import Image
    from src.colorization.model import colorize

    class ZeroChroma(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_size = None

        def forward(self, x):
            self.input_size = tuple(x.shape[-2:])
            return x.new_zeros((x.shape[0], 2, *x.shape[-2:]))

    gray = (np.indices((60, 120)).sum(axis=0) % 2 * 255).astype(np.uint8)
    image = Image.fromarray(gray).convert('RGB')
    model = ZeroChroma()

    result = colorize(model, image, image_size=64, device='cpu')

    assert result.size == image.size
    assert model.input_size == (64, 64)
    output_gray = np.asarray(result.convert('L'), dtype=np.int16)
    assert np.abs(output_gray - gray.astype(np.int16)).mean() < 2


def test_colorization_artifact_paths_are_portable(tmp_path):
    from src.colorization.reporting import portable_path
    from src.utils.config import PROJECT_ROOT

    assert portable_path(PROJECT_ROOT / 'outputs' / 'summary.json') == 'outputs/summary.json'
    assert portable_path(tmp_path / 'weights.pt') == 'external/weights.pt'


# ---- captioning text pipeline (Member 1) ----

def test_typo_map_replaces_only_known_words():
    from src.captioning.typos import apply_typo_map

    assert run(apply_typo_map, ['a', 'redd', 'bird'], {'redd': 'red'}) == ['a', 'red', 'bird']


def test_vocabulary_round_trip(tmp_path):
    from src.captioning.vocab import END_ID, START_ID, UNK_ID, Vocabulary

    captions = ['a small red bird'] * 5 + ['a bird with blue wings'] * 5
    vocab = run(Vocabulary.build, captions, min_freq=5)
    ids = vocab.encode('a red bird zzzz')
    assert ids[0] == START_ID and ids[-1] == END_ID and UNK_ID in ids
    assert vocab.decode(vocab.encode('a small red bird')) == 'a small red bird'
    loaded = Vocabulary.load(vocab.save(tmp_path / 'vocab.json'))
    assert len(loaded) == len(vocab)


def test_caption_batches_are_padded():
    from src.captioning.dataset import CaptionDataset, collate_captions
    from src.captioning.vocab import PAD_ID, Vocabulary

    vocab = run(Vocabulary.build, ['a red bird'] * 5 + ['a very small blue bird'] * 5, min_freq=5)
    ds = run(CaptionDataset, torch.randn(2, 16), [['a red bird'], ['a very small blue bird']], vocab)
    feats, tokens, lengths = collate_captions([ds[0], ds[1]])
    assert feats.shape == (2, 16)
    assert tokens.shape == (2, int(lengths.max()))
    assert tokens[int(lengths.argmin()), -1] == PAD_ID


# ---- captioning model (Member 3) ----

def test_rnn_decoder_shapes():
    from src.captioning.decoder import RNNDecoder

    decoder = run(RNNDecoder, vocab_size=50, feature_dim=16, embed_dim=8, hidden_dim=12)
    feats, tokens = torch.randn(3, 16), torch.randint(0, 50, (3, 7))
    assert decoder(feats, tokens).shape == (3, 7, 50)
    logits, _ = decoder.step(tokens[:, 0], decoder.init_state(feats))
    assert logits.shape == (3, 50)


def test_greedy_decode_returns_one_caption_per_image():
    from src.captioning.decoder import RNNDecoder
    from src.captioning.generate import greedy_decode
    from src.captioning.vocab import Vocabulary

    vocab = run(Vocabulary.build, ['a red bird'] * 5, min_freq=5)
    decoder = run(RNNDecoder, vocab_size=len(vocab), feature_dim=16, embed_dim=8, hidden_dim=12).eval()
    captions = run(greedy_decode, decoder, torch.randn(2, 16), vocab, max_len=5)
    assert len(captions) == 2 and all(isinstance(c, str) for c in captions)


# ---- metrics (Member 1) ----

def test_image_metrics_on_identical_images():
    from src.evaluation.generation_metrics import mae, psnr, ssim

    img = torch.rand(2, 3, 32, 32)
    assert run(mae, img, img) == pytest.approx(0.0)
    assert math.isinf(run(psnr, img, img)) or run(psnr, img, img) > 60
    assert run(ssim, img, img) == pytest.approx(1.0, abs=1e-3)


def test_text_metrics_on_identical_captions():
    from src.evaluation.generation_metrics import bleu, rouge_l

    hyp = [['a', 'small', 'bird', 'with', 'a', 'red', 'crown']]
    refs = [[hyp[0]]]
    assert run(bleu, refs, hyp)['bleu4'] == pytest.approx(1.0)
    assert run(rouge_l, refs, hyp) == pytest.approx(1.0)
