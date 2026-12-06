import torch

from src.captioning.dataset import CaptionDataset, collate_captions
from src.captioning.vocab import END_ID, START_ID, UNK_ID, Vocabulary, tokenize
from src.colorization.data import ColorizationDataset, rgb_to_lab, to_model_input, to_rgb
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_transform


def test_colorization_recovers_rgb_from_manifest_order(fake_hf):
    dataset = ColorizationDataset(fake_hf, [5, 2], image_size=24)
    x, ab = dataset[0]
    rgb = build_transform(24, normalize=False)(fake_hf[5]['image'])
    l_channel = rgb_to_lab(rgb)[:1]

    assert torch.allclose(x, to_model_input(l_channel))
    mean = x.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(3, 1, 1)
    assert torch.allclose(x * std + mean, l_channel.expand_as(x) / 100, atol=1e-6)
    recovered = to_rgb(l_channel.unsqueeze(0), ab.unsqueeze(0))
    assert torch.allclose(recovered[0], rgb, atol=2e-5)


def test_reviewed_typos_and_unknown_vocab_words():
    assert tokenize('Smalll yellowy bird with supercillaries.') == [
        'small', 'yellowy', 'bird', 'with', 'superciliaries']
    vocab = Vocabulary.build(['a red bird'] * 5)
    assert vocab.encode('yellowy bird too long', max_len=4) == [
        START_ID, UNK_ID, vocab.word_to_id['bird'], END_ID]


def test_image_caption_pairs_and_full_references():
    images = torch.randn(2, 3, 8, 8)
    groups = [['a blac bird', 'a very small bird'], ['the green bird flies']]
    vocab = Vocabulary.build(sum(groups, []), min_freq=1)
    dataset = CaptionDataset(images, groups, vocab, max_len=4)

    assert len(dataset) == 3
    assert dataset.num_images == 2
    assert dataset.references(0) == [['a', 'black', 'bird'], ['a', 'very', 'small', 'bird']]
    features, tokens, lengths = collate_captions([dataset[1], dataset[2]])
    assert torch.equal(features, images)
    assert tokens.shape == (2, 4)
    assert lengths.tolist() == [4, 4]
