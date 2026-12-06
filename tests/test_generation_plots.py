import matplotlib
import torch

matplotlib.use('Agg')

from src.visualization.generation import plot_caption_cards, plot_caption_lengths, plot_colorization_grid


def test_save_generation_figures(tmp_path):
    lightness = torch.full((1, 1, 16, 16), 50.0)
    ab = torch.zeros(1, 2, 16, 16)
    images = torch.rand(1, 3, 16, 16)
    hypotheses = ['a small bird']
    references = [[['this', 'bird', 'is', 'small'], 'a small bird with a red crown']]

    paths = (
        plot_colorization_grid(lightness, ab, ab, tmp_path / 'color.png'),
        plot_caption_cards(images, hypotheses, references, tmp_path / 'captions.png'),
        plot_caption_lengths(hypotheses, references, tmp_path / 'lengths.png'),
    )
    assert all(path.read_bytes().startswith(b'\x89PNG') for path in paths)
