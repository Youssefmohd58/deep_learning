"""One sample per caption, with all references available by image index."""
from __future__ import annotations

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.captioning.vocab import MAX_LEN, PAD_ID, Vocabulary, tokenize


class CaptionDataset(Dataset):
    def __init__(self, features, captions: list[list[str]], vocab: Vocabulary, max_len: int = MAX_LEN):
        """Supply one cached feature or preprocessed image tensor per image."""
        if len(features) != len(captions):
            raise ValueError('Expected one group of captions per feature or image')
        self.features = features
        self._references = [[tokenize(caption) for caption in group] for group in captions]
        self._samples = [(image_index, torch.tensor(vocab.encode(caption, max_len), dtype=torch.long))
                         for image_index, group in enumerate(captions) for caption in group]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index):
        image_index, ids = self._samples[index]
        return self.features[image_index], ids

    @property
    def num_images(self) -> int:
        return len(self._references)

    def references(self, image_index: int) -> list[list[str]]:
        return [tokens.copy() for tokens in self._references[image_index]]


def collate_captions(batch):
    features, tokens = zip(*batch)
    lengths = torch.tensor([len(ids) for ids in tokens], dtype=torch.long)
    return torch.stack(features), pad_sequence(tokens, batch_first=True, padding_value=PAD_ID), lengths
