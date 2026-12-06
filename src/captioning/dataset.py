"""Caption dataset and batching. Owner: Member 1 (task 1.4, due 8 Dec).

Contract:
* CaptionDataset yields one (feature, token_ids) pair per (image, caption):
    feature   : the cached encoder feature of the image, [F] (pooled) or [49, F] (7x7 grid)
    token_ids : LongTensor [T] from Vocabulary.encode (starts with START_ID, ends with END_ID)
* references(i) returns every reference caption of image i (token lists) for BLEU/ROUGE.
* collate_captions pads a batch with PAD_ID:
    features [B, ...], tokens [B, T_max], lengths [B] (lengths before padding)
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset


class CaptionDataset(Dataset):
    def __init__(self, features: torch.Tensor, captions: list[list[str]], vocab, max_len: int = 30):
        """features: [N, ...] one row per image; captions[i]: the raw captions of image i."""
        raise NotImplementedError('Task 1.4 (Member 1): CaptionDataset')

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index):
        raise NotImplementedError

    @property
    def num_images(self) -> int:
        raise NotImplementedError

    def references(self, image_index: int) -> list[list[str]]:
        raise NotImplementedError


def collate_captions(batch):
    raise NotImplementedError('Task 1.4 (Member 1): collate_captions')
