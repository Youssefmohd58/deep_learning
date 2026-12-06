"""Caption decoders. Owner: Member 3 (tasks 3.2 and 3.5).

Every decoder (LSTM, GRU, attention, Transformer) implements the same three methods, so
training (train.py) and generation (generate.py) work with any of them unchanged:

    forward(features, tokens)  -> logits [B, T, V]     teacher forcing; tokens [B, T] start with START_ID
    init_state(features)       -> state                 anything the decoder needs to carry
    step(prev_tokens, state)   -> (logits [B, V], state) one generation step; prev_tokens [B]

features is [B, F] (pooled) or [B, 49, F] (7x7 grid, for attention).
"""
from __future__ import annotations

import torch
from torch import nn


class CaptionDecoder(nn.Module):
    """Base class: the interface above. Subclasses implement all three methods."""

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def init_state(self, features: torch.Tensor):
        raise NotImplementedError

    def step(self, prev_tokens: torch.Tensor, state):
        raise NotImplementedError


class RNNDecoder(CaptionDecoder):
    """Baseline: image feature -> initial hidden state, then an LSTM (or GRU) over word embeddings."""

    def __init__(self, vocab_size: int, feature_dim: int = 1280, embed_dim: int = 256,
                 hidden_dim: int = 512, num_layers: int = 1, dropout: float = 0.3, cell: str = 'lstm'):
        super().__init__()
        raise NotImplementedError('Task 3.2 (Member 3): RNNDecoder')
