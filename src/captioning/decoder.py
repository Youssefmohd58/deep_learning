"""Caption decoders. Owner: Member 3 (tasks 3.2 and 3.5).

Every decoder (LSTM, GRU, attention, Transformer) implements the same methods, so training
(train.py) and generation (generate.py) work with any of them unchanged:

    forward(features, tokens)    -> logits [B, T, V]       teacher forcing: logits[:, t] predicts tokens[:, t + 1]
    init_state(features)         -> state                   anything the decoder needs to carry
    step(prev_tokens, state)     -> (logits [B, V], state)  one generation step; prev_tokens [B]
    reorder_state(state, index)  -> state                   keep/duplicate batch rows (used by beam search)

features is [B, F] (pooled) or [B, 49, F] (7x7 grid, for attention).

Training feeds tokens[:, :-1] (starting with <start>) and compares the logits with
tokens[:, 1:] (ending with <end>); at generation time the model's own previous word is fed
back in through step(). forward() and step() must agree, which the tests check.
"""
from __future__ import annotations

import torch
from torch import nn

from src.captioning.vocab import PAD_ID


def _select(state, index: torch.Tensor, dim: int):
    """index_select every tensor inside a (possibly nested) tuple/list state."""
    if isinstance(state, torch.Tensor):
        return state.index_select(dim, index)
    if isinstance(state, (tuple, list)):
        return type(state)(_select(s, index, dim) for s in state)
    if state is None:
        return None
    raise TypeError(f'Cannot reorder a decoder state of type {type(state).__name__}')


class CaptionDecoder(nn.Module):
    """Base class: the interface above. Subclasses implement forward, init_state and step."""

    state_batch_dim = 1  # RNN states are [num_layers, B, hidden]; attention decoders may use 0

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def init_state(self, features: torch.Tensor):
        raise NotImplementedError

    def step(self, prev_tokens: torch.Tensor, state):
        raise NotImplementedError

    def reorder_state(self, state, index: torch.Tensor):
        return _select(state, index, self.state_batch_dim)


class RNNDecoder(CaptionDecoder):
    """Baseline (task 3.2): image feature -> initial hidden state, then an LSTM (or GRU) over words.

    The image is seen once, as the starting memory of the RNN ("show and tell" style). A
    7x7 grid feature is averaged first, so the same decoder works with either cache.
    """

    def __init__(self, vocab_size: int, feature_dim: int = 1280, embed_dim: int = 256,
                 hidden_dim: int = 512, num_layers: int = 1, dropout: float = 0.3, cell: str = 'lstm'):
        super().__init__()
        if cell not in ('lstm', 'gru'):
            raise ValueError(f"cell must be 'lstm' or 'gru', got {cell!r}")
        self.cell, self.num_layers, self.hidden_dim = cell, int(num_layers), int(hidden_dim)
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        # image feature -> initial h (and c for the LSTM), one per layer
        n_states = 2 if cell == 'lstm' else 1
        self.init_proj = nn.Sequential(nn.Linear(feature_dim, n_states * self.num_layers * self.hidden_dim),
                                       nn.Tanh())
        rnn = nn.LSTM if cell == 'lstm' else nn.GRU
        self.rnn = rnn(embed_dim, hidden_dim, num_layers=self.num_layers, batch_first=True,
                       dropout=dropout if self.num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def init_state(self, features: torch.Tensor):
        if features.dim() == 3:                      # [B, 49, F] grid -> [B, F]
            features = features.mean(dim=1)
        b = features.shape[0]
        s = self.init_proj(features.float()).view(b, -1, self.num_layers, self.hidden_dim)
        s = s.permute(1, 2, 0, 3).contiguous()       # [n_states, layers, B, hidden]
        return (s[0], s[1]) if self.cell == 'lstm' else s[0]

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(self.dropout(self.embed(tokens)), self.init_state(features))
        return self.out(self.dropout(out))           # [B, T, V]

    def step(self, prev_tokens: torch.Tensor, state):
        out, state = self.rnn(self.dropout(self.embed(prev_tokens.unsqueeze(1))), state)
        return self.out(self.dropout(out[:, 0])), state


class AttentionDecoder(CaptionDecoder):
    """Task 3.5: "show, attend and tell" style LSTM that looks at the 7x7 grid at every word.

    The pooled decoder sees one averaged vector for the whole photo, so the colour of the
    wings and the shape of the beak are mixed together. Here, before each word, additive
    (Bahdanau) attention scores the 49 grid cells against the current hidden state:
        e_i = v . tanh(W_f f_i + W_h h)      alpha = softmax(e)      context = sum_i alpha_i f_i
    A sigmoid gate from h scales the context (lets the model ignore the image for words like
    "the" or "has"), and the LSTM cell reads [word embedding, gated context].

    The state is (h, c, grid, projected grid), all with the batch first, so beam search can
    reorder it. forward() runs step() over the sentence, so the two always agree. The
    attention weights of the last step are kept in `last_attention` [B, 49] for figures, and
    forward() keeps every step's weights, still attached to the graph, in `forward_attention`
    [B, T, 49] for the attention regulariser (train.attention_penalty).
    """

    state_batch_dim = 0

    def __init__(self, vocab_size: int, feature_dim: int = 1280, embed_dim: int = 256,
                 hidden_dim: int = 512, num_layers: int = 1, dropout: float = 0.3,
                 attention_dim: int | None = None):
        super().__init__()
        if int(num_layers) != 1:
            raise ValueError('AttentionDecoder uses a single LSTM cell (num_layers=1)')
        attention_dim = int(attention_dim or hidden_dim)
        self.hidden_dim = int(hidden_dim)
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.init_h = nn.Linear(feature_dim, hidden_dim)
        self.init_c = nn.Linear(feature_dim, hidden_dim)
        self.att_feature = nn.Linear(feature_dim, attention_dim)
        self.att_hidden = nn.Linear(hidden_dim, attention_dim)
        self.att_score = nn.Linear(attention_dim, 1)
        self.gate = nn.Linear(hidden_dim, feature_dim)
        self.cell = nn.LSTMCell(embed_dim + feature_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)
        self.last_attention = None
        self.forward_attention = None

    def init_state(self, features: torch.Tensor):
        grid = features.float()
        if grid.dim() == 2:                           # pooled [B, F]: a 1-cell "grid" still works
            grid = grid.unsqueeze(1)
        mean = grid.mean(dim=1)
        h, c = torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))
        return h, c, grid, self.att_feature(grid)

    def attend(self, h: torch.Tensor, grid: torch.Tensor, projected: torch.Tensor):
        scores = self.att_score(torch.tanh(projected + self.att_hidden(h).unsqueeze(1))).squeeze(2)
        alpha = torch.softmax(scores, dim=1)          # [B, N]
        context = (alpha.unsqueeze(2) * grid).sum(dim=1)
        return context * torch.sigmoid(self.gate(h)), alpha

    def _step(self, prev_tokens: torch.Tensor, state):
        h, c, grid, projected = state
        context, alpha = self.attend(h, grid, projected)
        h, c = self.cell(torch.cat([self.dropout(self.embed(prev_tokens)), context], dim=1), (h, c))
        return self.out(self.dropout(h)), (h, c, grid, projected), alpha

    def step(self, prev_tokens: torch.Tensor, state):
        logits, state, alpha = self._step(prev_tokens, state)
        self.last_attention = alpha.detach()
        return logits, state

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        state, logits, alphas = self.init_state(features), [], []
        for t in range(tokens.shape[1]):
            step_logits, state, alpha = self._step(tokens[:, t], state)
            logits.append(step_logits)
            alphas.append(alpha)
        self.forward_attention = torch.stack(alphas, dim=1)        # [B, T, N], keeps gradients
        self.last_attention = alphas[-1].detach()
        return torch.stack(logits, dim=1)            # [B, T, V]


DECODERS = ('lstm', 'gru', 'attention')


def build_decoder(name: str, vocab_size: int, feature_dim: int, **kwargs) -> CaptionDecoder:
    """Decoder by its config name (model.decoder in configs/caption.yaml)."""
    if name in ('lstm', 'gru'):
        return RNNDecoder(vocab_size, feature_dim, cell=name, **kwargs)
    if name == 'attention':
        return AttentionDecoder(vocab_size, feature_dim, **kwargs)
    raise ValueError(f'Unknown decoder {name!r}; choose from {DECODERS}')
