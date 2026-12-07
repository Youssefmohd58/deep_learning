"""Tasks 3.2 and 3.3: caption decoder and generation, on random features (CPU, seconds).

A tiny stand-in vocabulary is used here so these tests do not depend on Member 1's
Vocabulary (task 1.3); generation only needs the fixed special-token ids and decode().
"""
import math

import pytest
import torch

from src.captioning.decoder import AttentionDecoder, CaptionDecoder, RNNDecoder, build_decoder
from src.captioning.generate import beam_ids, beam_search, greedy_decode, greedy_ids
from src.captioning.vocab import END_ID, PAD_ID, START_ID

WORDS = ['<pad>', '<start>', '<end>', '<unk>', 'a', 'b', 'c']   # ids 4, 5, 6 = a, b, c
A, B, C = 4, 5, 6


class TinyVocab:
    def __len__(self):
        return len(WORDS)

    def decode(self, ids):
        words = []
        for i in ids:
            if i == END_ID:
                break
            if i not in (PAD_ID, START_ID):
                words.append(WORDS[i])
        return ' '.join(words)


class TableDecoder(CaptionDecoder):
    """Next-word probabilities depend only on the previous word: a known 'language model'.

    From <start>: a 0.5, b 0.4.   After a: c 0.4, <end> 0.3.   After b: <end> 0.9.   After c: <end> 1.0.
    Greedy picks a -> c -> <end> (0.5 * 0.4 * 1.0 = 0.20); the best caption is b -> <end> (0.4 * 0.9 = 0.36).
    """

    def __init__(self):
        super().__init__()
        p = torch.full((len(WORDS), len(WORDS)), 1e-6)
        p[START_ID, A], p[START_ID, B], p[START_ID, C] = 0.5, 0.4, 0.1
        p[A, C], p[A, END_ID], p[A, B] = 0.4, 0.3, 0.3
        p[B, END_ID], p[B, C] = 0.9, 0.1
        p[C, END_ID] = 1.0
        p[PAD_ID, PAD_ID] = p[END_ID, PAD_ID] = 1.0
        self.register_buffer('logp', (p / p.sum(1, keepdim=True)).log())

    def init_state(self, features):
        return torch.zeros(1, features.shape[0], 1)       # dummy [layers, B, 1] state, exercises reorder

    def step(self, prev_tokens, state):
        return self.logp[prev_tokens], state


@pytest.fixture
def lstm():
    torch.manual_seed(0)
    return RNNDecoder(vocab_size=len(WORDS), feature_dim=16, embed_dim=8, hidden_dim=12, dropout=0.3).eval()


# ---- 3.2 decoder ----

@pytest.mark.parametrize('cell', ['lstm', 'gru'])
def test_forward_and_step_agree(cell):
    """Teacher-forced forward() and word-by-word step() must give the same logits (eval mode)."""
    torch.manual_seed(0)
    dec = RNNDecoder(len(WORDS), feature_dim=16, embed_dim=8, hidden_dim=12, num_layers=2, cell=cell).eval()
    feats, tokens = torch.randn(3, 16), torch.randint(0, len(WORDS), (3, 6))
    with torch.no_grad():
        full = dec(feats, tokens)
        state, steps = dec.init_state(feats), []
        for t in range(tokens.shape[1]):
            logits, state = dec.step(tokens[:, t], state)
            steps.append(logits)
    assert full.shape == (3, 6, len(WORDS))
    assert torch.allclose(full, torch.stack(steps, 1), atol=1e-5)


def test_grid_features_are_averaged(lstm):
    grid = torch.randn(2, 49, 16)
    with torch.no_grad():
        assert torch.allclose(lstm(grid, torch.ones(2, 3, dtype=torch.long)),
                              lstm(grid.mean(1), torch.ones(2, 3, dtype=torch.long)), atol=1e-6)


def test_lstm_learns_a_tiny_batch():
    """Sanity check of the training signal: the loss on 4 captions must fall quickly."""
    torch.manual_seed(0)
    dec = RNNDecoder(len(WORDS), feature_dim=16, embed_dim=16, hidden_dim=32, dropout=0.0)
    feats = torch.randn(4, 16)
    tokens = torch.tensor([[START_ID, A, C, END_ID], [START_ID, B, END_ID, PAD_ID],
                           [START_ID, A, B, END_ID], [START_ID, C, END_ID, PAD_ID]])
    opt = torch.optim.Adam(dec.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=PAD_ID)
    losses = []
    for _ in range(60):
        logits = dec(feats, tokens[:, :-1])
        loss = loss_fn(logits.reshape(-1, len(WORDS)), tokens[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.2 * losses[0]


def test_build_decoder_by_config_name():
    assert build_decoder('gru', 10, 16, hidden_dim=8).cell == 'gru'
    assert isinstance(build_decoder('attention', 10, 16, hidden_dim=8), AttentionDecoder)
    with pytest.raises(ValueError, match='Unknown decoder'):
        build_decoder('transformer', 10, 16)
    with pytest.raises(ValueError):
        RNNDecoder(10, cell='rnn')


# ---- 3.3 generation ----

def test_greedy_follows_the_most_likely_word():
    assert greedy_decode(TableDecoder(), torch.zeros(2, 1), TinyVocab()) == ['a c', 'a c']


def test_beam_search_finds_the_more_likely_caption():
    assert beam_search(TableDecoder(), torch.zeros(2, 1), TinyVocab(), beam_size=3) == ['b', 'b']
    # same probabilities without the length penalty: 0.36 > 0.20, still 'b'
    assert beam_search(TableDecoder(), torch.zeros(1, 1), TinyVocab(), beam_size=2,
                       length_penalty=0.0) == ['b']


def test_beam_of_one_equals_greedy(lstm):
    feats = torch.randn(4, 16)
    g, b = greedy_ids(lstm, feats, max_len=8), beam_ids(lstm, feats, beam_size=1, max_len=8)
    assert torch.equal(g, b[:, :g.shape[1]]) and bool((b[:, g.shape[1]:] == PAD_ID).all())


def test_generation_respects_max_len_and_pads_after_end(lstm):
    ids = greedy_ids(lstm, torch.randn(5, 16), max_len=4)
    assert ids.shape[0] == 5 and ids.shape[1] <= 4
    for row in ids.tolist():
        if END_ID in row:
            assert all(t == PAD_ID for t in row[row.index(END_ID) + 1:])
    captions = beam_search(lstm, torch.randn(3, 16), TinyVocab(), beam_size=3, max_len=4)
    assert len(captions) == 3 and all(len(c.split()) <= 4 for c in captions)


def test_beam_scores_are_proper_log_probabilities():
    """With the table decoder the best beam's probability is exactly 0.4 * 0.9."""
    dec = TableDecoder()
    logp = dec.logp
    ids = beam_ids(dec, torch.zeros(1, 1), beam_size=3, length_penalty=0.0)[0].tolist()
    total, prev = 0.0, START_ID
    for t in ids:
        if t == PAD_ID:
            break
        total += float(logp[prev, t])
        prev = t
    assert math.isclose(math.exp(total), 0.4 * 0.9, rel_tol=1e-3)


# ---- 3.5 attention decoder ----

@pytest.fixture
def attention():
    torch.manual_seed(0)
    return AttentionDecoder(len(WORDS), feature_dim=16, embed_dim=8, hidden_dim=12, dropout=0.3).eval()


def test_attention_forward_and_step_agree(attention):
    grid, tokens = torch.randn(3, 49, 16), torch.randint(0, len(WORDS), (3, 6))
    with torch.no_grad():
        full = attention(grid, tokens)
        state, steps = attention.init_state(grid), []
        for t in range(tokens.shape[1]):
            logits, state = attention.step(tokens[:, t], state)
            steps.append(logits)
    assert full.shape == (3, 6, len(WORDS))
    assert torch.allclose(full, torch.stack(steps, 1), atol=1e-5)


def test_attention_weights_are_a_distribution_over_the_grid(attention):
    with torch.no_grad():
        attention.step(torch.full((2,), START_ID), attention.init_state(torch.randn(2, 49, 16)))
    alpha = attention.last_attention
    assert alpha.shape == (2, 49) and bool((alpha >= 0).all())
    assert torch.allclose(alpha.sum(1), torch.ones(2), atol=1e-5)


def test_attention_looks_at_the_grid_not_just_its_mean(attention):
    """Two grids with the same mean but different cells must give different words' scores."""
    grid = torch.randn(1, 49, 16)
    shuffled = grid.clone()
    shuffled[0, 0], shuffled[0, 1] = grid[0, 0] + 5, grid[0, 1] - 5      # same mean, different cells
    tokens = torch.full((1, 1), START_ID)
    with torch.no_grad():
        assert not torch.allclose(attention(grid, tokens), attention(shuffled, tokens))


def test_beam_search_works_with_attention(attention):
    """Beam search reorders the batch-first attention state; beam 1 must still equal greedy."""
    grid = torch.randn(4, 49, 16)
    g, b = greedy_ids(attention, grid, max_len=8), beam_ids(attention, grid, beam_size=1, max_len=8)
    assert torch.equal(g, b[:, :g.shape[1]])
    assert beam_ids(attention, grid, beam_size=3, max_len=8).shape[0] == 4


def test_attention_learns_a_tiny_batch():
    torch.manual_seed(0)
    dec = AttentionDecoder(len(WORDS), feature_dim=16, embed_dim=16, hidden_dim=32, dropout=0.0)
    grid = torch.randn(4, 49, 16)
    tokens = torch.tensor([[START_ID, A, C, END_ID], [START_ID, B, END_ID, PAD_ID],
                           [START_ID, A, B, END_ID], [START_ID, C, END_ID, PAD_ID]])
    opt = torch.optim.Adam(dec.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=PAD_ID)
    losses = []
    for _ in range(60):
        loss = loss_fn(dec(grid, tokens[:, :-1]).reshape(-1, len(WORDS)), tokens[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.2 * losses[0]


# ---- no repeated phrases ----

def _repeats(row, n):
    words = [t for t in row if t not in (PAD_ID, END_ID)]
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return len(grams) != len(set(grams))


class LoopDecoder(TableDecoder):
    """Wants to loop forever: a -> b -> a -> b ... (never <end> as the top word)."""

    def __init__(self):
        super().__init__()
        p = torch.full((len(WORDS), len(WORDS)), 1e-3)
        p[START_ID, A] = 0.9
        p[A, B], p[A, C] = 0.8, 0.1
        p[B, A], p[B, END_ID] = 0.8, 0.1
        p[C, END_ID] = 0.9
        p[END_ID, PAD_ID] = p[PAD_ID, PAD_ID] = 1.0
        self.logp = (p / p.sum(1, keepdim=True)).log()


def test_without_blocking_the_loop_repeats():
    ids = greedy_ids(LoopDecoder(), torch.zeros(1, 1), max_len=8)[0].tolist()
    assert ids == [A, B, A, B, A, B, A, B] and _repeats(ids, 2)


@pytest.mark.parametrize('n', [2, 3])
def test_no_repeat_ngram_blocks_the_loop(n):
    for ids in (greedy_ids(LoopDecoder(), torch.zeros(1, 1), max_len=8, no_repeat_ngram=n),
                beam_ids(LoopDecoder(), torch.zeros(1, 1), beam_size=3, max_len=8, no_repeat_ngram=n)):
        assert not _repeats(ids[0].tolist(), n)
    # n=2: after "a b a" the pair "a b" is used up, so the loop has to leave through c or <end>
    assert greedy_ids(LoopDecoder(), torch.zeros(1, 1), max_len=8, no_repeat_ngram=2)[0].tolist()[:3] == [A, B, A]


def test_no_repeat_ngram_on_a_random_lstm(lstm):
    feats = torch.randn(6, 16)
    for ids in (greedy_ids(lstm, feats, max_len=20, no_repeat_ngram=3),
                beam_ids(lstm, feats, beam_size=3, max_len=20, no_repeat_ngram=3)):
        assert not any(_repeats(row, 3) for row in ids.tolist())
