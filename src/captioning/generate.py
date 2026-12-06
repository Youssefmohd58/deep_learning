"""Caption generation. Owner: Member 3 (task 3.3).

Both functions work with any CaptionDecoder (they only use init_state, step and
reorder_state) and return one decoded sentence per image. Generation starts from <start>
and stops at <end> or after max_len generated tokens.

* greedy_decode: always takes the single most likely next word. Fast, but one early
  choice can never be undone.
* beam_search: keeps the beam_size best partial captions at every step, so a caption
  that starts with a less likely word can still win if it ends up more likely overall.
  Scores are summed log-probabilities divided by length ** length_penalty, otherwise the
  search would favour very short captions (every extra word lowers the total).
"""
from __future__ import annotations

import torch

from src.captioning.vocab import END_ID, PAD_ID, START_ID


@torch.inference_mode()
def greedy_ids(decoder, features: torch.Tensor, max_len: int = 30) -> torch.Tensor:
    """[B, L] generated token ids (L <= max_len), padded with PAD_ID after <end>."""
    b = features.shape[0]
    state = decoder.init_state(features)
    tokens = torch.full((b,), START_ID, dtype=torch.long, device=features.device)
    done = torch.zeros(b, dtype=torch.bool, device=features.device)
    out = []
    for _ in range(max_len):
        logits, state = decoder.step(tokens, state)
        tokens = logits.argmax(dim=-1)
        tokens = tokens.masked_fill(done, PAD_ID)
        out.append(tokens)
        done |= tokens == END_ID
        if bool(done.all()):
            break
    return torch.stack(out, dim=1)


@torch.inference_mode()
def beam_ids(decoder, features: torch.Tensor, beam_size: int = 3, max_len: int = 30,
             length_penalty: float = 0.7) -> torch.Tensor:
    """[B, L] token ids of the best beam per image, padded with PAD_ID after <end>."""
    b, k = features.shape[0], int(beam_size)
    if k < 1:
        raise ValueError('beam_size must be at least 1')
    device = features.device
    state = decoder.init_state(features.repeat_interleave(k, dim=0))   # rows: image0 beam0..k-1, image1 ...
    tokens = torch.full((b * k,), START_ID, dtype=torch.long, device=device)
    scores = torch.full((b, k), float('-inf'), device=device)
    scores[:, 0] = 0.0                                                  # all beams start identical: keep one
    seqs = torch.empty((b * k, 0), dtype=torch.long, device=device)
    finished = torch.zeros(b * k, dtype=torch.bool, device=device)

    for _ in range(max_len):
        logits, state = decoder.step(tokens, state)
        logp = torch.log_softmax(logits.float(), dim=-1)               # [B*k, V]
        vocab = logp.shape[-1]
        # a finished beam may only continue with PAD, at no cost, so its score stays fixed
        logp[finished] = float('-inf')
        logp[finished, PAD_ID] = 0.0
        candidates = (scores.view(-1, 1) + logp).view(b, k * vocab)
        scores, flat = candidates.topk(k, dim=1)                        # best k of all k*V continuations
        parent = flat // vocab
        word = (flat % vocab).view(-1)
        rows = (torch.arange(b, device=device).unsqueeze(1) * k + parent).view(-1)
        seqs = torch.cat([seqs[rows], word.unsqueeze(1)], dim=1)
        finished = finished[rows] | (word == END_ID)
        state = decoder.reorder_state(state, rows)
        tokens = word
        if bool(finished.all()):
            break

    lengths = (seqs != PAD_ID).sum(dim=1).clamp(min=1).view(b, k).float()
    best = (scores / lengths ** length_penalty).argmax(dim=1)
    return seqs.view(b, k, -1)[torch.arange(b, device=device), best]


def _to_text(ids: torch.Tensor, vocab) -> list[str]:
    return [vocab.decode(row.tolist()) for row in ids.cpu()]


def greedy_decode(decoder, features: torch.Tensor, vocab, max_len: int = 30) -> list[str]:
    decoder.eval()
    return _to_text(greedy_ids(decoder, features, max_len), vocab)


def beam_search(decoder, features: torch.Tensor, vocab, beam_size: int = 3,
                max_len: int = 30, length_penalty: float = 0.7) -> list[str]:
    decoder.eval()
    return _to_text(beam_ids(decoder, features, beam_size, max_len, length_penalty), vocab)
