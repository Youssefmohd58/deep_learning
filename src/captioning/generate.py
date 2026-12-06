"""Caption generation. Owner: Member 3 (task 3.3).

Both functions work with any CaptionDecoder (they only use init_state and step) and
return one decoded sentence per image, stopping at END_ID or max_len.
"""
from __future__ import annotations

import torch


@torch.inference_mode()
def greedy_decode(decoder, features: torch.Tensor, vocab, max_len: int = 30) -> list[str]:
    raise NotImplementedError('Task 3.3 (Member 3): greedy_decode')


@torch.inference_mode()
def beam_search(decoder, features: torch.Tensor, vocab, beam_size: int = 3,
                max_len: int = 30) -> list[str]:
    raise NotImplementedError('Task 3.3 (Member 3): beam_search')
