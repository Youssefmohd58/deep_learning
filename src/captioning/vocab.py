"""Tokenizer and vocabulary. Owner: Member 1 (task 1.3, due 7 Dec).

Agreed conventions (Milestone 2 plan, section 3):
* words seen at least 5 times in the training captions, plus four special tokens
  whose ids are fixed below (the decoder and the padding code rely on them);
* captions are lower-cased, cleaned with src.data.captions, typo-corrected with
  src.captioning.typos, and cut to at most MAX_LEN tokens including <start> and <end>.
"""
from __future__ import annotations

from pathlib import Path

PAD, START, END, UNK = '<pad>', '<start>', '<end>', '<unk>'
SPECIAL_TOKENS = (PAD, START, END, UNK)
PAD_ID, START_ID, END_ID, UNK_ID = 0, 1, 2, 3
MIN_FREQ = 5
MAX_LEN = 30


def tokenize(caption: str) -> list[str]:
    """One caption -> lower-case word tokens (typo map applied, punctuation dropped)."""
    raise NotImplementedError('Task 1.3 (Member 1): tokenize')


class Vocabulary:
    """Word <-> id mapping. Ids 0-3 are always PAD, START, END, UNK."""

    def __init__(self, words: list[str]):
        raise NotImplementedError('Task 1.3 (Member 1): Vocabulary')

    @classmethod
    def build(cls, captions: list[str], min_freq: int = MIN_FREQ) -> 'Vocabulary':
        """Vocabulary from the TRAINING captions only (never validation or test)."""
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def encode(self, caption: str, max_len: int = MAX_LEN) -> list[int]:
        """'a red bird' -> [START_ID, id(a), id(red), id(bird), END_ID]; unknown words -> UNK_ID."""
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        """Ids -> sentence; stops at END_ID and drops PAD/START tokens."""
        raise NotImplementedError

    def save(self, path) -> Path:
        raise NotImplementedError

    @classmethod
    def load(cls, path) -> 'Vocabulary':
        raise NotImplementedError
