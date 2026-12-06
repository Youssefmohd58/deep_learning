"""Deterministic training-only caption vocabulary and token IDs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from src.captioning.typos import apply_typo_map
from src.data.captions import WORD, clean_captions, split_captions

PAD, START, END, UNK = '<pad>', '<start>', '<end>', '<unk>'
SPECIAL_TOKENS = (PAD, START, END, UNK)
PAD_ID, START_ID, END_ID, UNK_ID = 0, 1, 2, 3
MIN_FREQ = 5
MAX_LEN = 30


def tokenize(caption: str) -> list[str]:
    """Use the Milestone 1 word pattern and apply reviewed corrections."""
    return apply_typo_map(WORD.findall(caption.lower()))


class Vocabulary:
    """Word-to-ID mapping with reserved IDs 0–3."""

    def __init__(self, words: list[str]):
        self.words = list(dict.fromkeys((*SPECIAL_TOKENS, *words)))
        self.word_to_id = {word: index for index, word in enumerate(self.words)}

    @classmethod
    def build(cls, captions: list[str], min_freq: int = MIN_FREQ) -> 'Vocabulary':
        """Count corrected words in training captions, before truncation."""
        if min_freq < 1:
            raise ValueError('min_freq must be positive')
        counts = Counter(word for caption in captions for word in tokenize(caption))
        return cls(sorted(word for word, count in counts.items() if count >= min_freq))

    def __len__(self) -> int:
        return len(self.words)

    def encode(self, caption: str, max_len: int = MAX_LEN) -> list[int]:
        if max_len < 2:
            raise ValueError('max_len must leave room for the start and end tokens')
        ids = [self.word_to_id.get(word, UNK_ID) for word in tokenize(caption)[:max_len - 2]]
        return [START_ID, *ids, END_ID]

    def decode(self, ids: list[int]) -> str:
        words = []
        for index in ids:
            if index == END_ID:
                break
            if index not in (PAD_ID, START_ID):
                words.append(self.words[index] if 0 <= index < len(self) else UNK)
        return ' '.join(words)

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.words, indent=2) + '\n', encoding='utf-8')
        return path

    @classmethod
    def load(cls, path) -> 'Vocabulary':
        words = json.loads(Path(path).read_text(encoding='utf-8'))
        if (not isinstance(words, list) or not all(isinstance(word, str) for word in words)
                or words[:len(SPECIAL_TOKENS)] != list(SPECIAL_TOKENS)
                or len(set(words)) != len(words)):
            raise ValueError(f'Invalid vocabulary or reserved token IDs: {path}')
        return cls(words)


def main():
    """Build the configured vocabulary using only manifest training rows."""
    from src.data.hf import load_cub
    from src.data.split import load_split
    from src.utils.config import load_config, project_path

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--config', default='configs/caption.yaml')
    args = parser.parse_args()
    cfg = load_config(args.config)
    data = cfg['data']
    dataset = load_cub(cfg, splits=('train',))['train']
    rows, _, _ = load_split(cfg, dataset['label'])
    descriptions = dataset.select(rows)['description']
    captions = [caption for description in descriptions
                for caption in clean_captions(split_captions(description))[0]]
    vocab = Vocabulary.build(captions, data['min_word_freq'])
    max_len = data['max_caption_len']
    unknown = total = 0
    for caption in captions:
        words = vocab.encode(caption, max_len)[1:-1]
        unknown += words.count(UNK_ID)
        total += len(words)
    path = vocab.save(project_path(data['vocab_file']))
    print(json.dumps({'path': str(path), 'training_images': len(rows), 'training_captions': len(captions),
                      'vocabulary_size': len(vocab), 'unknown_tokens': unknown, 'word_tokens': total,
                      'unknown_share': unknown / total if total else 0.0}, indent=2))


if __name__ == '__main__':
    main()
