"""Caption one photo end to end (encoder + decoder + vocabulary). Owner: Member 3 (tasks 3.3, 3.9).

Contract (called by `python -m src.cli predict --task caption` and the end-to-end demo):
    captioner = load_captioner('checkpoints/caption_lstm_best.pt', device)
    text = caption_image(captioner, pil_image, method='beam', beam_size=3, max_len=30)
"""
from __future__ import annotations


def load_captioner(path, device='cpu'):
    """Caption checkpoint -> an object holding the frozen encoder, the decoder and the vocabulary."""
    raise NotImplementedError('Task 3.3 (Member 3): load_captioner')


def caption_image(captioner, image, method: str = 'beam', beam_size: int = 3, max_len: int = 30) -> str:
    raise NotImplementedError('Task 3.3 (Member 3): caption_image')
