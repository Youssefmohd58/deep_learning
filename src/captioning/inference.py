"""Caption one photo end to end (encoder + decoder + vocabulary). Owner: Member 3 (tasks 3.4, 3.9).

Contract (called by `python -m src.cli predict --task caption` and the end-to-end demo):
    captioner = load_captioner('checkpoints/caption_lstm_best.pt', device)
    text = caption_image(captioner, pil_image, method='beam', beam_size=3, max_len=30)

The caption checkpoint (written by train_captioning) holds the decoder and the vocabulary,
and names the frozen Milestone 1 encoder checkpoint its features came from. The photo goes
through exactly the same steps as the cached features: evaluation transform at the
encoder's image size, last feature map, pooled (or grid), rounded to float16.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from src.captioning.decoder import CaptionDecoder, build_decoder
from src.captioning.features import feature_map
from src.captioning.generate import beam_search, greedy_decode
from src.captioning.vocab import Vocabulary


@dataclass
class Captioner:
    encoder: torch.nn.Module
    architecture: str
    transform: object
    decoder: CaptionDecoder
    vocab: Vocabulary
    feature_type: str
    device: torch.device
    generation: dict

    @torch.inference_mode()
    def features(self, images) -> torch.Tensor:
        """PIL image(s) -> decoder input, [B, F] (pooled) or [B, h*w, F] (grid)."""
        images = images if isinstance(images, (list, tuple)) else [images]
        x = torch.stack([self.transform(img.convert('RGB')) for img in images]).to(self.device)
        fmap = feature_map(self.encoder, self.architecture, x).float()
        out = fmap.mean(dim=(2, 3)) if self.feature_type == 'pooled' else fmap.flatten(2).transpose(1, 2)
        return out.half().float()          # same precision as the cached training features


def load_decoder(path, device='cpu') -> tuple[dict, CaptionDecoder, Vocabulary]:
    """Caption checkpoint -> (its payload, the decoder in eval mode, the vocabulary). No encoder needed."""
    from src.captioning.train import CHECKPOINT_FORMAT
    from src.utils.config import project_path

    path = project_path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Caption checkpoint not found: {path}')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or payload.get('format') != CHECKPOINT_FORMAT:
        raise ValueError(f'{path} is not a caption checkpoint (expected format {CHECKPOINT_FORMAT})')
    vocab = Vocabulary(payload['vocab'][4:])
    if vocab.words != list(payload['vocab']):
        raise ValueError(f'{path} has an invalid vocabulary')
    decoder = build_decoder(payload['decoder'], len(vocab), payload['feature_dim'], **payload['decoder_args'])
    decoder.load_state_dict(payload['model_state_dict'], strict=True)
    return payload, decoder.to(device).eval(), vocab


def load_captioner(path, device='cpu', encoder_checkpoint=None) -> Captioner:
    """Caption checkpoint -> Captioner with the frozen encoder, the decoder and the vocabulary.

    encoder_checkpoint overrides the encoder path stored in the caption checkpoint (useful when
    the Milestone 1 checkpoint lives somewhere else on this machine).
    """
    from src.models.registry import load_checkpoint
    from src.data.transforms import build_transform
    from src.utils.config import project_path

    device = torch.device(device)
    payload, decoder, vocab = load_decoder(path, device)
    enc = payload['encoder']
    enc_path = project_path(encoder_checkpoint or enc['checkpoint'])
    if not enc_path.is_file():
        raise FileNotFoundError(f'Encoder checkpoint not found: {enc_path}. Download it from the team '
                                'Drive or pass encoder_checkpoint=...')
    loaded = load_checkpoint(enc_path, device, fallback_class_names=[f'class_{i}' for i in range(200)])
    if loaded.architecture != enc['architecture']:
        raise ValueError(f'Encoder checkpoint is {loaded.architecture!r} but the decoder was trained on '
                         f'{enc["architecture"]!r} features')
    encoder = loaded.model.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return Captioner(encoder=encoder, architecture=loaded.architecture,
                     transform=build_transform(int(enc['image_size'] or loaded.image_size), train=False),
                     decoder=decoder, vocab=vocab, feature_type=payload.get('feature_type', 'pooled'),
                     device=device, generation=payload.get('generation', {}))


def caption_image(captioner: Captioner, image, method: str = 'beam', beam_size: int = 3, max_len: int = 30,
                  no_repeat_ngram: int | None = None) -> str:
    """One PIL image -> one caption string (no_repeat_ngram defaults to the checkpoint's setting)."""
    features = captioner.features(image)
    n = int(captioner.generation.get('no_repeat_ngram', 0) if no_repeat_ngram is None else no_repeat_ngram)
    if method == 'greedy':
        return greedy_decode(captioner.decoder, features, captioner.vocab, max_len, n)[0]
    if method == 'beam':
        return beam_search(captioner.decoder, features, captioner.vocab, beam_size, max_len, no_repeat_ngram=n)[0]
    raise ValueError(f"method must be 'greedy' or 'beam', got {method!r}")
