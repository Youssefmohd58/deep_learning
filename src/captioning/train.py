"""Caption decoder training on cached features. Owner: Member 3 (task 3.4); run by Member 2.

Contract (the CLI, task 3.8, calls this exactly like src.training.trainer.train_model):
    summary = train_captioning(cfg, tracker=tracker, run_name=run_name)
`cfg` comes from configs/caption.yaml; `summary` is a dict of final metrics plus the
checkpoint path. Every run is logged through the tracker (MLflow) like Milestone 1.

How a run works:
* features come from the cache written by task 3.1 (outputs/features/<encoder>/<split>.pt);
  the encoder is frozen, so only the decoder trains;
* captions come from the same Hugging Face rows as the cached ids, cleaned exactly like the
  Milestone 1 EDA (src.data.captions) and tokenised with Member 1's vocabulary;
* teacher forcing: the decoder reads <start> w1 .. wn and is trained to predict w1 .. wn <end>
  with cross-entropy (padding ignored);
* attention decoder only: training.attention_reg = lambda > 0 adds lambda * attention_penalty, the
  "doubly stochastic" regulariser of Show, Attend and Tell, to the training loss. Without it our
  attention maps stayed on one spot for the whole caption (outputs/caption/attention_maps/);
  configs/caption_attention_reg.yaml turns it on. Reported losses stay cross-entropy only;
* after every epoch the validation split is scored: teacher-forced loss, BLEU-1..4 of greedy
  captions against all reference captions, and the share of distinct captions. The epoch with
  the lowest validation loss is kept (training.select_on: loss), and early stopping watches the
  same number. The test split is never used here; that is task 3.6.

Why loss and not BLEU-4: CUB captions follow one template and every image has about ten
references, so a generic sentence ("this bird has a white belly and a long bill") already
matches many 4-grams. In the first full run BLEU-4 peaked after one epoch, on a model that gave
the same few captions to every bird, while the validation loss kept improving for five more
epochs. `training.select_on: bleu4` keeps the old rule for comparison.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.captioning.dataset import CaptionDataset, collate_captions
from src.captioning.decoder import build_decoder
from src.captioning.features import load_features
from src.captioning.generate import greedy_ids
from src.captioning.vocab import PAD_ID, Vocabulary
from src.data.captions import clean_captions, split_captions
from src.evaluation.generation_metrics import bleu
from src.utils.config import checkpoint_dir, output_dir, project_path
from src.utils.seed import get_device, seed_everything
from src.utils.tracking import NullTracker, flatten

CHECKPOINT_FORMAT = 'cub200-caption-v1'
HF_SPLIT = {'train': 'train', 'validation': 'train', 'test': 'test'}   # validation rows live in CUB train
DECODER_ARGS = ('embed_dim', 'hidden_dim', 'num_layers', 'dropout', 'attention_dim')
# how an epoch is scored for checkpoint selection and early stopping (higher is better)
SELECT_ON = {'loss': lambda row: -row['val_loss'], 'bleu4': lambda row: row['val_bleu4']}


def load_caption_split(cfg: dict, split: str, data: dict | None = None) -> tuple[torch.Tensor, list[list[str]], dict]:
    """(features [N, F] or [N, 49, F], cleaned captions per image, cache metadata) for one split.

    Rows follow the feature cache; an image whose captions are all removed by cleaning is dropped
    (it would have no reference to train on or to score against).
    """
    from src.data.split import load_split

    payload = load_features(Path(cfg['data']['features_dir']) / f'{split}.pt')
    if payload.get('split') not in (None, split):
        raise ValueError(f"{split}.pt holds the {payload['split']!r} split")
    if data is None:
        from src.data.hf import load_cub
        data = load_cub(cfg, (HF_SPLIT[split],))
    hf = data[HF_SPLIT[split]]
    if split != 'test':
        # the cache must come from the same fixed train/validation split as this run
        _, _, split_sha = load_split(cfg, np.asarray(hf['label'], dtype=int))
        if payload.get('split_sha256') and payload['split_sha256'] != split_sha:
            raise ValueError(f'{split}.pt was cached with a different train/validation split '
                             f'({payload["split_sha256"][:12]} vs {split_sha[:12]}); re-run cache-features')

    feature_type = cfg['model'].get('feature_type', 'pooled')
    if feature_type not in ('pooled', 'grid'):
        raise ValueError(f"model.feature_type must be 'pooled' or 'grid', got {feature_type!r}")
    features = payload[feature_type]
    descriptions = hf['description']
    captions = [clean_captions(split_captions(descriptions[int(i)]))[0] for i in payload['ids'].tolist()]
    keep = [i for i, group in enumerate(captions) if group]
    if len(keep) != len(captions):
        features, captions = features[keep], [captions[i] for i in keep]
    meta = {k: payload.get(k) for k in ('architecture', 'checkpoint', 'image_size', 'feature_dim',
                                        'grid_size', 'split_sha256')}
    meta['images_dropped'] = len(payload['ids']) - len(keep)
    meta['ids'] = payload['ids'][keep].tolist()          # Hugging Face row of every kept image
    return features, captions, meta


def _teacher_forced(decoder, features, tokens, device, criterion):
    features, tokens = features.to(device, non_blocking=True), tokens.to(device, non_blocking=True)
    logits = decoder(features, tokens[:, :-1])
    targets = tokens[:, 1:]
    loss = criterion(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1))
    return loss, int((targets != PAD_ID).sum())


def attention_penalty(attention: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """"Doubly stochastic" attention regulariser of Show, Attend and Tell (Xu et al., 2015, eq. 14).

    attention [B, T, N] holds the weights of every step (each row sums to 1 over the N cells);
    tokens [B, T + 1] are the padded captions, so tokens[:, 1:] are the targets of those steps.
    The weights a cell gets are summed over the real words of the caption, and the penalty is
    the mean of (1 - that sum)^2 over cells and images. Looking at one spot for the whole
    caption gives that cell a sum far above 1 and every other cell 0, which costs a lot; moving
    the attention around the bird as the words change costs less.
    """
    words = (tokens[:, 1:] != PAD_ID).to(attention.dtype).unsqueeze(2)      # [B, T, 1]
    per_cell = (attention * words).sum(dim=1)                                # [B, N]
    return ((1.0 - per_cell) ** 2).mean()


def _train_epoch(decoder, loader, device, optimizer, criterion, grad_clip, attention_reg: float = 0.0):
    """One epoch; returns (cross-entropy per word, mean attention penalty or None)."""
    decoder.train()
    loss_sum, words, penalty_sum, batches = 0.0, 0, 0.0, 0
    for features, tokens, _ in loader:
        loss, n = _teacher_forced(decoder, features, tokens, device, criterion)
        total = loss
        if attention_reg:
            penalty = attention_penalty(decoder.forward_attention, tokens.to(device))
            total = loss + attention_reg * penalty
            penalty_sum += float(penalty.detach())
            batches += 1
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(decoder.parameters(), grad_clip)
        optimizer.step()
        loss_sum += float(loss.detach()) * n
        words += n
    return loss_sum / max(words, 1), (penalty_sum / batches if batches else None)


@torch.inference_mode()
def _validate(decoder, loader, dataset, features, vocab, device, criterion, max_len, batch_size,
              no_repeat_ngram=0):
    """Teacher-forced loss per word, corpus BLEU and diversity of greedy captions (one per image)."""
    decoder.eval()
    loss_sum, words = 0.0, 0
    for feats, tokens, _ in loader:
        loss, n = _teacher_forced(decoder, feats, tokens, device, criterion)
        loss_sum += float(loss) * n
        words += n
    hypotheses = []
    for start in range(0, len(features), batch_size):
        ids = greedy_ids(decoder, features[start:start + batch_size].to(device), max_len, no_repeat_ngram)
        hypotheses += [vocab.decode(row).split() for row in ids.cpu().tolist()]
    references = [dataset.references(i) for i in range(dataset.num_images)]
    loss = loss_sum / max(words, 1)
    return {'loss': loss, 'perplexity': math.exp(min(loss, 50)), **bleu(references, hypotheses),
            'mean_length': float(np.mean([len(h) for h in hypotheses])),
            'unique_share': len({' '.join(h) for h in hypotheses}) / max(1, len(hypotheses))}, hypotheses


def _plot_history(history: pd.DataFrame, path: Path, run_name: str) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history['epoch'], history['train_loss'], label='train')
    axes[0].plot(history['epoch'], history['val_loss'], label='validation')
    axes[0].set(title='Cross-entropy per word (teacher forcing)', xlabel='Epoch', ylabel='Loss')
    axes[0].legend()
    for n in (1, 4):
        axes[1].plot(history['epoch'], history[f'val_bleu{n}'], label=f'BLEU-{n}')
    axes[1].set(title='Validation BLEU (greedy captions)', xlabel='Epoch', ylabel='BLEU')
    axes[1].legend()
    fig.suptitle(run_name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _relative(path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(project_path('.').resolve()).as_posix()
    except ValueError:
        return path.name


def train_captioning(cfg: dict, tracker=None, run_name: str | None = None, data: dict | None = None,
                     device=None) -> dict:
    """Train the configured decoder on cached features; keep the best validation epoch (loss by default).

    data/device are for tests (fake dataset, CPU); the CLI leaves them as None.
    """
    tracker = tracker or NullTracker()
    seed = int(cfg.get('seed', 42))
    seed_everything(seed)
    device = torch.device(device) if device is not None else get_device()
    d, m, t, g = cfg['data'], cfg['model'], cfg['training'], cfg.get('generation', {})
    max_len = int(d.get('max_caption_len', 30))
    batch_size = int(d.get('batch_size', 64))

    vocab = Vocabulary.load(project_path(d['vocab_file']))
    train_feats, train_caps, meta = load_caption_split(cfg, 'train', data)
    val_feats, val_caps, val_meta = load_caption_split(cfg, 'validation', data)
    train_ds = CaptionDataset(train_feats, train_caps, vocab, max_len)
    val_ds = CaptionDataset(val_feats, val_caps, vocab, max_len)
    generator = torch.Generator().manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size, shuffle=True, generator=generator,
                                               collate_fn=collate_captions)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size, shuffle=False, collate_fn=collate_captions)

    name = m.get('decoder', 'lstm')
    decoder_args = {k: m[k] for k in DECODER_ARGS if k in m and (k != 'attention_dim' or name == 'attention')}
    feature_dim = int(train_feats.shape[-1])
    decoder = build_decoder(name, len(vocab), feature_dim, **decoder_args).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=float(t.get('lr', 1e-3)),
                                  weight_decay=float(t.get('weight_decay', 0.0)))
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=float(t.get('label_smoothing', 0.0)))
    epochs, patience = int(t.get('epochs', 15)), t.get('patience')
    grad_clip = float(t.get('grad_clip', 0) or 0)
    select_on = t.get('select_on', 'loss')
    if select_on not in SELECT_ON:
        raise ValueError(f"training.select_on must be one of {tuple(SELECT_ON)}, got {select_on!r}")
    no_repeat = int(g.get('no_repeat_ngram', 0) or 0)
    attention_reg = float(t.get('attention_reg', 0.0) or 0.0)
    if attention_reg < 0 or (attention_reg and name != 'attention'):
        raise ValueError('training.attention_reg must be >= 0 and is only for model.decoder: attention')

    run_name = run_name or f'caption_{name}_{m.get("feature_type", "pooled")}_{meta["architecture"]}'
    out = output_dir(cfg, 'caption', run_name)
    rows, best = [], {'score': -math.inf, 'state': None, 'epoch': 0, 'hypotheses': None}
    started = time.perf_counter()
    with tracker.run(run_name, tags={'task': 'caption', 'decoder': name, 'encoder': str(meta['architecture'])}):
        tracker.log_params({**flatten('training', t), **flatten('model', m),
                            'data.batch_size': batch_size, 'data.max_caption_len': max_len,
                            'data.vocab_size': len(vocab), 'data.train_images': train_ds.num_images,
                            'data.train_captions': len(train_ds), 'data.val_images': val_ds.num_images,
                            'data.val_captions': len(val_ds), 'encoder.checkpoint': meta['checkpoint'],
                            'split_sha256': meta['split_sha256'], 'seed': seed, 'device': str(device),
                            'decoder.parameters': sum(p.numel() for p in decoder.parameters())})
        for epoch in range(1, epochs + 1):
            tick = time.perf_counter()
            train_loss, penalty = _train_epoch(decoder, train_loader, device, optimizer, criterion, grad_clip,
                                               attention_reg)
            val, hypotheses = _validate(decoder, val_loader, val_ds, val_feats, vocab, device, criterion,
                                        max_len, batch_size, no_repeat)
            # train_loss and val_loss are cross-entropy only, so runs with and without the
            # regulariser stay comparable; the penalty is logged on its own
            row = {'epoch': epoch, 'train_loss': train_loss, 'val_loss': val['loss'],
                   'val_perplexity': val['perplexity'], **{f'val_bleu{n}': val[f'bleu{n}'] for n in range(1, 5)},
                   'val_mean_length': val['mean_length'], 'val_unique_share': val['unique_share'],
                   **({'train_attention_penalty': penalty} if penalty is not None else {}),
                   'seconds': time.perf_counter() - tick}
            rows.append(row)
            tracker.log_metrics({k: v for k, v in row.items() if k != 'epoch'}, step=epoch)
            score = SELECT_ON[select_on](row)          # higher is better
            improved = score > best['score']
            if improved:
                best.update(score=score, epoch=epoch, hypotheses=hypotheses,
                            state=copy.deepcopy({k: v.detach().cpu() for k, v in decoder.state_dict().items()}))
            print(f'Epoch {epoch}/{epochs} train loss {train_loss:.3f} | val loss {val["loss"]:.3f} '
                  f'| val BLEU-1 {val["bleu1"]:.3f} BLEU-4 {val["bleu4"]:.3f} | unique {val["unique_share"]:.0%} '
                  f'| {row["seconds"]:.1f}s'
                  f'{" *best*" if improved else ""}', flush=True)
            if patience is not None and epoch - best['epoch'] >= int(patience):
                print(f'Early stop: no validation {select_on} improvement for {patience} epochs', flush=True)
                break

        history = pd.DataFrame(rows)
        history.to_csv(out / 'history.csv', index=False)
        curves = _plot_history(history, out / 'learning_curves.png', run_name)
        examples = [{'image_index': i, 'generated': ' '.join(best['hypotheses'][i]), 'references': val_caps[i]}
                    for i in range(min(20, len(val_caps)))]
        (out / 'validation_examples.json').write_text(json.dumps(examples, indent=2), encoding='utf-8')

        save_path = checkpoint_dir(cfg) / t.get('checkpoint_name', f'caption_{name}_best.pt')
        torch.save({'format': CHECKPOINT_FORMAT, 'task': 'caption',
                    'decoder': name, 'decoder_args': decoder_args, 'feature_dim': feature_dim,
                    'feature_type': m.get('feature_type', 'pooled'), 'model_state_dict': best['state'],
                    'vocab': vocab.words, 'max_len': max_len,
                    'encoder': {'architecture': meta['architecture'], 'checkpoint': meta['checkpoint'],
                                'image_size': meta['image_size']},
                    'generation': {'method': g.get('method', 'beam'), 'beam_size': int(g.get('beam_size', 3)),
                                   'no_repeat_ngram': no_repeat},
                    'epoch': best['epoch'], 'selected_on': select_on,
                    'best_val_loss': rows[best['epoch'] - 1]['val_loss'],
                    'best_val_bleu4': rows[best['epoch'] - 1]['val_bleu4'], 'split_sha256': meta['split_sha256'],
                    'config': json.loads(json.dumps({'model': m, 'data': d, 'training': t}, default=str))},
                   save_path)
        best_row = rows[best['epoch'] - 1]
        summary = {'task': 'caption', 'decoder': name, 'feature_type': m.get('feature_type', 'pooled'),
                   'encoder': meta['architecture'], 'run_name': run_name, 'epochs_run': len(rows),
                   'selected_on': select_on, 'best_epoch': best['epoch'], **{k: best_row[k] for k in best_row if k.startswith('val_')},
                   'vocab_size': len(vocab), 'train_images': train_ds.num_images, 'val_images': val_ds.num_images,
                   'images_dropped': meta['images_dropped'] + val_meta['images_dropped'],
                   'duration_seconds': time.perf_counter() - started, 'split_sha256': meta['split_sha256'],
                   'checkpoint': _relative(save_path)}
        (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        tracker.log_metrics({'best_val_loss': best_row['val_loss'], 'best_val_bleu4': best_row['val_bleu4'],
                             'duration_seconds': summary['duration_seconds']})
        for path in (out / 'history.csv', curves, out / 'validation_examples.json'):
            tracker.log_artifact(path)
        tracker.log_params({'checkpoint_path': str(save_path)})
    return summary
