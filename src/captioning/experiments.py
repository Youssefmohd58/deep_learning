"""Task 3.5 captioning experiments as one batch. Owner: Member 3; run by Member 2 on the RTX 5060.

    python -m src.captioning.experiments

1. caches the features each experiment needs (skipped when the files already exist);
2. trains one decoder per config, each checkpoint chosen on validation loss as in task 3.4
   (skipped when a checkpoint chosen the same way already exists, unless --force);
3. scores every trained model on the VALIDATION split with greedy, beam 3 and beam 5;
4. writes outputs/caption/experiments/comparison.csv and comparison.png;
5. picks the model with the lowest validation loss, then its decoding with the best validation
   BLEU-4, and runs the single test evaluation (task 3.6) for that pair, unless --no-test.
   The model is not picked on BLEU-4: with ~10 template-like references per image, BLEU-4
   rewards generic captions (see src/captioning/train.py). All models share the vocabulary and
   targets, so their validation losses are directly comparable.

The comparisons answer the plan's questions: LSTM vs GRU, pooled vs attention over the 7x7
grid, attention with vs without the attention regulariser, EfficientNet-B0 vs scratch CNN
features, greedy vs beam search. Re-running after a crash
continues where it stopped, because finished steps are skipped.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from src.utils.config import apply_overrides, checkpoint_dir, load_config, output_dir, project_path

# name -> config; the name is also the MLflow run name
EXPERIMENTS = {
    'lstm_effnet': 'configs/caption.yaml',
    'gru_effnet': 'configs/caption_gru.yaml',
    'attention_effnet': 'configs/caption_attention.yaml',
    'attention_reg_effnet': 'configs/caption_attention_reg.yaml',   # + attention regulariser
    'lstm_scratch': 'configs/caption_scratch.yaml',
}
DECODING = (('greedy', 1), ('beam', 3), ('beam', 5))
CACHE_SPLITS = ('train', 'validation', 'test')
METRICS = ('bleu1', 'bleu2', 'bleu3', 'bleu4', 'rouge_l')


def _missing_cache(cfg) -> list[str]:
    root = project_path(cfg['data']['features_dir'])
    return [s for s in CACHE_SPLITS if not (root / f'{s}.pt').is_file()]


def _needs_training(ckpt: Path, select_on: str) -> str | None:
    """Why the checkpoint must be (re)trained, or None to reuse it."""
    if not ckpt.is_file():
        return 'no checkpoint yet'
    found = torch.load(ckpt, map_location='cpu', weights_only=True).get('selected_on', 'bleu4')
    if found != select_on:
        return f'existing checkpoint was chosen on validation {found}, not {select_on}'
    return None


def _decoding_overrides(method: str, beam_size: int) -> list[str]:
    return [f'generation.method={method}', f'generation.beam_size={beam_size}']


def _plot(frame: pd.DataFrame, path: Path) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = [f'{e}\n{d}' for e, d in zip(frame['experiment'], frame['decoding'])]
    fig, axes = plt.subplots(1, 2, figsize=(max(8, 0.8 * len(frame)), 4.5))
    for ax, metric, title in zip(axes, ('bleu4', 'rouge_l'), ('BLEU-4', 'ROUGE-L')):
        ax.bar(range(len(frame)), frame[metric], color='#4C72B0')
        ax.set_xticks(range(len(frame)), labels, rotation=60, ha='right', fontsize=8)
        ax.set(title=f'Validation {title}', ylabel=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_experiments(names=None, force: bool = False, run_test: bool = True, tracking: bool = True,
                    overrides=(), data: dict | None = None, device=None) -> dict:
    """Run the batch; returns {'comparison': DataFrame, 'best': row dict, 'test': summary or None}.

    overrides are applied to every config (tests use them to shrink the runs); data/device are
    for tests (fake dataset, CPU).
    """
    from src.captioning.evaluate import evaluate_captioning
    from src.captioning.features import cache_features
    from src.captioning.train import train_captioning
    from src.utils.tracking import make_tracker

    names = list(names or EXPERIMENTS)
    unknown = set(names) - set(EXPERIMENTS)
    if unknown:
        raise ValueError(f'Unknown experiment(s) {sorted(unknown)}; choose from {list(EXPERIMENTS)}')
    configs = {n: load_config(EXPERIMENTS[n], list(overrides)) for n in names}
    if data is None:
        from src.data.hf import load_cub
        data = load_cub(next(iter(configs.values())), ('train', 'test'))

    rows, started = [], time.perf_counter()
    for name, cfg in configs.items():
        print(f'\n===== {name} ({EXPERIMENTS[name]}) =====', flush=True)
        missing = _missing_cache(cfg)
        if missing:
            print(f'[{name}] caching {missing} features with {cfg["model"]["encoder_checkpoint"]}', flush=True)
            cache_features(cfg, cfg['model']['encoder_checkpoint'], cfg['data']['features_dir'],
                           splits=tuple(missing), device=device, data=data)
        ckpt = checkpoint_dir(cfg) / cfg['training']['checkpoint_name']
        rule = cfg['training'].get('select_on', 'loss')
        reason = 'forced' if force else _needs_training(ckpt, rule)
        if reason:
            print(f'[{name}] training ({reason})', flush=True)
            train_captioning(cfg, tracker=make_tracker(cfg, tracking), run_name=name, data=data, device=device)
        else:
            print(f'[{name}] using existing {ckpt} (pass --force to retrain)', flush=True)
        val_loss = torch.load(ckpt, map_location='cpu', weights_only=True).get('best_val_loss')
        for method, beam in DECODING:
            val_cfg = apply_overrides(cfg, ['evaluation.split=validation', *_decoding_overrides(method, beam)])
            result = evaluate_captioning(val_cfg, ckpt, data=data, device=device)
            rows.append({'experiment': name, 'config': EXPERIMENTS[name],
                         'decoding': method if method == 'greedy' else f'beam{beam}',
                         'method': method, 'beam_size': beam, 'decoder': result['decoder'],
                         'feature_type': result['feature_type'], 'encoder': result['encoder'],
                         'val_loss': val_loss, **{m: result[m] for m in METRICS}, 'mean_length': result['mean_length'],
                         'unique_caption_share': result['unique_caption_share'], 'checkpoint': str(ckpt)})
            print(f'[{name}] validation {rows[-1]["decoding"]}: BLEU-4 {result["bleu4"]:.4f} '
                  f'ROUGE-L {result["rouge_l"]:.4f}', flush=True)

    first = next(iter(configs.values()))
    out = output_dir(first, 'caption', 'experiments')
    # model with the lowest validation loss first; within a model, decodings by BLEU-4
    comparison = pd.DataFrame(rows).sort_values(['val_loss', 'bleu4', 'rouge_l'], ascending=[True, False, False],
                                                kind='stable').reset_index(drop=True)
    comparison.drop(columns='checkpoint').to_csv(out / 'comparison.csv', index=False)
    _plot(comparison, out / 'comparison.png')
    best = comparison.iloc[0].to_dict()
    print('\nValidation comparison (best first):')
    print(comparison[['experiment', 'decoding', 'val_loss', *METRICS, 'unique_caption_share']]
          .to_string(index=False, float_format='%.4f'))
    print(f'\nSelected: {best["experiment"]} (lowest validation loss) with {best["decoding"]} '
          '(best validation BLEU-4 for that model)', flush=True)

    test = None
    if run_test:
        test_cfg = apply_overrides(configs[best['experiment']],
                                   ['evaluation.split=test', *_decoding_overrides(best['method'], best['beam_size'])])
        test = evaluate_captioning(test_cfg, best['checkpoint'], data=data, device=device)
        print(f'Test (run once): BLEU-4 {test["bleu4"]:.4f} ROUGE-L {test["rouge_l"]:.4f}', flush=True)
    selection = {'selected_experiment': best['experiment'], 'selected_decoding': best['decoding'],
                 'selected_on': 'model: validation loss; decoding: validation bleu4',
                 'validation_loss': best['val_loss'], **{f'validation_{m}': best[m] for m in METRICS},
                 'test': {m: test[m] for m in (*METRICS, 'images')} if test else None,
                 'minutes': (time.perf_counter() - started) / 60}
    (out / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    return {'comparison': comparison, 'best': best, 'test': test}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description='Run the task 3.5 captioning experiments as one batch.')
    parser.add_argument('--only', nargs='+', choices=list(EXPERIMENTS), help='run only these experiments')
    parser.add_argument('--force', action='store_true', help='retrain even if a checkpoint exists')
    parser.add_argument('--no-test', action='store_true', help='skip the final test evaluation of the selected model')
    parser.add_argument('--no-mlflow', action='store_true')
    parser.add_argument('--set', dest='overrides', action='append', default=[],
                        help='config override applied to every experiment, e.g. training.epochs=1')
    args = parser.parse_args(argv)
    run_experiments(args.only, args.force, not args.no_test, not args.no_mlflow, args.overrides)


if __name__ == '__main__':
    main()
