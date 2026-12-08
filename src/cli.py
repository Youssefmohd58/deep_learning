"""Command-line interface for the whole project (spec section 5.3). Run from the project root:

    python -m src.cli eda
    python -m src.cli tune     --config configs/tuning_scratch_cnn.yaml
    python -m src.cli train    --config configs/scratch_cnn.yaml --use-tuned
    python -m src.cli train    --config configs/resnet18.yaml
    python -m src.cli evaluate --model all
    python -m src.cli compare
    python -m src.cli benchmark
    python -m src.cli predict  --checkpoint checkpoints/resnet18_best.pt --image bird.jpg
    python -m src.cli gradcam  --checkpoint checkpoints/resnet18_best.pt --image bird.jpg

Milestone 2 tasks use the same commands with --task (default config: configs/<task>.yaml):

    python -m src.cli cache-features                    # task 3.1: frozen encoder features for captioning
    python -m src.cli train    --task colorization
    python -m src.cli train    --task caption --set model.decoder=gru --run-name caption_gru
    python -m src.cli evaluate --task colorization --checkpoint checkpoints/colorization_best.pt
    python -m src.cli evaluate --task caption      --checkpoint checkpoints/caption_lstm_best.pt
    python -m src.cli predict  --task colorization --checkpoint checkpoints/colorization_best.pt --image bird.jpg
    python -m src.cli predict  --task caption      --checkpoint checkpoints/caption_lstm_best.pt --image bird.jpg

Every command accepts --set section.key=value to override any config value. A Milestone 2
command whose code is not merged yet stops with a short "not implemented yet" message.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

TASKS = ('classification', 'colorization', 'caption')
TASK_CONFIGS = {'colorization': 'configs/colorization.yaml', 'caption': 'configs/caption.yaml'}
# (task, action) -> (module, function): the agreed Milestone 2 entry points
TASK_FUNCTIONS = {
    ('colorization', 'train'): ('src.colorization.train', 'train_colorization'),
    ('colorization', 'evaluate'): ('src.colorization.evaluate', 'evaluate_colorization'),
    ('caption', 'train'): ('src.captioning.train', 'train_captioning'),
    ('caption', 'evaluate'): ('src.captioning.evaluate', 'evaluate_captioning'),
}
CLASSIFICATION_ONLY = ('check', 'eda', 'augment-preview', 'tune', 'compare', 'benchmark', 'gradcam')
MODEL_CHOICES = ('all', 'scratch_cnn', 'resnet18', 'efficientnet_b0')


def _config(args, default='configs/data.yaml'):
    from src.utils.config import load_config

    return load_config(args.config or default, args.set)


def _task_config(args):
    """Config for args.task: --config if given, else configs/<task>.yaml; checks they match."""
    default = TASK_CONFIGS.get(args.task)
    if args.config is None and default is None:
        raise SystemExit(f'{args.command} --task {args.task} needs --config, e.g. --config configs/resnet18.yaml')
    cfg = _config(args, default)
    config_task = cfg.get('task', 'classification')
    if config_task != args.task:
        raise SystemExit(f'{cfg["config_path"]} is a {config_task} config, but --task is {args.task}')
    return cfg


def _task_function(task, action):
    module, name = TASK_FUNCTIONS[(task, action)]
    return getattr(importlib.import_module(module), name)


def _print_json(result):
    print(json.dumps({k: v for k, v in result.items() if k != 'history'}, indent=2, default=str))


def _tracker(cfg, args):
    from src.utils.tracking import make_tracker

    return make_tracker(cfg, enabled=not getattr(args, 'no_mlflow', False))


def cmd_check(args):
    """Offline sanity check: configs load, all three models build at 224px, present checkpoints load."""
    import torch

    from src.captioning.inference import load_decoder
    from src.captioning.train import CHECKPOINT_FORMAT as CAPTION_FORMAT
    from src.colorization.model import load_colorizer
    from src.data.hf import load_class_names
    from src.models.registry import ARCHITECTURES, build_model, load_checkpoint
    from src.utils.config import checkpoint_dir, load_config
    from src.utils.seed import get_device

    cfg = _config(args)
    size = int(cfg['data']['image_size'])
    print(f'Python {sys.version.split()[0]} | torch {torch.__version__} | device {get_device()}')
    for name in ('scratch_cnn', 'resnet18', 'efficientnet_b0', 'tuning_scratch_cnn',
                 'tuning_resnet18', 'tuning_efficientnet_b0', 'colorization', 'caption'):
        load_config(f'configs/{name}.yaml')
    print('configs: OK')
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    for arch in ARCHITECTURES:
        model = build_model(arch, 200, pretrained=False).eval()
        with torch.inference_mode():
            shape = tuple(model(torch.zeros(1, 3, size, size)).shape)
        assert shape == (1, 200), shape
        print(f'{arch}: builds, {size}px input -> {shape}')
    names = load_class_names(cfg)
    for path in sorted(checkpoint_dir(cfg).glob('*.pt*')):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        checkpoint_format = payload.get('format') if isinstance(payload, dict) else None
        del payload
        if checkpoint_format == CAPTION_FORMAT:
            metadata, _, _ = load_decoder(path)
            print(f"checkpoint {path.name}: caption decoder ({metadata['decoder']})")
        elif checkpoint_format == 'cub200-colorization-v1':
            _, image_size = load_colorizer(path)
            print(f'checkpoint {path.name}: colourisation model ({image_size}px)')
        else:
            loaded = load_checkpoint(path, fallback_class_names=names)
            print(f'checkpoint {path.name}: {loaded.display_name}, tag {loaded.tag}')
    print('check PASSED (no data downloaded, no training run)')


def cmd_eda(args):
    from src.data.eda import run_eda
    from src.data.hf import load_cub

    cfg = _config(args)
    run_eda(cfg, load_cub(cfg), verify_loaders=not args.skip_loader_check)


def cmd_augment_preview(args):
    import numpy as np

    from src.data.hf import load_cub
    from src.utils.config import output_dir
    from src.visualization.augmentation import plot_augmentations

    cfg = _config(args)
    train = load_cub(cfg, ('train',))['train']
    rows = np.random.default_rng(args.seed).choice(len(train), size=args.images, replace=False)
    for recipe in args.recipes:
        path = plot_augmentations(train, rows, recipe, int(cfg['data']['image_size']),
                                  output_dir(cfg, 'eda') / f'06_augmentation_{recipe}.png', seed=args.seed)
        print('Saved', path)


def cmd_train(args):
    cfg = _task_config(args)
    if args.task != 'classification':
        if args.use_tuned or args.tuned_file:
            raise SystemExit('--use-tuned / --tuned-file only apply to --task classification')
        summary = _task_function(args.task, 'train')(cfg, tracker=_tracker(cfg, args), run_name=args.run_name)
        _print_json(summary)
        return summary

    from src.training.trainer import train_model
    from src.training.tuning import apply_tuned

    if args.use_tuned:
        cfg = apply_tuned(cfg, args.tuned_file)
        print('Using tuned hyperparameters:', {k: cfg['training'][k] for k in ('lr', 'head_lr', 'weight_decay')
                                                if k in cfg['training']})
    summary = train_model(cfg, tracker=_tracker(cfg, args), run_name=args.run_name)
    print(json.dumps({k: v for k, v in summary.items() if k != 'history'}, indent=2, default=str))


def cmd_tune(args):
    from src.training.tuning import run_search

    cfg = _config(args, None)
    methods = ('grid', 'random') if args.method == 'both' else (args.method,)
    run_search(cfg, methods, tracker=_tracker(cfg, args))


def cmd_evaluate(args):
    if args.task != 'classification':
        if not args.checkpoint or len(args.checkpoint) != 1:
            raise SystemExit(f'evaluate --task {args.task} needs exactly one --checkpoint')
        results = _task_function(args.task, 'evaluate')(_task_config(args), Path(args.checkpoint[0]))
        _print_json(results)
        return results

    from src.data.hf import load_cub
    from src.evaluation.evaluate import default_checkpoints, evaluate_checkpoint

    cfg = _config(args)
    paths = [Path(p) for p in args.checkpoint] if args.checkpoint else default_checkpoints(cfg, args.model)
    data = load_cub(cfg)
    results = [evaluate_checkpoint(cfg, path, data, gradcam_per_kind=args.gradcam_cases) for path in paths]
    print('\nSummary:')
    for r in results:
        print(f'  {r["model"]:28s} test accuracy {r["accuracy"]:.2%}  top-5 {r["top5_accuracy"]:.2%}  '
              f'macro F1 {r["f1_macro"]:.3f}')


def cmd_cache_features(args):
    from src.captioning.features import cache_features

    if args.task == 'colorization':
        raise SystemExit('cache-features is part of --task caption')
    args.task = 'caption'  # the command only exists for captioning, so --task is optional here
    cfg = _task_config(args)
    checkpoint = args.checkpoint or cfg['model']['encoder_checkpoint']
    out_dir = args.out_dir or cfg['data']['features_dir']
    paths = cache_features(cfg, checkpoint, out_dir, splits=tuple(args.splits), batch_size=args.batch_size)
    print('Feature cache ready:', {split: str(path) for split, path in paths.items()})
    return paths


def cmd_compare(args):
    from src.evaluation.evaluate import compare_models

    compare_models(_config(args), args.models)


def cmd_benchmark(args):
    from src.evaluation.benchmark import build_benchmark

    build_benchmark(_config(args), args.benchmark_file)


def _load_for_inference(args):
    from PIL import Image

    from src.data.hf import load_class_names
    from src.data.transforms import build_transform
    from src.models.registry import load_checkpoint
    from src.utils.seed import get_device

    cfg = _config(args)
    loaded = load_checkpoint(args.checkpoint, get_device(), fallback_class_names=load_class_names(cfg))
    image = Image.open(args.image)
    return cfg, loaded, build_transform(loaded.image_size, train=False)(image)


def _predict_colorization(args):
    from PIL import Image

    from src.colorization.model import colorize, load_colorizer
    from src.utils.config import output_dir
    from src.utils.seed import get_device

    cfg = _task_config(args)
    device = get_device()
    model, image_size = load_colorizer(args.checkpoint, device)
    colourised = colorize(model, Image.open(args.image).convert('RGB'), image_size=image_size, device=device)
    path = (Path(args.output) if args.output
            else output_dir(cfg, 'colorization', 'predict') / f'{Path(args.image).stem}_colorized.png')
    path.parent.mkdir(parents=True, exist_ok=True)
    colourised.save(path)
    print('Saved colourised image:', path)
    return {'image': str(Path(args.image).resolve()), 'output': str(path)}


def _predict_caption(args):
    from PIL import Image

    from src.captioning.inference import caption_image, load_captioner
    from src.utils.seed import get_device

    cfg = _task_config(args)
    gen = cfg.get('generation', {})
    captioner = load_captioner(args.checkpoint, get_device())
    text = caption_image(captioner, Image.open(args.image).convert('RGB'), method=gen.get('method', 'beam'),
                         beam_size=int(gen.get('beam_size', 3)),
                         max_len=int(cfg['data'].get('max_caption_len', 30)))
    print(f'{Path(args.image).name}: {text}')
    result = {'image': str(Path(args.image).resolve()), 'caption': text}
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def cmd_predict(args):
    import torch

    if args.task == 'colorization':
        return _predict_colorization(args)
    if args.task == 'caption':
        return _predict_caption(args)
    if not 1 <= args.top_k <= 200:
        raise SystemExit('--top-k must be between 1 and 200')
    cfg, loaded, x = _load_for_inference(args)
    device = next(loaded.model.parameters()).device
    with torch.inference_mode():
        probs = loaded.model(x.unsqueeze(0).to(device)).softmax(1)[0]
    conf, ids = probs.topk(args.top_k)
    result = {'image': str(Path(args.image).resolve()), 'model': loaded.display_name,
              'predictions': [{'rank': r + 1, 'class_id': int(i), 'species': loaded.class_names[int(i)],
                               'probability': round(float(p), 4)} for r, (p, i) in enumerate(zip(conf, ids))]}
    print(f'{loaded.display_name} - top {args.top_k} for {Path(args.image).name}:')
    for p in result['predictions']:
        print(f'  {p["rank"]}. {p["species"]:32s} {p["probability"]:.1%}')
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def cmd_gradcam(args):
    from src.utils.config import output_dir
    from src.visualization.gradcam import plot_single

    cfg, loaded, x = _load_for_inference(args)
    path = Path(args.output) if args.output else output_dir(cfg, 'gradcam') / f'{loaded.tag}_{Path(args.image).stem}.png'
    print('Saved Grad-CAM:', plot_single(loaded, x, path, args.class_id))


def cmd_demo(args):
    from src.data.hf import load_class_names
    from src.demo import run_demo
    from src.utils.config import output_dir

    if not 1 <= args.top_k <= 200:
        raise SystemExit('--top-k must be between 1 and 200')
    cfg = _config(args)
    out = Path(args.output_dir) if args.output_dir else output_dir(cfg, 'demo')
    try:
        return run_demo(args.image, out, top_k=args.top_k, method=args.method, beam_size=args.beam_size,
                        classifier=args.classifier or None, colorizer=args.colorizer or None,
                        captioner=args.captioner or None, class_names=load_class_names(cfg))
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f'demo: {exc}') from None


def cmd_attention_map(args):
    from src.captioning.attention_maps import DEFAULT_OUT_DIR, redraw_attention_maps, run_attention_maps

    if args.cols < 1 or args.max_len < 1:
        raise SystemExit('--cols and --max-len must be positive')
    scale = args.scale or ('absolute' if args.redraw else 'relative')
    try:
        if args.redraw:
            return redraw_attention_maps(args.redraw, args.output_dir, scale=scale, vmax=args.vmax, cols=args.cols)
        return run_attention_maps(args.image, args.output_dir or DEFAULT_OUT_DIR, checkpoint=args.checkpoint,
                                  max_len=args.max_len, cols=args.cols, scale=scale, vmax=args.vmax)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f'attention-map: {exc}') from None


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--task', choices=TASKS, default='classification',
                        help='classification (Milestone 1), colorization or caption (Milestone 2)')
    common.add_argument('--config', help='YAML config file (default: configs/data.yaml for classification, '
                                         'configs/<task>.yaml for colorization and caption)')
    common.add_argument('--set', action='append', metavar='KEY=VALUE',
                        help='Override a config value, e.g. --set training.epochs=5 (repeatable)')

    parser = argparse.ArgumentParser(prog='python -m src.cli',
                                     description='CUB-200-2011 project: bird classification (EDA, training, '
                                                 'tuning, evaluation, Grad-CAM, benchmark), image colourisation '
                                                 'and image captioning.')
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('check', parents=[common], help='Offline sanity check of configs, models and checkpoints')
    p.set_defaults(func=cmd_check)

    p = sub.add_parser('eda', parents=[common], help='Task 1.1: full EDA, caption cleaning, plots, loader checks')
    p.add_argument('--skip-loader-check', action='store_true', help='Skip iterating every DataLoader batch')
    p.set_defaults(func=cmd_eda)

    p = sub.add_parser('augment-preview', parents=[common], help='Plot training augmentations for sample images')
    p.add_argument('--recipes', nargs='+', default=['transfer_mild', 'scratch_strong'])
    p.add_argument('--images', type=int, default=4)
    p.add_argument('--seed', type=int, default=1)
    p.set_defaults(func=cmd_augment_preview)

    p = sub.add_parser('train', parents=[common], help='Train a model from its config (validation-based selection)')
    p.add_argument('--use-tuned', action='store_true', help='Apply outputs/tuning/<model>/best_params.yaml')
    p.add_argument('--tuned-file', help='Explicit best_params.yaml to apply')
    p.add_argument('--run-name', help='Name for the MLflow run and output folder')
    p.add_argument('--no-mlflow', action='store_true', help='Do not log this run to MLflow')
    p.set_defaults(func=cmd_train)

    p = sub.add_parser('tune', parents=[common], help='Grid and/or random hyperparameter search')
    p.add_argument('--method', choices=['grid', 'random', 'both'], default='both')
    p.add_argument('--no-mlflow', action='store_true')
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser('evaluate', parents=[common], help='Test-set metrics (classification: confusion '
                                                          'matrix and Grad-CAM too)')
    p.add_argument('--model', choices=MODEL_CHOICES, default='all',
                   help='Classification only: which checkpoints/<model>_best.pt to use')
    p.add_argument('--checkpoint', nargs='+', help='Evaluate these checkpoint files instead of --model '
                                                   '(colorization/caption: exactly one)')
    p.add_argument('--gradcam-cases', type=int, default=4, help='Correct and wrong Grad-CAM examples (0 = none)')
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser('compare', parents=[common], help='Scratch vs transfer comparison of evaluated models')
    p.add_argument('--models', nargs='+', help='Evaluation tags to compare (default: all evaluated)')
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser('benchmark', parents=[common], help='Compare against published CUB-200-2011 results')
    p.add_argument('--benchmark-file', default='configs/benchmark.yaml')
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser('cache-features', parents=[common],
                       help='Captioning: run the frozen encoder once and save its features (task 3.1)')
    p.add_argument('--checkpoint', help='Encoder checkpoint (default: model.encoder_checkpoint in the config)')
    p.add_argument('--out-dir', help='Output folder (default: data.features_dir in the config)')
    p.add_argument('--splits', nargs='+', choices=['train', 'validation', 'test'],
                   default=['train', 'validation', 'test'])
    p.add_argument('--batch-size', type=int, default=64)
    # not set_defaults(task=...): --task is one option object shared by every command
    p.set_defaults(func=cmd_cache_features)

    for name, func, text in (('predict', cmd_predict, 'Top-k species, colourised image or caption for one image'),
                             ('gradcam', cmd_gradcam, 'Grad-CAM heatmap for one image')):
        p = sub.add_parser(name, parents=[common], help=text)
        p.add_argument('--checkpoint', required=True, help='Any project checkpoint (.pt/.pth)')
        p.add_argument('--image', required=True, help='Path to a bird photo')
        p.add_argument('--output', help='Where to save the JSON (predict), PNG (gradcam, '
                                        'predict --task colorization)')
        if name == 'predict':
            p.add_argument('--top-k', type=int, default=5, help='Classification only')
        else:
            p.add_argument('--class-id', type=int, help='Class to explain (default: the predicted class)')
        p.set_defaults(func=func)

    from src.demo import DEFAULTS as DEMO_DEFAULTS
    p = sub.add_parser('demo', parents=[common],
                       help='End to end: top-5 species, colourised copy and caption in one figure (task 3.9)')
    p.add_argument('--image', nargs='+', required=True, help='Photo(s) and/or folder(s) of photos')
    p.add_argument('--output-dir', help='Where to save the figures and JSON (default: outputs/demo)')
    for model in ('classifier', 'colorizer', 'captioner'):
        p.add_argument(f'--{model}', default=DEMO_DEFAULTS[model],
                       help=f'{model} checkpoint (default: {DEMO_DEFAULTS[model]}; "" skips it)')
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--method', choices=['beam', 'greedy'], default='beam', help='Caption decoding')
    p.add_argument('--beam-size', type=int, default=3)
    p.set_defaults(func=cmd_demo)

    from src.captioning.attention_maps import DEFAULT_CHECKPOINT as ATTENTION_CKPT, DEFAULT_OUT_DIR as ATTENTION_OUT
    p = sub.add_parser('attention-map', parents=[common],
                       help='Captioning: where the attention decoder looks for each word (task 3.5)')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', nargs='+', help='Photo(s) and/or folder(s) of photos')
    source.add_argument('--redraw', metavar='FOLDER', help='Draw the figures again from the JSON files of an '
                                                           'earlier run (no model needed)')
    p.add_argument('--checkpoint', default=ATTENTION_CKPT, help=f'Attention caption checkpoint '
                                                                f'(default: {ATTENTION_CKPT})')
    p.add_argument('--output-dir', help=f'Default: {ATTENTION_OUT} (--redraw: the same folder)')
    p.add_argument('--max-len', type=int, default=30, help='Most words to generate')
    p.add_argument('--cols', type=int, default=5, help='Panels per row in the figure')
    p.add_argument('--scale', choices=['relative', 'absolute'], default=None,
                   help='Colour scale: each map stretched to its own range (relative, default for --image) or '
                        'one scale for all panels from the even split to --vmax (absolute, default for --redraw)')
    p.add_argument('--vmax', type=float, help='Weight drawn in full red with --scale absolute '
                                              '(default: the strongest weight; use one value to compare runs)')
    p.set_defaults(func=cmd_attention_map)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in CLASSIFICATION_ONLY and args.task != 'classification':
        parser.error(f'{args.command} is only for --task classification')
    try:
        return args.func(args)
    except NotImplementedError as exc:
        # A Milestone 2 interface whose owner has not merged their code yet.
        raise SystemExit(f'Not implemented yet: {exc or "a Milestone 2 function"}. '
                         'This command works once that task is merged into main.') from None


if __name__ == '__main__':
    main()
